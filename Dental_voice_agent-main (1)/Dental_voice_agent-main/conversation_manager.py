from __future__ import annotations

import asyncio
import os
import re
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import AsyncGenerator, Dict, List, Optional

from assistant_ext.runtime import RAGToolRuntime
from llm_engine import LLMUnavailableError, OllamaLLM
from state_machine import (
    BookingState,
    CancelState,
    Intent,
    ModifyState,
    RescheduleState,
    TASK_INTENTS,
    detect_intent,
    extract_contact_info,
    format_datetime_label,
    get_initial_state,
    interpret_confirmation,
    is_valid_contact_info,
    is_within_cancellation_window,
    extract_patient_name,
    names_match,
    normalize_appointment_type,
    normalize_name,
    parse_preferred_datetime,
    references_existing_appointment,
    references_existing_contact,
    references_existing_name,
    validate_booking_datetime,
)
from system_prompt import build_general_prompt


def _parse_state(intent: Optional[Intent], state_value: Optional[str]):
    if not intent or not state_value:
        return None
    try:
        if intent == Intent.BOOK_APPOINTMENT:
            return BookingState(state_value)
        if intent == Intent.CANCEL_APPOINTMENT:
            return CancelState(state_value)
        if intent == Intent.RESCHEDULE_APPOINTMENT:
            return RescheduleState(state_value)
        if intent == Intent.MODIFY_APPOINTMENT:
            return ModifyState(state_value)
    except ValueError:
        return None
    return None


@dataclass
class SessionMemory:
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    profile_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    window_size: int = 8
    history: deque = field(default_factory=lambda: deque(maxlen=8))
    intent: Optional[Intent] = None
    state: Optional[object] = None
    entities: Dict[str, object] = field(default_factory=dict)
    policy_flags: Dict[str, object] = field(default_factory=dict)
    conversation_summary: str = ""
    long_term_memory: Dict[str, object] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Optional[dict]) -> "SessionMemory":
        payload = payload or {}
        window_size = int(payload.get("window_size", 8) or 8)
        history = deque(payload.get("history", [])[-window_size:], maxlen=window_size)
        intent_value = payload.get("intent")
        intent = Intent(intent_value) if intent_value else None
        state = _parse_state(intent, payload.get("state"))
        session = cls(
            session_id=payload.get("session_id") or str(uuid.uuid4()),
            profile_id=payload.get("profile_id") or str(uuid.uuid4()),
            window_size=window_size,
            history=history,
            intent=intent,
            state=state,
            entities=dict(payload.get("entities", {})),
            policy_flags=dict(payload.get("policy_flags", {})),
            conversation_summary=str(payload.get("conversation_summary") or ""),
            long_term_memory=dict(payload.get("long_term_memory", {})),
        )
        session.refresh_memory_state()
        return session

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "profile_id": self.profile_id,
            "window_size": self.window_size,
            "history": list(self.history),
            "intent": self.intent.value if self.intent else None,
            "state": self.state.value if self.state else None,
            "entities": self.entities,
            "policy_flags": self.policy_flags,
            "conversation_summary": self.conversation_summary,
            "long_term_memory": self.long_term_memory,
        }

    def add_turn(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})

    def reset(self, new_session_id: bool = False) -> None:
        self.history.clear()
        self.intent = None
        self.state = None
        self.entities.clear()
        self.policy_flags.clear()
        self.conversation_summary = ""
        self.long_term_memory = {}
        if new_session_id:
            self.session_id = str(uuid.uuid4())

    def set_entity(self, key: str, value) -> None:
        self.entities[key] = value

    def get_entity(self, key: str, default=None):
        return self.entities.get(key, default)

    def llm_history(self, turns: int = 3) -> List[dict]:
        if turns <= 0:
            return []
        return list(self.history)[-(turns * 2):]

    def snapshot(self) -> str:
        active_state = self.state.value if self.state else "idle"
        active_intent = self.intent.value if self.intent else "none"
        entity_pairs = ", ".join(
            f"{key}={value}" for key, value in self._snapshot_entities().items()
        ) or "none"
        return (
            f"active_workflow: intent={active_intent}; state={active_state}; entities={entity_pairs}\n"
            f"{self.memory_prompt_block()}"
        )

    def _snapshot_entities(self) -> Dict[str, object]:
        snapshot = {}
        for key, value in self.entities.items():
            if key == "appointments" and isinstance(value, list):
                snapshot["appointments_booked"] = sum(1 for item in value if item.get("status") == "booked")
                continue
            if key in {
                "candidate_appointment_ids",
                "selected_appointment_id",
                "pending_contact",
            }:
                continue
            snapshot[key] = self._format_snapshot_value(key, value)
        return snapshot

    def remember_exchange(self, user_message: str, assistant_message: str) -> None:
        self.add_turn("user", user_message)
        self.add_turn("assistant", assistant_message)
        self.refresh_memory_state()

    def remember_event(self, summary: str, key: Optional[str] = None) -> None:
        store = self._memory_store()
        milestones = [
            item for item in store.get("milestones", [])
            if not key or item.get("key") != key
        ]
        record = {"summary": summary}
        if key:
            record["key"] = key
        milestones.insert(0, record)
        store["milestones"] = milestones[:8]

    def refresh_memory_state(self) -> None:
        store = self._memory_store()
        store["patient_profile"] = self._build_patient_profile()
        store["active_appointments"] = self._build_active_appointment_memory()
        store["service_history"] = self._build_service_history()
        store["last_known_task"] = {
            "intent": self.intent.value if self.intent else None,
            "state": self.state.value if self.state else None,
        }
        store["milestones"] = list(store.get("milestones", []))[:8]
        self.conversation_summary = self._build_conversation_summary()

    def memory_prompt_block(self) -> str:
        store = self._memory_store()
        patient_profile = store.get("patient_profile") or {}
        active_appointments = store.get("active_appointments") or []
        service_history = store.get("service_history") or []
        milestones = store.get("milestones") or []

        patient_bits = []
        if patient_profile.get("primary_name"):
            patient_bits.append(f"name={patient_profile['primary_name']}")
        if patient_profile.get("primary_contact"):
            patient_bits.append(f"contact={patient_profile['primary_contact']}")
        if patient_profile.get("known_names"):
            patient_bits.append(f"known_names={', '.join(patient_profile['known_names'])}")

        appointment_bits = [item["summary"] for item in active_appointments[:3] if item.get("summary")]
        milestone_bits = [item["summary"] for item in milestones[:3] if item.get("summary")]

        return "\n".join(
            [
                f"memory_summary: {self.conversation_summary or 'No durable memory yet.'}",
                f"patient_profile: {('; '.join(patient_bits) if patient_bits else 'unknown')}",
                f"service_history: {(', '.join(service_history) if service_history else 'none')}",
                f"active_appointments: {(' | '.join(appointment_bits) if appointment_bits else 'none')}",
                f"recent_milestones: {(' | '.join(milestone_bits) if milestone_bits else 'none')}",
            ]
        )

    def _memory_store(self) -> Dict[str, object]:
        if not isinstance(self.long_term_memory, dict):
            self.long_term_memory = {}
        self.long_term_memory.setdefault("patient_profile", {})
        self.long_term_memory.setdefault("active_appointments", [])
        self.long_term_memory.setdefault("service_history", [])
        self.long_term_memory.setdefault("milestones", [])
        self.long_term_memory.setdefault("last_known_task", {})
        return self.long_term_memory

    def _build_patient_profile(self) -> Dict[str, object]:
        names: List[str] = []
        contacts: List[str] = []

        current_name = str(self.entities.get("name") or "").strip()
        current_contact = str(self.entities.get("contact") or "").strip()
        if current_name:
            names.append(current_name)
        if current_contact:
            contacts.append(current_contact)

        appointments = self.entities.get("appointments", [])
        if isinstance(appointments, list):
            for appointment in appointments:
                name = str(appointment.get("name") or "").strip()
                contact = str(appointment.get("contact") or "").strip()
                if name:
                    names.append(name)
                if contact:
                    contacts.append(contact)

        known_names = self._dedupe_preserve_order(names)[:5]
        known_contacts = self._dedupe_preserve_order(contacts)[:5]
        return {
            "primary_name": known_names[0] if known_names else None,
            "known_names": known_names,
            "primary_contact": known_contacts[0] if known_contacts else None,
            "known_contacts": known_contacts,
        }

    def _build_active_appointment_memory(self) -> List[Dict[str, str]]:
        appointments = self.entities.get("appointments", [])
        if not isinstance(appointments, list):
            return []

        active = [appointment for appointment in appointments if appointment.get("status") == "booked"]
        active.sort(key=self._appointment_sort_key, reverse=True)
        return [
            {
                "id": str(appointment.get("id", "")),
                "summary": self._format_appointment_memory(appointment),
            }
            for appointment in active[:4]
        ]

    def _build_service_history(self) -> List[str]:
        services: List[str] = []
        current_type = str(self.entities.get("appointment_type") or "").strip()
        if current_type:
            services.append(current_type)

        appointments = self.entities.get("appointments", [])
        if isinstance(appointments, list):
            for appointment in appointments:
                appointment_type = str(appointment.get("appointment_type") or "").strip()
                if appointment_type:
                    services.append(appointment_type)

        return self._dedupe_preserve_order(services)[:6]

    def _build_conversation_summary(self) -> str:
        store = self._memory_store()
        patient_profile = store.get("patient_profile") or {}
        active_appointments = store.get("active_appointments") or []
        milestones = store.get("milestones") or []

        parts = []
        if patient_profile.get("primary_name"):
            parts.append(f"Known patient: {patient_profile['primary_name']}")
        if active_appointments:
            parts.append(f"Active appointments: {len(active_appointments)}")
        if self.intent and self.state:
            parts.append(f"Current task: {self.intent.value} -> {self.state.value}")
        if milestones:
            parts.append(f"Latest milestone: {milestones[0]['summary']}")
        return " | ".join(parts)[:400] or "No durable memory yet."

    def _format_appointment_memory(self, appointment: Dict[str, object]) -> str:
        name = str(appointment.get("name") or "unknown patient")
        appointment_type = str(appointment.get("appointment_type") or "appointment")
        appointment_value = str(appointment.get("appointment_datetime") or "")
        try:
            appointment_label = format_datetime_label(datetime.fromisoformat(appointment_value))
        except ValueError:
            appointment_label = appointment_value or "unknown time"
        return f"{appointment_type} for {name} on {appointment_label}"

    @staticmethod
    def _appointment_sort_key(appointment: Dict[str, object]) -> str:
        return str(appointment.get("appointment_datetime") or "")

    @staticmethod
    def _dedupe_preserve_order(values: List[str]) -> List[str]:
        deduped: List[str] = []
        seen = set()
        for value in values:
            normalized = value.strip()
            if not normalized:
                continue
            marker = normalized.lower()
            if marker in seen:
                continue
            seen.add(marker)
            deduped.append(normalized)
        return deduped

    @staticmethod
    def _format_snapshot_value(key: str, value):
        if value is None:
            return None
        if key.endswith("datetime") and isinstance(value, str):
            try:
                return format_datetime_label(datetime.fromisoformat(value))
            except ValueError:
                return value
        return value


APPOINTMENT_DURATION_MINUTES = {
    "routine check-up": 30,
    "cleaning": 45,
    "filling": 60,
    "teeth whitening": 60,
    "orthodontic consultation": 45,
    "root canal": 90,
    "emergency care": 60,
}


def _get_appointments(session: SessionMemory) -> List[dict]:
    appointments = session.entities.setdefault("appointments", [])
    if not isinstance(appointments, list):
        appointments = []
        session.entities["appointments"] = appointments
    return appointments


def _active_appointments(session: SessionMemory) -> List[dict]:
    return [appointment for appointment in _get_appointments(session) if appointment.get("status") == "booked"]


def _latest_active_appointment(session: SessionMemory) -> Optional[dict]:
    active = _active_appointments(session)
    if not active:
        return None
    return max(active, key=_appointment_datetime)


def _appointments_for_name(session: SessionMemory, name: str) -> List[dict]:
    return [
        appointment
        for appointment in _active_appointments(session)
        if names_match(str(appointment.get("name", "")), name)
    ]


def _appointment_datetime(appointment: dict) -> datetime:
    return datetime.fromisoformat(str(appointment["appointment_datetime"]))


def _appointment_duration_minutes(appointment_type: str) -> int:
    return APPOINTMENT_DURATION_MINUTES.get(appointment_type, 60)


def _appointment_label(appointment: dict) -> str:
    return f"{appointment['appointment_type']} on {format_datetime_label(_appointment_datetime(appointment))}"


def _find_appointment_by_id(session: SessionMemory, appointment_id: str) -> Optional[dict]:
    for appointment in _get_appointments(session):
        if appointment.get("id") == appointment_id:
            return appointment
    return None


def _find_matching_appointment(candidates: List[dict], user_message: str) -> Optional[dict]:
    lowered = user_message.lower()
    parsed_datetime = parse_preferred_datetime(user_message)
    matches = []

    for appointment in candidates:
        appointment_time = _appointment_datetime(appointment)
        if parsed_datetime and appointment_time == parsed_datetime:
            matches.append(appointment)
            continue
        if appointment["appointment_type"] in lowered:
            matches.append(appointment)
            continue
        if appointment_time.strftime("%A").lower() in lowered:
            matches.append(appointment)

    if len(matches) == 1:
        return matches[0]
    return None


def _resolve_name_from_message(session: SessionMemory, user_message: str) -> str:
    if references_existing_name(user_message):
        if session.get_entity("name"):
            return str(session.get_entity("name"))
        active_names = {str(appointment.get("name", "")).strip() for appointment in _active_appointments(session) if appointment.get("name")}
        if len(active_names) == 1:
            return next(iter(active_names))
        patient_profile = session.long_term_memory.get("patient_profile", {}) if isinstance(session.long_term_memory, dict) else {}
        if patient_profile.get("primary_name"):
            return str(patient_profile["primary_name"])
    return extract_patient_name(user_message)


def _resolve_contact_from_message(user_message: str) -> Optional[str]:
    return extract_contact_info(user_message)


def _resolve_contact_from_session_or_memory(session: SessionMemory, user_message: str) -> Optional[str]:
    direct_contact = extract_contact_info(user_message)
    if direct_contact:
        return direct_contact
    if references_existing_contact(user_message):
        if session.get_entity("contact"):
            return str(session.get_entity("contact"))
        patient_profile = session.long_term_memory.get("patient_profile", {}) if isinstance(session.long_term_memory, dict) else {}
        if patient_profile.get("primary_contact"):
            return str(patient_profile["primary_contact"])
        latest = _latest_active_appointment(session)
        if latest and latest.get("contact"):
            return str(latest["contact"])
    return None


def _match_appointments_from_message(session: SessionMemory, user_message: str) -> List[dict]:
    active = _active_appointments(session)
    if not active:
        return []

    patient_name = _resolve_name_from_message(session, user_message).strip()
    if patient_name:
        matches = _appointments_for_name(session, patient_name)
        if matches:
            return matches

    matched = _find_matching_appointment(active, user_message)
    if matched is not None:
        return [matched]

    if references_existing_appointment(user_message):
        latest = _latest_active_appointment(session)
        return [latest] if latest is not None else []

    if len(active) == 1:
        return list(active)
    return []


def _stored_booking_datetime(session: SessionMemory) -> Optional[datetime]:
    appointment_value = session.get_entity("appointment_datetime")
    if appointment_value:
        return datetime.fromisoformat(str(appointment_value))
    pending_value = session.get_entity("pending_appointment_datetime")
    if pending_value:
        return datetime.fromisoformat(str(pending_value))
    return None


def _capture_booking_prefill(session: SessionMemory, user_message: str) -> None:
    appointment_type = normalize_appointment_type(user_message)
    if appointment_type:
        session.set_entity("pending_appointment_type", appointment_type)

    appointment_datetime = parse_preferred_datetime(user_message)
    if appointment_datetime is not None:
        session.set_entity("pending_appointment_datetime", appointment_datetime.isoformat())


def _booking_prefill_feedback(session: SessionMemory) -> Optional[str]:
    appointment_datetime = _stored_booking_datetime(session)
    if appointment_datetime is None:
        return None

    valid, error_message = validate_booking_datetime(appointment_datetime, is_emergency=False)
    if valid:
        return None

    if "open" in error_message.lower() or "closed" in error_message.lower():
        return error_message
    return None


def _is_casual_turn(user_message: str) -> bool:
    lowered = user_message.lower().strip()
    casual_phrases = [
        "bye",
        "goodbye",
        "thanks",
        "thank you",
        "no thanks",
        "that's all",
        "thats all",
        "okay",
        "ok",
        "alright",
        "sounds good",
        "what were we doing",
        "where were we",
        "can you repeat that",
        "repeat that",
        "say that again",
    ]
    return any(phrase in lowered for phrase in casual_phrases)


def _consume_pending_booking_type(session: SessionMemory) -> Optional[str]:
    value = session.entities.pop("pending_appointment_type", None)
    if value:
        return str(value)
    return None


def _validate_and_store_booking_datetime(session: SessionMemory, appointment_datetime: datetime) -> Optional[str]:
    is_emergency = session.get_entity("appointment_type") == "emergency care"
    valid, error_message = validate_booking_datetime(appointment_datetime, is_emergency=is_emergency)
    if not valid:
        return error_message

    if _has_conflict(session, appointment_datetime, session.get_entity("appointment_type")):
        return "That time is unavailable because it overlaps with another appointment already saved in this session. Please choose a different time."

    session.set_entity("appointment_datetime", appointment_datetime.isoformat())
    session.entities.pop("pending_appointment_datetime", None)
    return None


def _has_conflict(session: SessionMemory, requested_datetime: datetime, appointment_type: str, exclude_appointment_id: Optional[str] = None) -> bool:
    requested_end = requested_datetime + timedelta(minutes=_appointment_duration_minutes(appointment_type))

    for appointment in _active_appointments(session):
        if appointment.get("id") == exclude_appointment_id:
            continue

        current_start = _appointment_datetime(appointment)
        current_end = current_start + timedelta(minutes=_appointment_duration_minutes(appointment["appointment_type"]))

        if requested_datetime < current_end and requested_end > current_start:
            return True

    return False


@dataclass
class AssistantReply:
    text: str
    intent: str
    state: str
    session: dict
    context: Optional[dict] = None


class ConversationService:
    def __init__(
        self,
        llm: Optional[OllamaLLM] = None,
        use_llm_for_general: Optional[bool] = None,
        llm_history_turns: Optional[int] = None,
        runtime: Optional[RAGToolRuntime] = None,
    ):
        self.llm = llm or OllamaLLM()
        self.use_llm_for_general = (
            use_llm_for_general
            if use_llm_for_general is not None
            else os.getenv("USE_LLM_GENERAL", "true").strip().lower() == "true"
        )
        self.llm_history_turns = llm_history_turns or int(os.getenv("LLM_HISTORY_TURNS", "3"))
        self.runtime = runtime

    async def reply(self, session: SessionMemory, user_message: str) -> AssistantReply:
        session.policy_flags.pop("_assistant_context", None)
        reply_text = await self._generate_reply(session, user_message)
        context = session.policy_flags.pop("_assistant_context", None)
        if self.runtime is not None:
            await self.runtime.record_turn(session, user_message, reply_text)
        session.remember_exchange(user_message, reply_text)
        return AssistantReply(
            text=reply_text,
            intent=session.intent.value if session.intent else Intent.OUT_OF_SCOPE.value,
            state=session.state.value if session.state else "IDLE",
            session=session.to_dict(),
            context=context,
        )

    async def stream_reply(self, session: SessionMemory, user_message: str) -> AsyncGenerator[str, None]:
        session.policy_flags.pop("_assistant_context", None)
        reply_text = await self._generate_reply(session, user_message)
        for token in self._chunk_text(reply_text):
            yield token
            await asyncio.sleep(0)
        if self.runtime is not None:
            await self.runtime.record_turn(session, user_message, reply_text)
        session.remember_exchange(user_message, reply_text)

    async def _generate_reply(self, session: SessionMemory, user_message: str) -> str:
        detected_intent = detect_intent(user_message)
        completed_states = {BookingState.COMPLETE, CancelState.COMPLETE, RescheduleState.COMPLETE, ModifyState.COMPLETE}

        follow_up_reply = self._handle_session_follow_up(session, user_message)
        if follow_up_reply is not None:
            return follow_up_reply

        casual_reply = self._handle_contextual_casual_turn(session, user_message)
        if casual_reply is not None:
            return casual_reply

        if session.state in completed_states and detected_intent in TASK_INTENTS:
            self._start_new_flow(session, detected_intent)
            if detected_intent == Intent.BOOK_APPOINTMENT:
                _capture_booking_prefill(session, user_message)
            if detected_intent == Intent.MODIFY_APPOINTMENT:
                return self._handle_modify(session, user_message)
            if detected_intent == Intent.BOOK_APPOINTMENT:
                return self._initial_booking_prompt(session)
            return self._initial_prompt_for_intent(session.intent)

        if self._should_switch_intent(session, user_message, detected_intent):
            self._start_new_flow(session, detected_intent)
            if detected_intent == Intent.BOOK_APPOINTMENT:
                _capture_booking_prefill(session, user_message)
            if detected_intent == Intent.MODIFY_APPOINTMENT:
                return self._handle_modify(session, user_message)
            if detected_intent == Intent.BOOK_APPOINTMENT:
                return self._initial_booking_prompt(session)
            return self._initial_prompt_for_intent(session.intent)

        if session.intent is None:
            if detected_intent in TASK_INTENTS:
                self._start_new_flow(session, detected_intent)
                if detected_intent == Intent.BOOK_APPOINTMENT:
                    _capture_booking_prefill(session, user_message)
                if detected_intent == Intent.MODIFY_APPOINTMENT:
                    return self._handle_modify(session, user_message)
                if detected_intent == Intent.BOOK_APPOINTMENT:
                    return self._initial_booking_prompt(session)
                return self._initial_prompt_for_intent(session.intent)
            return await self._handle_general(session, user_message, detected_intent)

        if session.intent == Intent.BOOK_APPOINTMENT:
            return self._handle_booking(session, user_message)
        if session.intent == Intent.CANCEL_APPOINTMENT:
            return self._handle_cancel(session, user_message)
        if session.intent == Intent.RESCHEDULE_APPOINTMENT:
            return self._handle_reschedule(session, user_message)
        if session.intent == Intent.MODIFY_APPOINTMENT:
            return self._handle_modify(session, user_message)
        return await self._handle_general(session, user_message, detected_intent)

    def _should_switch_intent(self, session: SessionMemory, user_message: str, detected_intent: Intent) -> bool:
        confirmation = interpret_confirmation(user_message)
        if session.intent is None or detected_intent not in TASK_INTENTS:
            return False
        if session.state in {BookingState.COMPLETE, CancelState.COMPLETE, RescheduleState.COMPLETE, ModifyState.COMPLETE}:
            return detected_intent != session.intent
        return detected_intent != session.intent and confirmation is None

    def _start_new_flow(self, session: SessionMemory, intent: Intent) -> None:
        persistent_appointments = list(_get_appointments(session))
        session.intent = intent
        session.state = get_initial_state(intent)
        session.entities = {"appointments": persistent_appointments}
        session.policy_flags = {}

    def _initial_prompt_for_intent(self, intent: Optional[Intent]) -> str:
        if intent == Intent.BOOK_APPOINTMENT:
            return "I'd be glad to help with that. May I have your full name, please?"
        if intent == Intent.CANCEL_APPOINTMENT:
            return "I can help cancel your appointment. Could I have the name the appointment is under?"
        if intent == Intent.RESCHEDULE_APPOINTMENT:
            return "I can help reschedule that. Could I have the name the appointment is under?"
        if intent == Intent.MODIFY_APPOINTMENT:
            return "I can update the contact details for an existing appointment. Which booking would you like me to update?"
        return "How can I help you with dental scheduling today?"

    def _initial_booking_prompt(self, session: SessionMemory) -> str:
        prompt = "I'd be glad to help with that. May I have your full name, please?"
        feedback = _booking_prefill_feedback(session)
        if feedback:
            return f"{feedback} {prompt}"
        return prompt

    def _current_step_prompt(self, session: SessionMemory) -> Optional[str]:
        if session.intent == Intent.BOOK_APPOINTMENT:
            if session.state == BookingState.COLLECT_NAME:
                return "We were booking your appointment. May I have your full name, please?"
            if session.state == BookingState.COLLECT_TYPE:
                return "We were choosing the appointment type. Please pick one: routine check-up, cleaning, filling, teeth whitening, orthodontic consultation, root canal, or emergency care."
            if session.state == BookingState.COLLECT_DATETIME:
                return "We were choosing the appointment time. Please share the day and time, for example Monday at 4 PM."
            if session.state == BookingState.COLLECT_CONTACT:
                return "We were almost done. Could I get your email address or phone number for the confirmation?"
            if session.state == BookingState.CONFIRM:
                return "We were at the confirmation step. Please reply yes to book it or no to change the time."
        if session.intent == Intent.CANCEL_APPOINTMENT:
            return "We were working on your cancellation. Please tell me the booking name or the appointment you want to cancel."
        if session.intent == Intent.RESCHEDULE_APPOINTMENT:
            return "We were rescheduling your appointment. Please tell me the booking name or the appointment you want to move."
        if session.intent == Intent.MODIFY_APPOINTMENT:
            return "We were updating your booking details. Please tell me which appointment you want to update."
        return None

    def _handle_contextual_casual_turn(self, session: SessionMemory, user_message: str) -> Optional[str]:
        if not _is_casual_turn(user_message):
            return None

        lowered = user_message.lower().strip()
        step_prompt = self._current_step_prompt(session)

        if session.intent in TASK_INTENTS and session.state not in {BookingState.COMPLETE, CancelState.COMPLETE, RescheduleState.COMPLETE, ModifyState.COMPLETE}:
            if any(phrase in lowered for phrase in ["bye", "goodbye"]):
                return "Goodbye for now. I'll keep this booking context here, and we can continue when you're ready."
            if any(phrase in lowered for phrase in ["what were we doing", "where were we", "can you repeat that", "repeat that", "say that again"]):
                return step_prompt
            if any(phrase in lowered for phrase in ["thanks", "thank you", "okay", "ok", "alright", "sounds good"]):
                return f"Sure. {step_prompt}"
            if any(phrase in lowered for phrase in ["no thanks", "that's all", "thats all"]):
                return "No problem. If you want to continue later, I can pick up from where we left off."

        if session.history:
            if any(phrase in lowered for phrase in ["bye", "goodbye"]):
                return "Goodbye. I'll keep the conversation context available if you come back."
            if any(phrase in lowered for phrase in ["thanks", "thank you"]):
                return "You're welcome. I'm here if you need anything else."

        return None

    def _handle_session_follow_up(self, session: SessionMemory, user_message: str) -> Optional[str]:
        if session.state not in {BookingState.COMPLETE, CancelState.COMPLETE, RescheduleState.COMPLETE, ModifyState.COMPLETE}:
            return None

        lowered = user_message.lower()
        latest = _latest_active_appointment(session)
        if latest is None:
            if any(token in lowered for token in ["bye", "goodbye", "thanks", "thank you", "no thanks", "that's all", "thats all"]):
                return "You're all set. Goodbye, and feel free to come back if you need help with another appointment."
            return None

        if any(token in lowered for token in ["bye", "goodbye"]):
            return "Goodbye. Your appointment is still on the schedule, and I can help again anytime."

        if any(token in lowered for token in ["thanks", "thank you", "no thanks", "that's all", "thats all"]):
            return "You're welcome. Your appointment is still booked, and I can help again whenever you need me."

        if any(phrase in lowered for phrase in ["under what name", "what name", "name on the booking", "who is it under", "under ehat name"]):
            return f"That appointment is under the name {latest['name']}."

        wants_repeat = any(token in lowered for token in ["repeat", "rip"])
        mentions_details = any(token in lowered for token in ["detail", "details", "appointment", "booking"])
        if any(phrase in lowered for phrase in ["repeat the details", "repeat the detail", "repeat details", "details once", "what are the details"]) or (wants_repeat and mentions_details):
            return (
                f"Your current booked appointment is {_appointment_label(latest)} for {latest['name']}, "
                f"with confirmation sent to {latest['contact']}."
            )

        if any(phrase in lowered for phrase in ["what email", "which email", "what contact", "which contact", "what phone"]):
            return f"The contact on file for that appointment is {latest['contact']}."

        return None

    def _handle_booking(self, session: SessionMemory, user_message: str) -> str:
        if session.state == BookingState.COLLECT_NAME:
            patient_name = _resolve_name_from_message(session, user_message)
            session.set_entity("name", patient_name)
            _capture_booking_prefill(session, user_message)
            first_name = session.get_entity("name").split()[0]
            inferred_type = _consume_pending_booking_type(session)
            if inferred_type:
                session.set_entity("appointment_type", inferred_type)
                appointment_datetime = _stored_booking_datetime(session)
                if appointment_datetime is not None:
                    validation_error = _validate_and_store_booking_datetime(session, appointment_datetime)
                    if validation_error is None:
                        session.state = BookingState.COLLECT_CONTACT
                        return f"Thanks, {first_name}. Could I get your email address or phone number for the confirmation?"
                    session.state = BookingState.COLLECT_DATETIME
                    return validation_error
                session.state = BookingState.COLLECT_DATETIME
                return f"Thanks, {first_name}. What date and time would you prefer? For example, Thursday at 10 AM."

            session.state = BookingState.COLLECT_TYPE
            return (
                f"Thanks, {first_name}. What type of appointment do you need: routine check-up, cleaning, "
                "filling, teeth whitening, orthodontic consultation, root canal, or emergency care?"
            )

        if session.state == BookingState.COLLECT_TYPE:
            _capture_booking_prefill(session, user_message)
            appointment_type = normalize_appointment_type(user_message) or _consume_pending_booking_type(session)
            if appointment_type is None:
                return "I didn't recognize that appointment type. Please choose one of the listed dental services."
            session.set_entity("appointment_type", appointment_type)
            appointment_datetime = _stored_booking_datetime(session)
            if appointment_datetime is not None:
                validation_error = _validate_and_store_booking_datetime(session, appointment_datetime)
                if validation_error is None:
                    session.state = BookingState.COLLECT_CONTACT
                    return "Could I get your email address or phone number for the confirmation?"
                session.state = BookingState.COLLECT_DATETIME
                return validation_error
            session.state = BookingState.COLLECT_DATETIME
            return "What date and time would you prefer? For example, Thursday at 10 AM."

        if session.state == BookingState.COLLECT_DATETIME:
            _capture_booking_prefill(session, user_message)
            appointment_datetime = _stored_booking_datetime(session)
            if appointment_datetime is None:
                return "I didn't catch the requested slot. Please share the day and time, for example Thursday at 10 AM."

            validation_error = _validate_and_store_booking_datetime(session, appointment_datetime)
            if validation_error is not None:
                return validation_error
            session.state = BookingState.COLLECT_CONTACT
            return "Could I get your email address or phone number for the confirmation?"

        if session.state == BookingState.COLLECT_CONTACT:
            contact = _resolve_contact_from_session_or_memory(session, user_message)
            if not contact or not is_valid_contact_info(contact):
                return "Please share a valid email address or phone number so I can send the confirmation."
            session.set_entity("contact", contact)
            session.state = BookingState.CONFIRM
            appointment_datetime = datetime.fromisoformat(session.get_entity("appointment_datetime"))
            return (
                f"To confirm: {session.get_entity('appointment_type')} for {session.get_entity('name')} on "
                f"{format_datetime_label(appointment_datetime)}, with confirmation sent to {session.get_entity('contact')}. "
                "Should I book it?"
            )

        if session.state == BookingState.CONFIRM:
            confirmation = interpret_confirmation(user_message)
            if confirmation is True:
                appointment_datetime = datetime.fromisoformat(session.get_entity("appointment_datetime"))
                appointment = {
                    "id": str(uuid.uuid4()),
                    "name": session.get_entity("name"),
                    "appointment_type": session.get_entity("appointment_type"),
                    "appointment_datetime": appointment_datetime.isoformat(),
                    "contact": session.get_entity("contact"),
                    "status": "booked",
                }
                _get_appointments(session).append(appointment)
                session.remember_event(
                    f"Booked {appointment['appointment_type']} for {appointment['name']} on {format_datetime_label(appointment_datetime)}.",
                    key=f"book:{appointment['id']}",
                )
                session.state = BookingState.COMPLETE
                return (
                    f"Your appointment is confirmed for {format_datetime_label(appointment_datetime)}. "
                    "Please arrive 10 minutes early. Is there anything else I can help you with?"
                )
            if confirmation is False:
                session.state = BookingState.COLLECT_DATETIME
                return "No problem. What new date and time would you prefer?"
            return "Please reply with yes to confirm the booking or no to change the time."

        session.intent = None
        session.state = None
        return "If you need anything else, I can help with another dental appointment request."

    def _handle_modify(self, session: SessionMemory, user_message: str) -> str:
        if session.state == ModifyState.COLLECT_APPOINTMENT:
            matches = _match_appointments_from_message(session, user_message)
            proposed_contact = _resolve_contact_from_session_or_memory(session, user_message)

            if not matches:
                session.state = ModifyState.COMPLETE
                return "I couldn't find an active appointment to update in this session. Would you like to book a new appointment instead?"

            if len(matches) == 1:
                selected = matches[0]
                session.set_entity("selected_appointment_id", selected["id"])
                session.set_entity("name", selected["name"])
                if proposed_contact and is_valid_contact_info(proposed_contact):
                    session.set_entity("pending_contact", proposed_contact)
                    session.state = ModifyState.CONFIRM
                    return (
                        f"I found your {_appointment_label(selected)}. "
                        f"Should I update the contact on file to {proposed_contact}?"
                    )
                session.state = ModifyState.COLLECT_CONTACT
                return f"I found your {_appointment_label(selected)}. What email address or phone number should I use instead?"

            session.set_entity("candidate_appointment_ids", [appointment["id"] for appointment in matches])
            session.state = ModifyState.CONFIRM_APPOINTMENT
            options = "; ".join(_appointment_label(appointment) for appointment in matches[:3])
            return f"I found multiple appointments that may match: {options}. Please tell me which one you'd like to update."

        if session.state == ModifyState.CONFIRM_APPOINTMENT:
            candidate_ids = session.get_entity("candidate_appointment_ids", [])
            candidates = [
                appointment
                for appointment_id in candidate_ids
                for appointment in [_find_appointment_by_id(session, appointment_id)]
                if appointment and appointment.get("status") == "booked"
            ]
            selected = _find_matching_appointment(candidates, user_message)
            if selected is None:
                return "Please tell me the appointment day, time, or type so I can identify which booking to update."

            session.set_entity("selected_appointment_id", selected["id"])
            session.entities.pop("candidate_appointment_ids", None)
            proposed_contact = _resolve_contact_from_session_or_memory(session, user_message)
            if proposed_contact and is_valid_contact_info(proposed_contact):
                session.set_entity("pending_contact", proposed_contact)
                session.state = ModifyState.CONFIRM
                return (
                    f"I found your {_appointment_label(selected)}. "
                    f"Should I update the contact on file to {proposed_contact}?"
                )
            session.state = ModifyState.COLLECT_CONTACT
            return f"I found your {_appointment_label(selected)}. What email address or phone number should I use instead?"

        if session.state == ModifyState.COLLECT_CONTACT:
            selected = _find_appointment_by_id(session, session.get_entity("selected_appointment_id"))
            if selected is None or selected.get("status") != "booked":
                session.state = ModifyState.COMPLETE
                return "I couldn't find an active appointment to update. Would you like help booking a new one?"

            contact = _resolve_contact_from_session_or_memory(session, user_message)
            if not contact or not is_valid_contact_info(contact):
                return "Please share a valid email address or phone number for the updated confirmation details."
            session.set_entity("pending_contact", contact)
            session.state = ModifyState.CONFIRM
            return f"To confirm, should I update the contact for your {_appointment_label(selected)} to {contact}?"

        if session.state == ModifyState.CONFIRM:
            selected = _find_appointment_by_id(session, session.get_entity("selected_appointment_id"))
            if selected is None or selected.get("status") != "booked":
                session.state = ModifyState.COMPLETE
                return "I couldn't find an active appointment to update. Would you like help booking a new one?"

            confirmation = interpret_confirmation(user_message)
            if confirmation is True:
                updated_contact = session.get_entity("pending_contact")
                selected["contact"] = updated_contact
                session.set_entity("contact", updated_contact)
                session.set_entity("name", selected["name"])
                session.remember_event(
                    f"Updated contact for {_appointment_label(selected)} to {updated_contact}.",
                    key=f"contact-update:{selected['id']}",
                )
                session.state = ModifyState.COMPLETE
                session.entities.pop("candidate_appointment_ids", None)
                session.entities.pop("selected_appointment_id", None)
                session.entities.pop("pending_contact", None)
                return (
                    f"Done. I updated the contact for your {_appointment_label(selected)} to {updated_contact}. "
                    "Is there anything else I can help you with?"
                )
            if confirmation is False:
                session.state = ModifyState.COLLECT_CONTACT
                return "No problem. What email address or phone number should I use instead?"
            return "Please reply yes to update the contact details or no to enter a different email or phone number."

        session.intent = None
        session.state = None
        return "If you need anything else, I can help with another dental appointment request."

    def _handle_cancel(self, session: SessionMemory, user_message: str) -> str:
        if session.state == CancelState.COLLECT_NAME:
            patient_name = _resolve_name_from_message(session, user_message)
            matches = _appointments_for_name(session, patient_name)
            session.set_entity("name", patient_name)

            if not matches:
                session.state = CancelState.COMPLETE
                return "I couldn't find an active appointment under that name in this session. Would you like to book a new appointment instead?"

            if len(matches) == 1:
                selected = matches[0]
                session.set_entity("selected_appointment_id", selected["id"])
                session.state = CancelState.CONFIRM_APPOINTMENT
                return f"I found your {_appointment_label(selected)}. Is that the appointment you'd like to cancel?"

            session.set_entity("candidate_appointment_ids", [appointment["id"] for appointment in matches])
            session.state = CancelState.CONFIRM_APPOINTMENT
            options = "; ".join(_appointment_label(appointment) for appointment in matches[:3])
            return f"I found multiple appointments for {patient_name}: {options}. Please tell me which one you'd like to cancel."

        if session.state == CancelState.CONFIRM_APPOINTMENT:
            candidate_ids = session.get_entity("candidate_appointment_ids", [])
            if candidate_ids and not session.get_entity("selected_appointment_id"):
                candidates = [
                    appointment
                    for appointment_id in candidate_ids
                    for appointment in [_find_appointment_by_id(session, appointment_id)]
                    if appointment and appointment.get("status") == "booked"
                ]
                selected = _find_matching_appointment(candidates, user_message)
                if selected is not None:
                    session.set_entity("selected_appointment_id", selected["id"])
                    session.entities.pop("candidate_appointment_ids", None)
                    return f"I found your {_appointment_label(selected)}. Is that the appointment you'd like to cancel?"
                return "Please tell me the appointment day, time, or type so I can identify which booking to cancel."

            selected = _find_appointment_by_id(session, session.get_entity("selected_appointment_id"))
            if selected is None or selected.get("status") != "booked":
                session.state = CancelState.COMPLETE
                return "I couldn't find an active appointment to cancel. Would you like help booking a new one?"

            confirmation = interpret_confirmation(user_message)
            if confirmation is True:
                appointment_datetime = _appointment_datetime(selected)
                if is_within_cancellation_window(appointment_datetime):
                    session.policy_flags["late_cancellation"] = True
                    session.state = CancelState.APPLY_POLICY
                    return "This appointment is within 24 hours, so a $25 late cancellation fee may apply. Would you still like to proceed?"
                selected["status"] = "cancelled"
                session.remember_event(
                    f"Cancelled {_appointment_label(selected)}.",
                    key=f"cancel:{selected['id']}",
                )
                session.state = CancelState.CONFIRM_CANCEL
                return f"Your {_appointment_label(selected)} has been cancelled. Would you like to reschedule for a future date?"
            if confirmation is False:
                session.entities.pop("selected_appointment_id", None)
                return "Okay. Please tell me the correct appointment details or the name on the booking."
            return "Please reply yes if that is the appointment to cancel, or no if it is not."

        if session.state == CancelState.APPLY_POLICY:
            selected = _find_appointment_by_id(session, session.get_entity("selected_appointment_id"))
            if selected is None or selected.get("status") != "booked":
                session.state = CancelState.COMPLETE
                return "I couldn't find an active appointment to cancel. Would you like help booking a new one?"
            confirmation = interpret_confirmation(user_message)
            if confirmation is True:
                selected["status"] = "cancelled"
                session.remember_event(
                    f"Cancelled {_appointment_label(selected)} after the late cancellation warning.",
                    key=f"cancel:{selected['id']}",
                )
                session.state = CancelState.CONFIRM_CANCEL
                return f"Understood. Your {_appointment_label(selected)} has been cancelled. Would you like to reschedule for a future date?"
            if confirmation is False:
                session.state = CancelState.COMPLETE
                return "No problem. I have left the appointment in place. Is there anything else I can help you with?"
            return "Please reply yes to continue with the cancellation or no to keep the appointment."

        if session.state == CancelState.CONFIRM_CANCEL:
            confirmation = interpret_confirmation(user_message)
            if confirmation is True:
                selected = _find_appointment_by_id(session, session.get_entity("selected_appointment_id"))
                if selected is not None:
                    session.set_entity("name", selected["name"])
                    session.set_entity("appointment_type", selected["appointment_type"])
                    session.set_entity("contact", selected["contact"])
                session.entities.pop("candidate_appointment_ids", None)
                session.entities.pop("selected_appointment_id", None)
                session.intent = Intent.BOOK_APPOINTMENT
                session.state = BookingState.COLLECT_DATETIME
                return "Sure. What new date and time would you prefer?"
            session.state = CancelState.COMPLETE
            session.entities.pop("candidate_appointment_ids", None)
            session.entities.pop("selected_appointment_id", None)
            return "Understood. Reach out anytime if you'd like to book again."

        session.intent = None
        session.state = None
        return "If you need anything else, I can help with another dental appointment request."

    def _handle_reschedule(self, session: SessionMemory, user_message: str) -> str:
        if session.state == RescheduleState.COLLECT_NAME:
            patient_name = _resolve_name_from_message(session, user_message)
            matches = _appointments_for_name(session, patient_name)
            session.set_entity("name", patient_name)

            if not matches:
                session.state = RescheduleState.COMPLETE
                return "I couldn't find an active appointment under that name in this session. Would you like to book a new one?"

            if len(matches) == 1:
                selected = matches[0]
                session.set_entity("selected_appointment_id", selected["id"])
                session.state = RescheduleState.CONFIRM_APPOINTMENT
                return f"I found your {_appointment_label(selected)}. Is that the one you'd like to reschedule?"

            session.set_entity("candidate_appointment_ids", [appointment["id"] for appointment in matches])
            session.state = RescheduleState.CONFIRM_APPOINTMENT
            options = "; ".join(_appointment_label(appointment) for appointment in matches[:3])
            return f"I found multiple appointments for {patient_name}: {options}. Please tell me which one you'd like to reschedule."

        if session.state == RescheduleState.CONFIRM_APPOINTMENT:
            candidate_ids = session.get_entity("candidate_appointment_ids", [])
            if candidate_ids and not session.get_entity("selected_appointment_id"):
                candidates = [
                    appointment
                    for appointment_id in candidate_ids
                    for appointment in [_find_appointment_by_id(session, appointment_id)]
                    if appointment and appointment.get("status") == "booked"
                ]
                selected = _find_matching_appointment(candidates, user_message)
                if selected is not None:
                    session.set_entity("selected_appointment_id", selected["id"])
                    session.entities.pop("candidate_appointment_ids", None)
                    return f"I found your {_appointment_label(selected)}. Is that the one you'd like to reschedule?"
                return "Please tell me the appointment day, time, or type so I can identify which booking to reschedule."

            confirmation = interpret_confirmation(user_message)
            if confirmation is True:
                selected = _find_appointment_by_id(session, session.get_entity("selected_appointment_id"))
                if selected is None or selected.get("status") != "booked":
                    session.state = RescheduleState.COMPLETE
                    return "I couldn't find an active appointment to reschedule. Would you like to book a new one instead?"
                session.state = RescheduleState.COLLECT_NEW_DATETIME
                return "What new date and time would you prefer?"
            if confirmation is False:
                return "Please tell me which appointment you'd like to reschedule."
            return "Please reply yes if that's the appointment, or no if it is not."

        if session.state == RescheduleState.COLLECT_NEW_DATETIME:
            new_datetime = parse_preferred_datetime(user_message)
            if new_datetime is None:
                return "I didn't catch the new slot. Please share the day and time, for example Monday at 2 PM."
            selected = _find_appointment_by_id(session, session.get_entity("selected_appointment_id"))
            if selected is None or selected.get("status") != "booked":
                session.state = RescheduleState.COMPLETE
                return "I couldn't find an active appointment to reschedule. Would you like to book a new one instead?"

            valid, error_message = validate_booking_datetime(
                new_datetime,
                is_emergency=selected["appointment_type"] == "emergency care",
            )
            if not valid:
                return error_message

            if _has_conflict(
                session,
                new_datetime,
                selected["appointment_type"],
                exclude_appointment_id=selected["id"],
            ):
                return "That time is unavailable because it overlaps with another appointment already saved in this session. Please choose a different time."
            session.set_entity("new_appointment_datetime", new_datetime.isoformat())
            session.state = RescheduleState.CONFIRM
            return f"To confirm, should I move your {_appointment_label(selected)} to {format_datetime_label(new_datetime)}?"

        if session.state == RescheduleState.CONFIRM:
            confirmation = interpret_confirmation(user_message)
            if confirmation is True:
                selected = _find_appointment_by_id(session, session.get_entity("selected_appointment_id"))
                if selected is None or selected.get("status") != "booked":
                    session.state = RescheduleState.COMPLETE
                    return "I couldn't find an active appointment to reschedule. Would you like to book a new one instead?"
                new_datetime = datetime.fromisoformat(session.get_entity("new_appointment_datetime"))
                selected["appointment_datetime"] = new_datetime.isoformat()
                session.remember_event(
                    f"Rescheduled {_appointment_label(selected)}.",
                    key=f"reschedule:{selected['id']}",
                )
                session.state = RescheduleState.COMPLETE
                session.entities.pop("candidate_appointment_ids", None)
                session.entities.pop("selected_appointment_id", None)
                return f"Your appointment has been rescheduled to {format_datetime_label(new_datetime)}. A confirmation will be sent to your contact on file."
            if confirmation is False:
                session.state = RescheduleState.COLLECT_NEW_DATETIME
                return "No problem. What new date and time would you prefer instead?"
            return "Please reply yes to confirm the new slot or no to pick another time."

        session.intent = None
        session.state = None
        return "If you need anything else, I can help with another dental appointment request."

    async def _handle_general(self, session: SessionMemory, user_message: str, detected_intent: Intent) -> str:
        session.intent = None
        session.state = None
        session.refresh_memory_state()
        fallback = self._fallback_general_response(user_message, detected_intent)
        if self.runtime is not None:
            response, context = await self.runtime.answer_general(
                session=session,
                user_message=user_message,
                fallback_text=fallback,
                llm=self.llm if self.use_llm_for_general else None,
                llm_history_turns=self.llm_history_turns,
            )
            session.policy_flags["_assistant_context"] = context
            return response
        if not self.use_llm_for_general:
            return fallback
        if not self._should_use_llm_for_general(session, user_message, detected_intent):
            return fallback
        try:
            response = await self.llm.chat(
                build_general_prompt(session.snapshot()),
                session.llm_history(self.llm_history_turns),
                user_message,
            )
            return response or fallback
        except LLMUnavailableError:
            return fallback

    def _should_use_llm_for_general(self, session: SessionMemory, user_message: str, detected_intent: Intent) -> bool:
        lowered = user_message.lower()
        context_cues = [
            "what about",
            "and what about",
            "that one",
            "that appointment",
            "same",
            "before",
            "earlier",
            "instead",
            "remind me",
            "can we",
            "could we",
            "tell me more",
            "what did i",
            "what was it",
        ]
        has_contextual_reference = any(cue in lowered for cue in context_cues)
        has_memory_context = bool(session.history or session.conversation_summary)

        if detected_intent == Intent.CLINIC_INFO:
            if has_contextual_reference and has_memory_context:
                return True
            return len(lowered.split()) > 10

        if detected_intent == Intent.OUT_OF_SCOPE:
            return has_contextual_reference and has_memory_context

        return True

    def _fallback_general_response(self, user_message: str, detected_intent: Intent) -> str:
        lowered = user_message.lower()
        if detected_intent == Intent.CLINIC_INFO:
            if any(token in lowered for token in ["hours", "open", "close"]):
                return "SmileCare Dental Clinic is open Monday to Friday from 9:00 AM to 4:30 PM and Saturday from 9:00 AM to 12:30 PM. Would you like to book an appointment?"
            if any(token in lowered for token in ["service", "services"]):
                return "We offer routine check-ups, cleanings, fillings, teeth whitening, orthodontic consultations, root canal treatment, and emergency dental care. Would you like to book an appointment?"
            if any(token in lowered for token in ["insurance", "price", "pricing", "cost"]):
                return "For insurance and pricing details, please contact the clinic directly. Would you like to book an appointment?"
            if "emergency" in lowered:
                return "Emergency dental care and same-day appointments may be available during clinic hours. Would you like to book an appointment?"
            return "I can help with clinic hours, services, emergency dental care, and scheduling. Would you like to book an appointment?"
        return "I can only assist with dental appointment scheduling, rescheduling, cancellations, and clinic information. How can I help you with that today?"

    @staticmethod
    def _chunk_text(reply_text: str) -> List[str]:
        normalized = reply_text.strip()
        if not normalized:
            return [reply_text]
        if len(normalized) <= 80:
            return [normalized]

        sentence_chunks = [segment.strip() for segment in re.split(r"(?<=[.!?])\s+", normalized) if segment.strip()]
        if len(sentence_chunks) > 1:
            return [f"{segment} " for segment in sentence_chunks[:-1]] + [sentence_chunks[-1]]

        words = normalized.split()
        chunks = []
        current = []
        for word in words:
            current.append(word)
            if len(current) >= 10:
                chunks.append(" ".join(current) + " ")
                current = []
        if current:
            chunks.append(" ".join(current))
        return chunks


def new_session_memory(new_session_id: bool = True, profile_id: Optional[str] = None) -> SessionMemory:
    session = SessionMemory()
    if profile_id:
        session.profile_id = profile_id
    if new_session_id:
        session.session_id = str(uuid.uuid4())
    return session


async def async_process_message(session: SessionMemory, user_message: str, service: Optional[ConversationService] = None) -> str:
    response = await (service or ConversationService()).reply(session, user_message)
    return response.text


def process_message(session: SessionMemory, user_message: str) -> str:
    return asyncio.run(async_process_message(session, user_message))


if __name__ == "__main__":
    service = ConversationService()
    session = new_session_memory()
    print("Dana Chatbot (type 'quit' to exit)\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "quit":
            break
        print(f"Dana: {asyncio.run(service.reply(session, user_input)).text}\n")
