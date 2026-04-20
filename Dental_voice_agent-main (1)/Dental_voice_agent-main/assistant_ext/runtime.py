from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from time import perf_counter
from typing import Any

from assistant_ext.calendar import CalendarService
from assistant_ext.calculator import CalculatorService
from assistant_ext.catalog import CatalogService
from assistant_ext.config import ExtensionSettings
from assistant_ext.crm import CRMService
from assistant_ext.planner import HeuristicPlanner
from assistant_ext.rag import Retriever
from assistant_ext.schemas import ActionPlan, RetrievalHit, ToolExecution
from assistant_ext.tooling import build_tool_orchestrator


class RAGToolRuntime:
    def __init__(self, base_dir: Path) -> None:
        self.settings = ExtensionSettings.from_base_dir(base_dir)
        self.crm = CRMService(str(self.settings.crm_db_path))
        self.calendar = CalendarService(str(self.settings.tools_db_path))
        self.catalog = CatalogService(str(self.settings.tools_db_path))
        self.calculator = CalculatorService()
        self.retriever = Retriever(self.settings)
        self.planner = HeuristicPlanner()
        self.orchestrator = build_tool_orchestrator(
            settings=self.settings,
            crm_service=self.crm,
            calendar_service=self.calendar,
            catalog_service=self.catalog,
            calculator_service=self.calculator,
        )

    async def init(self) -> None:
        self.settings.ensure_dirs()
        await self.crm.init()
        await self.calendar.init()
        await self.catalog.init()
        await self.retriever.ensure_index()

    async def reindex(self) -> int:
        return await self.retriever.rebuild()

    async def get_profile(self, profile_id: str):
        return await self.crm.get_customer(profile_id)

    def tool_definitions(self) -> list[dict[str, Any]]:
        return [definition.model_dump() for definition in self.orchestrator.definitions()]

    def health(self) -> dict[str, Any]:
        return {
            "documents_dir": str(self.settings.documents_dir),
            "index_dir": str(self.settings.index_dir),
            "top_k": self.settings.top_k,
            "embedding_model": self.settings.embedding_model_name,
            "tools": [definition["name"] for definition in self.tool_definitions()],
            "mcp_enabled": True,
        }

    async def answer_general(
        self,
        session,
        user_message: str,
        fallback_text: str,
        llm=None,
        llm_history_turns: int = 3,
    ) -> tuple[str, dict[str, Any]]:
        planning_started = perf_counter()
        profile = await self.crm.get_customer(session.profile_id)
        plan = await self._plan(user_message, session.profile_id, profile, llm)
        planning_ms = int((perf_counter() - planning_started) * 1000)

        retrieval_started = perf_counter()
        retrieval_hits = await self.retriever.retrieve(user_message, self.settings.top_k) if plan.requires_rag else []
        retrieval_ms = int((perf_counter() - retrieval_started) * 1000)

        tool_started = perf_counter()
        tool_results = await self.orchestrator.execute_many(plan.tool_calls)
        tool_ms = int((perf_counter() - tool_started) * 1000)

        context = {
            "planning_ms": planning_ms,
            "retrieval_ms": retrieval_ms,
            "tool_ms": tool_ms,
            "retrieval_hits": [hit.model_dump() for hit in retrieval_hits],
            "tool_calls": [call.model_dump() for call in plan.tool_calls],
            "tool_results": [_jsonable(result) for result in tool_results],
            "profile": _jsonable(profile),
        }

        if llm is not None:
            try:
                response = await asyncio.wait_for(
                    llm.chat(
                        self._system_prompt(),
                        session.llm_history(llm_history_turns),
                        self._llm_user_prompt(session.snapshot(), user_message, profile, retrieval_hits, tool_results),
                    ),
                    timeout=6.0,
                )
                if response and response.strip():
                    return response.strip(), context
            except Exception:
                pass

        return self._fallback_answer(user_message, fallback_text, profile, retrieval_hits, tool_results), context

    async def record_turn(self, session, user_message: str, reply_text: str) -> None:
        await self.crm.log_interaction(session.profile_id, "user", user_message)
        await self.crm.log_interaction(session.profile_id, "assistant", reply_text)
        await self._sync_profile(session)
        await self._sync_appointments(session)

    async def _sync_profile(self, session) -> None:
        name = str(session.entities.get("name") or "").strip() or None
        contact = str(session.entities.get("contact") or "").strip() or None
        if not name and not contact:
            return
        payload: dict[str, str] = {"user_id": session.profile_id}
        if name:
            payload["full_name"] = name
        if contact:
            if "@" in contact:
                payload["email"] = contact
            else:
                payload["phone"] = contact
        await self.crm.upsert_customer(**payload)

    async def _sync_appointments(self, session) -> None:
        appointments = session.entities.get("appointments", [])
        if not isinstance(appointments, list):
            return
        for appointment in appointments:
            appointment_id = str(appointment.get("id") or "")
            appointment_type = str(appointment.get("appointment_type") or "appointment")
            appointment_datetime = str(appointment.get("appointment_datetime") or "")
            if not appointment_id or not appointment_datetime:
                continue
            notes = self._appointment_note(appointment)
            await self.calendar.sync_appointment(
                external_id=appointment_id,
                user_id=session.profile_id,
                service_name=appointment_type,
                appointment_date=appointment_datetime,
                notes=notes,
                status=_calendar_status(str(appointment.get("status") or "booked")),
            )

    def _system_prompt(self) -> str:
        return (
            "You are Dana, the SmileCare Dental assistant. Use the retrieved knowledge base and tool outputs "
            "when available. Do not invent clinic facts. If you rely on retrieved information, cite it as "
            "[source:filename]. Keep answers concise, warm, and operationally useful."
        )

    def _llm_user_prompt(
        self,
        session_snapshot: str,
        user_message: str,
        profile,
        retrieval_hits: list[RetrievalHit],
        tool_results: list[ToolExecution],
    ) -> str:
        profile_block = json.dumps(_jsonable(profile), ensure_ascii=True)
        retrieval_block = "\n\n".join(
            f"[source:{hit.source}] {hit.title}\n{hit.text}" for hit in retrieval_hits[: self.settings.top_k]
        ) or "No retrieved context."
        tool_block = json.dumps([_jsonable(result) for result in tool_results], ensure_ascii=True)
        return (
            f"Current session snapshot:\n{session_snapshot}\n\n"
            f"Known CRM profile:\n{profile_block}\n\n"
            f"Retrieved clinic context:\n{retrieval_block}\n\n"
            f"Tool results:\n{tool_block}\n\n"
            f"User question:\n{user_message}"
        )

    def _fallback_answer(
        self,
        user_message: str,
        fallback_text: str,
        profile,
        retrieval_hits: list[RetrievalHit],
        tool_results: list[ToolExecution],
    ) -> str:
        parts: list[str] = []
        if getattr(profile, "full_name", None):
            parts.append(f"{profile.full_name},")

        for result in tool_results:
            if not result.ok:
                parts.append(f"The {result.name} request failed: {result.error}.")
                continue
            if result.name == "crm_tool":
                profile_result = result.result
                if hasattr(profile_result, "full_name") and profile_result.full_name:
                    parts.append(f"I found your saved profile, {profile_result.full_name}.")
                elif isinstance(profile_result, dict) and profile_result.get("status") == "missing":
                    parts.append("I do not have a saved profile for you yet.")
            elif result.name == "calendar_tool":
                if isinstance(result.result, list):
                    if result.result:
                        items = ", ".join(
                            f"{item.service_name} on {item.appointment_date}" for item in result.result[:3]
                        )
                        parts.append(f"Your saved appointments are {items}.")
                    else:
                        parts.append("You do not have any appointments saved yet.")
                else:
                    event = result.result
                    parts.append(f"I booked {event.service_name} for {event.appointment_date}.")
            elif result.name == "catalog_tool":
                matches = result.result or []
                if matches:
                    top = matches[0]
                    parts.append(
                        f"The closest match is {top['name']} at about ${top['price_usd']:.0f} and it takes around "
                        f"{top['duration_minutes']} minutes."
                    )
            elif result.name == "calculator_tool" and isinstance(result.result, dict):
                parts.append(f"The calculation result is {result.result['result']}.")

        evidence = _extractive_answer(user_message, retrieval_hits)
        if evidence:
            citations = " ".join(f"[source:{hit.source}]" for hit in retrieval_hits[:2])
            parts.append(f"{evidence} {citations}".strip())

        if not parts:
            return fallback_text

        reply = " ".join(part.strip() for part in parts if part.strip())
        return reply if evidence or tool_results else f"{reply} {fallback_text}".strip()

    def _appointment_note(self, appointment: dict[str, Any]) -> str | None:
        name = str(appointment.get("name") or "").strip()
        contact = str(appointment.get("contact") or "").strip()
        bits = []
        if name:
            bits.append(f"name={name}")
        if contact:
            bits.append(f"contact={contact}")
        return "; ".join(bits) or None

    async def _plan(self, user_message: str, profile_id: str, profile, llm) -> ActionPlan:
        if llm is not None:
            llm_plan = await self._plan_with_llm(user_message, profile_id, profile, llm)
            if llm_plan is not None:
                return llm_plan
        return self.planner.plan(user_message, profile_id, profile)

    async def _plan_with_llm(self, user_message: str, profile_id: str, profile, llm) -> ActionPlan | None:
        planner_prompt = (
            "Return only valid JSON with this shape: "
            "{\"requires_rag\": boolean, \"tool_calls\": [{\"name\": string, \"arguments\": object}]}. "
            "Use only these tool names: crm_tool, calendar_tool, catalog_tool, calculator_tool. "
            "If no tool is needed, return an empty tool_calls array."
        )
        planner_payload = json.dumps(
            {
                "profile_id": profile_id,
                "message": user_message,
                "known_profile": _jsonable(profile),
                "available_tools": self.tool_definitions(),
            },
            ensure_ascii=True,
        )
        try:
            raw = await asyncio.wait_for(llm.chat(planner_prompt, [], planner_payload), timeout=1.25)
            return ActionPlan.model_validate(_parse_json_object(raw))
        except Exception:
            return None


def _extractive_answer(query: str, hits: list[RetrievalHit]) -> str:
    stopwords = {
        "about",
        "clinic",
        "does",
        "say",
        "tell",
        "what",
        "when",
        "where",
        "which",
        "would",
        "your",
    }
    query_terms = {
        term for term in re.findall(r"[a-z0-9]+", query.lower()) if len(term) > 2 and term not in stopwords
    }
    sentences: list[tuple[int, str]] = []
    for rank, hit in enumerate(hits):
        for sentence in re.split(r"(?<=[.!?])\s+", hit.text):
            lowered = sentence.lower()
            score = sum(1 for term in query_terms if term in lowered) * 10
            score += max(0, 4 - rank)
            if score:
                sentences.append((score, sentence.strip()))
    best = [sentence for _, sentence in sorted(sentences, reverse=True)[:3]]
    return " ".join(best)


def _calendar_status(status: str) -> str:
    if status == "booked":
        return "scheduled"
    return status


def _parse_json_object(raw: str) -> dict[str, Any]:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            return json.loads(raw[start : end + 1])
        raise


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value
