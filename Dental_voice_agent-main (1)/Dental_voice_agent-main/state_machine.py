from __future__ import annotations

from difflib import SequenceMatcher
import re
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional


class Intent(Enum):
    BOOK_APPOINTMENT = "BOOK_APPOINTMENT"
    CANCEL_APPOINTMENT = "CANCEL_APPOINTMENT"
    RESCHEDULE_APPOINTMENT = "RESCHEDULE_APPOINTMENT"
    MODIFY_APPOINTMENT = "MODIFY_APPOINTMENT"
    CLINIC_INFO = "CLINIC_INFO"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


class BookingState(Enum):
    COLLECT_NAME = "COLLECT_NAME"
    COLLECT_TYPE = "COLLECT_TYPE"
    COLLECT_DATETIME = "COLLECT_DATETIME"
    COLLECT_CONTACT = "COLLECT_CONTACT"
    CONFIRM = "CONFIRM"
    COMPLETE = "COMPLETE"


class CancelState(Enum):
    COLLECT_NAME = "COLLECT_NAME"
    CONFIRM_APPOINTMENT = "CONFIRM_APPOINTMENT"
    APPLY_POLICY = "APPLY_POLICY"
    CONFIRM_CANCEL = "CONFIRM_CANCEL"
    COMPLETE = "COMPLETE"


class RescheduleState(Enum):
    COLLECT_NAME = "COLLECT_NAME"
    CONFIRM_APPOINTMENT = "CONFIRM_APPOINTMENT"
    COLLECT_NEW_DATETIME = "COLLECT_NEW_DATETIME"
    CONFIRM = "CONFIRM"
    COMPLETE = "COMPLETE"


class ModifyState(Enum):
    COLLECT_APPOINTMENT = "COLLECT_APPOINTMENT"
    CONFIRM_APPOINTMENT = "CONFIRM_APPOINTMENT"
    COLLECT_CONTACT = "COLLECT_CONTACT"
    CONFIRM = "CONFIRM"
    COMPLETE = "COMPLETE"


TASK_INTENTS = {
    Intent.BOOK_APPOINTMENT,
    Intent.CANCEL_APPOINTMENT,
    Intent.RESCHEDULE_APPOINTMENT,
    Intent.MODIFY_APPOINTMENT,
}

INTENT_KEYWORDS = [
    (Intent.RESCHEDULE_APPOINTMENT, ["reschedule", "change my appointment", "move my appointment"]),
    (Intent.CANCEL_APPOINTMENT, ["cancel", "cancellation", "cancel my appointment"]),
    (
        Intent.MODIFY_APPOINTMENT,
        [
            "change my email",
            "update my email",
            "change the email",
            "update the email",
            "change email",
            "update email",
            "change my phone",
            "update my phone",
            "change the phone",
            "update the phone",
            "change my contact",
            "update my contact",
            "contact details",
            "contact information",
        ],
    ),
    (Intent.BOOK_APPOINTMENT, ["book", "schedule", "make an appointment", "new appointment"]),
    (
        Intent.CLINIC_INFO,
        [
            "hours",
            "open",
            "close",
            "services",
            "service",
            "insurance",
            "pricing",
            "price",
            "cost",
            "emergency",
            "where",
            "location",
        ],
    ),
]

VALID_APPOINTMENT_TYPES = [
    "routine check-up",
    "cleaning",
    "filling",
    "teeth whitening",
    "orthodontic consultation",
    "root canal",
    "emergency care",
]

APPOINTMENT_TYPE_ALIASES = {
    "checkup": "routine check-up",
    "check-up": "routine check-up",
    "cleaning": "cleaning",
    "fillings": "filling",
    "whitening": "teeth whitening",
    "deep whitening": "teeth whitening",
    "teeth whiting": "teeth whitening",
    "teeth whitening treatment": "teeth whitening",
    "braces": "orthodontic consultation",
    "orthodontic": "orthodontic consultation",
    "root canal treatment": "root canal",
    "root canal": "root canal",
    "emergency": "emergency care",
}

CLINIC_HOURS = {
    0: (9, 0, 16, 30),
    1: (9, 0, 16, 30),
    2: (9, 0, 16, 30),
    3: (9, 0, 16, 30),
    4: (9, 0, 16, 30),
    5: (9, 0, 12, 30),
    6: None,
}

WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

POSITIVE_CONFIRMATIONS = {"yes", "yeah", "yep", "sure", "confirm", "correct", "go ahead", "please do"}
NEGATIVE_CONFIRMATIONS = {"no", "nope", "nah", "not now", "do not", "don't"}

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PHONE_RE = re.compile(r"^[+\d][\d\s().-]{6,}$")
TIME_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*((?:a|p)\.?\s*m\.?)?\b", re.IGNORECASE)
NAME_PREFIX_RE = re.compile(r"^(my name is|this is|i am|it's|it is)\s+", re.IGNORECASE)
NAME_SPLIT_RE = re.compile(
    r"\b(?:and|for|at|on|with|because|the time|time is|appointment|email|phone|contact|i want|i need|i would like|i'd like|i am|i'm|im|wanted|want to|need to|book|schedule|change|update)\b",
    re.IGNORECASE,
)
NAME_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")
TRAILING_NAME_NOISE = {
    "about",
    "account",
    "appointment",
    "book",
    "booking",
    "change",
    "contact",
    "email",
    "her",
    "it",
    "need",
    "phone",
    "schedule",
    "telling",
    "that",
    "the",
    "time",
    "to",
    "update",
    "want",
    "wanted",
}
BOOKING_INTENT_HINTS = {
    "need",
    "want",
    "appointment",
    "book",
    "schedule",
    "start",
    "see",
}

NUMBER_WORDS = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}


def detect_intent(user_message: str) -> Intent:
    message_lower = user_message.lower()
    for intent, keywords in INTENT_KEYWORDS:
        if any(keyword in message_lower for keyword in keywords):
            return intent
    appointment_type = normalize_appointment_type(user_message)
    if appointment_type and any(token in message_lower for token in BOOKING_INTENT_HINTS):
        return Intent.BOOK_APPOINTMENT
    return Intent.OUT_OF_SCOPE


def get_initial_state(intent: Intent):
    if intent == Intent.BOOK_APPOINTMENT:
        return BookingState.COLLECT_NAME
    if intent == Intent.CANCEL_APPOINTMENT:
        return CancelState.COLLECT_NAME
    if intent == Intent.RESCHEDULE_APPOINTMENT:
        return RescheduleState.COLLECT_NAME
    if intent == Intent.MODIFY_APPOINTMENT:
        return ModifyState.COLLECT_APPOINTMENT
    return None


def normalize_name(raw_name: str) -> str:
    cleaned = NAME_PREFIX_RE.sub("", raw_name.strip())
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.title()


def extract_patient_name(raw_name: str) -> str:
    cleaned = NAME_PREFIX_RE.sub("", raw_name.strip())
    cleaned = re.split(r"[,.!?]", cleaned, maxsplit=1)[0]
    cleaned = NAME_SPLIT_RE.split(cleaned, maxsplit=1)[0]
    words = NAME_WORD_RE.findall(cleaned)
    if not words:
        return normalize_name(raw_name)
    while words and words[-1].lower() in TRAILING_NAME_NOISE:
        words.pop()
    if not words:
        return normalize_name(raw_name)
    return " ".join(word.capitalize() for word in words[:4])


def references_existing_name(user_message: str) -> bool:
    lowered = user_message.lower()
    return any(
        phrase in lowered
        for phrase in [
            "same name",
            "same person",
            "same one",
            "same patient",
            "under the same name",
        ]
    )


def references_existing_appointment(user_message: str) -> bool:
    lowered = user_message.lower()
    return any(
        phrase in lowered
        for phrase in [
            "same appointment",
            "same booking",
            "same details",
            "everything is the same",
            "everything else is the same",
            "just change",
            "just update",
            "only change",
            "only update",
            "the one i just booked",
            "the appointment i just booked",
            "same one",
            "that appointment",
            "that booking",
        ]
    )


def references_existing_contact(user_message: str) -> bool:
    lowered = user_message.lower()
    return any(
        phrase in lowered
        for phrase in [
            "same email",
            "same phone",
            "same contact",
            "same number",
            "same one as before",
            "use the one from before",
            "use the same one",
            "same contact as before",
        ]
    )


def names_match(left: str, right: str) -> bool:
    left_tokens = _normalized_name_tokens(left)
    right_tokens = _normalized_name_tokens(right)
    if not left_tokens or not right_tokens:
        return False
    if left_tokens == right_tokens:
        return True

    overlap = left_tokens & right_tokens
    if len(overlap) >= 2 and (overlap == left_tokens or overlap == right_tokens):
        return True

    similarity = SequenceMatcher(None, " ".join(sorted(left_tokens)), " ".join(sorted(right_tokens))).ratio()
    return similarity >= 0.84 and len(overlap) >= 1


def _normalized_name_tokens(value: str) -> set[str]:
    base = normalize_name(value).lower()
    return {token for token in NAME_WORD_RE.findall(base) if len(token) > 1}


def normalize_appointment_type(user_input: str) -> Optional[str]:
    value = user_input.lower().strip()
    for appointment_type in VALID_APPOINTMENT_TYPES:
        if appointment_type in value:
            return appointment_type
    for alias, appointment_type in APPOINTMENT_TYPE_ALIASES.items():
        if alias in value:
            return appointment_type
    return None


def is_valid_contact_info(user_input: str) -> bool:
    value = extract_contact_info(user_input)
    if value is None:
        return False
    value = value.strip()
    return bool(EMAIL_RE.match(value) or PHONE_RE.match(value))


def extract_contact_info(user_input: str) -> Optional[str]:
    value = user_input.strip()
    email_match = re.search(r"[^@\s]+@[^@\s]+\.[^@\s]+", value)
    if email_match:
        return email_match.group(0)

    phone_match = re.search(r"[+\d][\d\s().-]{6,}", value)
    if phone_match:
        return phone_match.group(0).strip()
    return None


def interpret_confirmation(user_input: str) -> Optional[bool]:
    lowered = user_input.lower().strip()
    if any(token in lowered for token in POSITIVE_CONFIRMATIONS):
        return True
    if any(token in lowered for token in NEGATIVE_CONFIRMATIONS):
        return False
    return None


def _parse_time_component(user_input: str) -> Optional[tuple[int, int, bool]]:
    match = TIME_RE.search(user_input)
    if not match:
        return None

    hour = int(match.group(1))
    minute = int(match.group(2) or 0)
    has_explicit_meridiem = bool(match.group(3))
    meridiem = re.sub(r"[^apm]", "", (match.group(3) or "").lower())

    if meridiem == "pm" and hour != 12:
        hour += 12
    elif meridiem == "am" and hour == 12:
        hour = 0

    if hour > 23 or minute > 59:
        return None
    return hour, minute, has_explicit_meridiem


def _normalize_spoken_datetime_text(user_input: str) -> str:
    lowered = user_input.lower()
    lowered = lowered.replace("a.m.", "am").replace("p.m.", "pm")
    lowered = lowered.replace("a.m", "am").replace("p.m", "pm")
    lowered = lowered.replace("a m", "am").replace("p m", "pm")
    for word, digit in NUMBER_WORDS.items():
        lowered = re.sub(rf"\b{word}\b", digit, lowered)
    lowered = re.sub(r"\b(\d{1,2})(st|nd|rd|th)\b", r"\1", lowered)
    lowered = re.sub(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\s+(\d{1,2})\s*,?\s*(am|pm)\b", r"\1 at \2 \3", lowered)
    lowered = re.sub(r"\b(today|tomorrow)\s+(\d{1,2})\s*,?\s*(am|pm)\b", r"\1 at \2 \3", lowered)
    lowered = re.sub(r"\s+", " ", lowered)
    return lowered.strip()


def parse_preferred_datetime(user_input: str, now: Optional[datetime] = None) -> Optional[datetime]:
    now = now or datetime.now()
    lowered = _normalize_spoken_datetime_text(user_input)
    parsed_time = _parse_time_component(lowered)
    if parsed_time is None:
        return None

    hour, minute, has_explicit_meridiem = parsed_time
    if not has_explicit_meridiem and 1 <= hour <= 7:
        hour += 12

    if "today" in lowered:
        target_date = now.date()
    elif "tomorrow" in lowered:
        target_date = (now + timedelta(days=1)).date()
    else:
        target_weekday = None
        for day_name, weekday in WEEKDAYS.items():
            if day_name in lowered:
                target_weekday = weekday
                break
        if target_weekday is None:
            return None

        days_ahead = (target_weekday - now.weekday()) % 7
        if days_ahead == 0:
            days_ahead = 7
        target_date = (now + timedelta(days=days_ahead)).date()

    return datetime.combine(target_date, datetime.min.time()).replace(hour=hour, minute=minute)


def format_datetime_label(value: datetime) -> str:
    label = value.strftime("%A at %I:%M %p")
    return label.replace(" 0", " ")


def validate_booking_datetime(appointment_datetime: datetime, is_emergency: bool = False, now: Optional[datetime] = None) -> tuple[bool, str]:
    now = now or datetime.now()

    if appointment_datetime <= now:
        return False, "You cannot book an appointment in the past. Please choose a future date and time."

    if appointment_datetime > now + timedelta(days=60):
        return False, "Appointments can only be booked up to 60 days in advance. Please choose an earlier date."

    if appointment_datetime < now + timedelta(hours=2) and not is_emergency:
        return False, "Appointments must be booked at least 2 hours in advance unless it is emergency care."

    hours = CLINIC_HOURS[appointment_datetime.weekday()]
    if hours is None:
        return False, "The clinic is closed on Sundays. Please choose another day."

    open_h, open_m, close_h, close_m = hours
    opening_minutes = open_h * 60 + open_m
    closing_minutes = close_h * 60 + close_m
    requested_minutes = appointment_datetime.hour * 60 + appointment_datetime.minute

    if requested_minutes < opening_minutes or requested_minutes > closing_minutes:
        if appointment_datetime.weekday() == 5:
            return False, "On Saturdays we are open from 9:00 AM to 12:30 PM. Please choose a time within those hours."
        return False, "We are open Monday to Friday from 9:00 AM to 4:30 PM. Please choose a time within those hours."

    return True, ""


def is_within_cancellation_window(appointment_datetime: datetime, now: Optional[datetime] = None) -> bool:
    now = now or datetime.now()
    return appointment_datetime - now < timedelta(hours=24)
