from __future__ import annotations

import json
import re

from app.schemas import ActionPlan, CRMToolArguments, CalendarToolArguments, CatalogToolArguments, CustomerProfile, ToolCall, ToolDefinition


# Only treat capitalised words as a name, and never these common false hits
# ("I'm back", "I'm anxious", "I'm late"), which used to overwrite the profile
# and — via requires_rag — silently disable retrieval for the turn.
NAME_RE = re.compile(
    r"(?i:my name is|i am|i'm)\s+((?:[A-Z][a-z'-]+)(?:\s+[A-Z][a-z'-]+){0,3})\b"
)
NAME_STOPWORDS = {
    "back", "here", "late", "early", "anxious", "nervous", "scared", "sorry",
    "new", "done", "ready", "ok", "okay", "fine", "sure", "not", "still",
    "looking", "trying", "wondering", "calling", "interested", "coming",
}
PHONE_RE = re.compile(r"(\+?\d[\d\s-]{7,}\d)")
EMAIL_RE = re.compile(r"([A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,})", re.IGNORECASE)
TIME_PREF_RE = re.compile(r"(?:prefer|preferred|best time is)\s+([a-z0-9: \-]+)", re.IGNORECASE)
DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2})?)")
CALCULATOR_RE = re.compile(r"^[\d\s\+\-\*\/\(\)\.\^%]+$")
URL_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.IGNORECASE)
CALC_KEYWORD_RE = re.compile(r"\b(calculate|sum|multiply|divide|minus|plus)\b", re.IGNORECASE)


class HeuristicPlanner:
    def plan(self, message: str, user_id: str, profile: CustomerProfile | None = None) -> ActionPlan:
        calls: list[ToolCall] = []
        lowered = message.lower()

        crm_args: dict[str, str] = {"user_id": user_id}
        should_upsert = False
        name_match = NAME_RE.search(message)
        email_match = EMAIL_RE.search(message)
        phone_match = PHONE_RE.search(message)
        time_match = TIME_PREF_RE.search(message)

        if name_match:
            candidate = " ".join(part.capitalize() for part in name_match.group(1).split())
            if candidate.split()[0].lower() not in NAME_STOPWORDS:
                crm_args["full_name"] = candidate
                should_upsert = True
        if email_match:
            crm_args["email"] = email_match.group(1)
            should_upsert = True
        if phone_match and any(keyword in lowered for keyword in {"phone", "number", "contact"}):
            crm_args["phone"] = phone_match.group(1).strip()
            should_upsert = True
        if time_match:
            crm_args["preferred_time"] = time_match.group(1).strip().rstrip(".")
            should_upsert = True

        if should_upsert:
            calls.append(ToolCall(name="crm_tool", arguments=CRMToolArguments(action="upsert", **crm_args).model_dump(exclude_none=True)))
        elif any(phrase in lowered for phrase in {"i'm back", "im back", "remember me", "my details", "my profile"}):
            calls.append(ToolCall(name="crm_tool", arguments=CRMToolArguments(action="get", user_id=user_id).model_dump()))

        if "note this" in lowered or "remember that" in lowered:
            note = message.split(":", 1)[-1].strip()
            if note:
                calls.append(
                    ToolCall(
                        name="crm_tool",
                        arguments=CRMToolArguments(action="note", user_id=user_id, notes=note).model_dump(exclude_none=True),
                    )
                )

        # Word boundaries matter here: a plain substring test fires "sum" inside
        # "summarise" and routes ordinary questions to the calculator.
        if CALCULATOR_RE.match(message.strip()) or CALC_KEYWORD_RE.search(message):
            expression = message
            if "calculate" in lowered:
                expression = message.lower().split("calculate", 1)[1].strip()
            calls.append(ToolCall(name="calculator_tool", arguments={"expression": expression}))

        if any(keyword in lowered for keyword in {"price", "cost", "fee", "treatment", "service", "cleaning", "root canal", "crown", "whitening"}):
            query = message if len(message) < 120 else lowered
            calls.append(
                ToolCall(
                    name="catalog_tool",
                    arguments=CatalogToolArguments(query=query, limit=5).model_dump(),
                )
            )

        # A pasted link is outside the document set, so hand it to the external
        # MCP fetch server rather than answering from the local corpus.
        url_match = URL_RE.search(message)
        if url_match:
            calls.append(
                ToolCall(
                    name="fetch",
                    arguments={"url": url_match.group(0).rstrip(".,;"), "max_length": 2000},
                )
            )

        if any(keyword in lowered for keyword in {"appointment", "schedule", "book", "booking"}):
            if any(keyword in lowered for keyword in {"show", "list", "upcoming", "my appointments"}):
                calls.append(
                    ToolCall(
                        name="calendar_tool",
                        arguments=CalendarToolArguments(action="list", user_id=user_id).model_dump(exclude_none=True),
                    )
                )
            else:
                date_match = DATE_RE.search(message)
                if date_match:
                    calls.append(
                        ToolCall(
                            name="calendar_tool",
                            arguments=CalendarToolArguments(
                                action="book",
                                user_id=user_id,
                                service_name=_extract_service_name(message),
                                appointment_date=date_match.group(1),
                                notes="Booked from chat request",
                            ).model_dump(exclude_none=True),
                        )
                    )

        requires_rag = not calls or any(call.name in {"catalog_tool"} for call in calls) or any(
            keyword in lowered
            for keyword in {"policy", "insurance", "aftercare", "hours", "documents", "faq", "clinic", "dentist"}
        )
        return ActionPlan(requires_rag=requires_rag, tool_calls=_deduplicate(calls))


class JsonPlanner:
    def __init__(self, llm_engine) -> None:
        self.llm_engine = llm_engine

    async def plan(
        self,
        message: str,
        user_id: str,
        profile: CustomerProfile | None,
        tool_definitions: list[ToolDefinition],
    ) -> ActionPlan:
        prompt = [
            {
                "role": "system",
                "content": (
                    "Return only valid JSON. Decide whether the assistant should use RAG and/or tools before "
                    "answering. Output shape: {\"requires_rag\": boolean, \"tool_calls\": [{\"name\": str, "
                    "\"arguments\": object}]}. Use only the listed tools."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "user_id": user_id,
                        "message": message,
                        "known_profile": profile.model_dump(mode="json") if profile else None,
                        "tools": [tool.model_dump() for tool in tool_definitions],
                    },
                    ensure_ascii=True,
                ),
            },
        ]
        raw = await self.llm_engine.complete(prompt, max_tokens=220)
        data = _parse_json_object(raw)
        return ActionPlan.model_validate(data)


class ConversationPlanner:
    def __init__(self, llm_engine=None) -> None:
        self.heuristic = HeuristicPlanner()
        self.json_planner = JsonPlanner(llm_engine) if llm_engine is not None else None

    async def plan(
        self,
        message: str,
        user_id: str,
        profile: CustomerProfile | None,
        tool_definitions: list[ToolDefinition],
    ) -> ActionPlan:
        if self.json_planner is not None:
            try:
                return await self.json_planner.plan(message, user_id, profile, tool_definitions)
            except Exception:
                pass
        return self.heuristic.plan(message=message, user_id=user_id, profile=profile)


def _extract_service_name(message: str) -> str:
    lowered = message.lower()
    for service in [
        "Routine cleaning",
        "Deep cleaning",
        "Root canal",
        "Dental crown",
        "Teeth whitening",
        "Composite filling",
        "Dental consultation",
    ]:
        if service.lower().split()[0] in lowered or service.lower() in lowered:
            return service
    return "Dental consultation"


def _deduplicate(calls: list[ToolCall]) -> list[ToolCall]:
    seen: set[tuple[str, str]] = set()
    unique: list[ToolCall] = []
    for call in calls:
        key = (call.name, json.dumps(call.arguments, sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        unique.append(call)
    return unique


def _parse_json_object(raw: str) -> dict:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            return json.loads(raw[start : end + 1])
        raise
