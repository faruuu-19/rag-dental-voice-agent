from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from time import perf_counter

from app.config import Settings
from app.schemas import ChatRequest, ChatTurn, CustomerProfile, RetrievalHit, ToolExecution


class ConversationManager:
    def __init__(
        self,
        settings: Settings,
        session_store,
        retriever,
        crm_service,
        tool_orchestrator,
        planner,
        llm_engine=None,
    ) -> None:
        self.settings = settings
        self.sessions = session_store
        self.retriever = retriever
        self.crm = crm_service
        self.tools = tool_orchestrator
        self.planner = planner
        self.llm = llm_engine

    async def stream(self, request: ChatRequest) -> AsyncIterator[dict]:
        await self.sessions.append(request.session_id, ChatTurn(role="user", content=request.message))
        await self.crm.log_interaction(request.user_id, "user", request.message)

        history = await self.sessions.recent(request.session_id, self.settings.history_turns)
        profile = await self.crm.get_customer(request.user_id)
        tool_definitions = self.tools.definitions()

        planning_started = perf_counter()
        action_plan = await self.planner.plan(
            message=request.message,
            user_id=request.user_id,
            profile=profile,
            tool_definitions=tool_definitions,
        )
        planning_ms = int((perf_counter() - planning_started) * 1000)

        retrieval_hits: list[RetrievalHit] = []
        retrieval_ms = 0
        if action_plan.requires_rag:
            retrieval_started = perf_counter()
            retrieval_hits = await self.retriever.retrieve(request.message, self.settings.top_k)
            retrieval_ms = int((perf_counter() - retrieval_started) * 1000)

        tool_started = perf_counter()
        tool_results = await self.tools.execute_many(action_plan.tool_calls)
        tool_ms = int((perf_counter() - tool_started) * 1000)

        yield {
            "event": "context",
            "planning_ms": planning_ms,
            "retrieval_ms": retrieval_ms,
            "tool_ms": tool_ms,
            "retrieval_hits": [hit.model_dump() for hit in retrieval_hits],
            "tool_calls": [call.model_dump() for call in action_plan.tool_calls],
            "tool_results": [result.model_dump(mode="json") for result in tool_results],
        }

        if self.llm is not None:
            prompt = self._build_prompt(
                message=request.message,
                history=history,
                profile=profile,
                retrieval_hits=retrieval_hits,
                tool_results=tool_results,
            )
            final_text = ""
            async for token in self.llm.stream(prompt):
                final_text += token
                yield {"event": "token", "text": token}
        else:
            final_text = self._build_fallback_answer(
                query=request.message,
                profile=profile,
                retrieval_hits=retrieval_hits,
                tool_results=tool_results,
            )
            async for token in self._stream_words(final_text):
                yield {"event": "token", "text": token}

        await self.sessions.append(request.session_id, ChatTurn(role="assistant", content=final_text))
        await self.crm.log_interaction(request.user_id, "assistant", final_text)
        yield {"event": "done", "text": final_text}

    def _build_prompt(
        self,
        message: str,
        history: list[ChatTurn],
        profile: CustomerProfile | None,
        retrieval_hits: list[RetrievalHit],
        tool_results: list[ToolExecution],
    ) -> list[dict[str, str]]:
        profile_text = json.dumps(profile.model_dump(mode="json"), ensure_ascii=True) if profile else "null"
        history_text = "\n".join(f"{turn.role}: {turn.content}" for turn in history[-self.settings.history_turns :])
        retrieval_text = "\n\n".join(
            f"[source:{hit.source}] {hit.title}\n{hit.text}" for hit in retrieval_hits[: self.settings.top_k]
        )
        tool_text = json.dumps([result.model_dump(mode="json") for result in tool_results], ensure_ascii=True, default=str)
        return [
            {"role": "system", "content": self.settings.system_prompt},
            {
                "role": "user",
                "content": (
                    f"Known customer profile: {profile_text}\n\n"
                    f"Recent conversation:\n{history_text}\n\n"
                    f"Retrieved context:\n{retrieval_text or 'No retrieved context.'}\n\n"
                    f"Tool results:\n{tool_text}\n\n"
                    f"Current user message: {message}"
                ),
            },
        ]

    def _build_fallback_answer(
        self,
        query: str,
        profile: CustomerProfile | None,
        retrieval_hits: list[RetrievalHit],
        tool_results: list[ToolExecution],
    ) -> str:
        parts: list[str] = []

        if profile and profile.full_name:
            parts.append(f"{profile.full_name},")

        for result in tool_results:
            if not result.ok:
                parts.append(f"The {result.name} request failed: {result.error}.")
                continue
            if result.name == "calculator_tool" and isinstance(result.result, dict):
                parts.append(f"The calculation result is {result.result['result']}.")
            elif result.name == "calendar_tool":
                if isinstance(result.result, list):
                    if result.result:
                        items = ", ".join(f"{item.service_name} on {item.appointment_date}" for item in result.result[:3])
                        parts.append(f"Your upcoming appointments are {items}.")
                    else:
                        parts.append("You do not have any upcoming appointments saved yet.")
                else:
                    event = result.result
                    parts.append(f"I booked {event.service_name} for {event.appointment_date}.")
            elif result.name == "catalog_tool":
                services = result.result or []
                if services:
                    top = services[0]
                    parts.append(
                        f"The closest matching service is {top['name']} at about ${top['price_usd']:.0f} and "
                        f"takes around {top['duration_minutes']} minutes."
                    )
                else:
                    parts.append("I could not find a matching service in the local catalog.")
            elif result.name == "crm_tool":
                profile_result = result.result
                if hasattr(profile_result, "full_name") and profile_result.full_name:
                    parts.append(f"I updated your saved profile, {profile_result.full_name}.")
                elif isinstance(profile_result, dict) and profile_result.get("status") == "missing":
                    parts.append("I do not have a saved profile for you yet.")

        evidence = _extractive_answer(query, retrieval_hits)
        if evidence:
            citation_text = " ".join(f"[source:{hit.source}]" for hit in retrieval_hits[:2])
            parts.append(f"{evidence} {citation_text}".strip())
        elif not tool_results:
            if _needs_date_followup(query):
                parts.append("I can help book that, but I need an appointment date in YYYY-MM-DD HH:MM format.")
            else:
                parts.append("I could not find a grounded answer in the document set yet.")

        return " ".join(part.strip() for part in parts if part.strip())

    async def _stream_words(self, text: str) -> AsyncIterator[str]:
        for word in text.split():
            await asyncio.sleep(0)
            yield f"{word} "


def _extractive_answer(query: str, hits: list[RetrievalHit]) -> str:
    if not hits:
        return ""
    query_terms = {term for term in re.findall(r"[a-z0-9]+", query.lower()) if len(term) > 2}
    scored_sentences: list[tuple[int, str]] = []
    for hit in hits:
        for sentence in re.split(r"(?<=[.!?])\s+", hit.text):
            lowered = sentence.lower()
            score = sum(1 for term in query_terms if term in lowered)
            if score:
                scored_sentences.append((score, sentence.strip()))
    top_sentences = [sentence for _, sentence in sorted(scored_sentences, reverse=True)[:3]]
    return " ".join(top_sentences)


def _needs_date_followup(query: str) -> bool:
    lowered = query.lower()
    return any(keyword in lowered for keyword in {"appointment", "book", "schedule"}) and not re.search(
        r"\d{4}-\d{2}-\d{2}",
        query,
    )
