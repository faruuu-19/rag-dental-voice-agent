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

        final_text = ""
        if self.llm is not None:
            prompt = self._build_prompt(
                message=request.message,
                history=history,
                profile=profile,
                retrieval_hits=retrieval_hits,
                tool_results=tool_results,
            )
            try:
                async for token in self.llm.stream(prompt):
                    final_text += token
                    yield {"event": "token", "text": token}
            except Exception as exc:
                # Provider quota/outage must not kill the turn: fall back to the
                # extractive responder over the same retrieved context.
                if not final_text:
                    yield {"event": "degraded", "reason": type(exc).__name__, "detail": str(exc)[:200]}
                    final_text = ""

        if not final_text:
            final_text = self._build_fallback_answer(
                query=request.message,
                profile=profile,
                retrieval_hits=retrieval_hits,
                tool_results=tool_results,
            )
            async for token in self._stream_words(final_text):
                yield {"event": "token", "text": token}

        final_text = _normalize_citations(final_text, retrieval_hits)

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
        hits = retrieval_hits[: self.settings.top_k]
        sections: list[str] = []

        # Context first, instructions last: small instruct models weight the
        # tail of the prompt most heavily, so the format rules go next to the
        # question rather than buried above a wall of retrieved text.
        if hits:
            documents = "\n\n".join(f"[source:{hit.source}]\n{hit.text}" for hit in hits)
            sections.append(f"CONTEXT DOCUMENTS\n{documents}")

        if tool_results:
            tool_text = json.dumps(
                [result.model_dump(mode="json") for result in tool_results],
                ensure_ascii=True,
                default=str,
            )
            sections.append(f"TOOL RESULTS\n{tool_text}")

        if profile and (profile.full_name or profile.preferred_time):
            known = {k: v for k, v in profile.model_dump(mode="json").items() if v}
            sections.append(f"KNOWN CUSTOMER\n{json.dumps(known, ensure_ascii=True, default=str)}")

        prior = [turn for turn in history[-self.settings.history_turns :] if turn.content.strip()][:-1]
        if prior:
            history_text = "\n".join(f"{turn.role}: {turn.content}" for turn in prior[-4:])
            sections.append(f"EARLIER CONVERSATION (background only)\n{history_text}")

        if hits:
            tag_list = ", ".join(f"[source:{hit.source}]" for hit in hits)
            rules = (
                "RULES\n"
                "1. Answer only from CONTEXT DOCUMENTS and TOOL RESULTS above.\n"
                "2. End every sentence with the tag of the document it came from.\n"
                f"3. Copy tags exactly. The only valid tags are: {tag_list}\n"
                "4. If the answer is not in the context, say so and ask one follow-up.\n"
                "5. Answer in at most three sentences.\n\n"
                "EXAMPLE\n"
                f"Q: What are the office hours?\n"
                f"A: The clinic is open weekdays from 8am to 5pm. {tag_list.split(', ')[0]}"
            )
        else:
            rules = (
                "RULES\n"
                "1. Answer only from TOOL RESULTS above, if present.\n"
                "2. Do not invent clinic facts, prices, or policies.\n"
                "3. If you cannot answer, say what is missing and ask one follow-up.\n"
                "4. Answer in at most three sentences."
            )
        sections.append(rules)
        sections.append(f"QUESTION: {message}\n\nANSWER (remember the [source:...] tag on each sentence):")

        return [
            {"role": "system", "content": self.settings.system_prompt},
            {"role": "user", "content": "\n\n".join(sections)},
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


_CITATION_RE = re.compile(r"\[\s*source\s*:\s*([^\]]+?)\s*\]", re.IGNORECASE)


def _normalize_citations(text: str, hits: list[RetrievalHit]) -> str:
    """Canonicalise citation tags and drop ones that were not retrieved.

    Small instruct models vary the casing ("[Source:x]") and occasionally cite a
    filename that was never in the context. Normalising keeps valid attributions
    and removes fabricated ones rather than letting either reach the user.
    """
    if not text:
        return text

    allowed = {hit.source.lower(): hit.source for hit in hits}
    tool_names = {"crm_tool", "calendar_tool", "catalog_tool", "calculator_tool"}

    def replace(match: re.Match[str]) -> str:
        raw = match.group(1).strip()
        key = raw.lower()
        if key in allowed:
            return f"[source:{allowed[key]}]"
        if f"{key}.md" in allowed:
            return f"[source:{allowed[f'{key}.md']}]"
        if key in tool_names:
            return f"[source:{key}]"
        return ""

    cleaned = _CITATION_RE.sub(replace, text)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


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
