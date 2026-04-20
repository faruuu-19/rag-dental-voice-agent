from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.schemas import ChatRequest, ToolCall
from app.services.calendar import CalendarService
from app.services.calculator import CalculatorService
from app.services.catalog import CatalogService
from app.services.conversation import ConversationManager
from app.services.crm import CRMService
from app.services.planner import ConversationPlanner
from app.services.rag import Retriever
from app.services.session_store import SessionStore
from app.services.tooling import build_tool_orchestrator


async def main() -> None:
    settings = get_settings()
    retriever = Retriever(settings)
    crm = CRMService(str(settings.crm_db_path))
    calendar = CalendarService(str(settings.tools_db_path))
    catalog = CatalogService(str(settings.tools_db_path))
    calculator = CalculatorService()
    sessions = SessionStore()

    await crm.init()
    await calendar.init()
    await catalog.init()
    await retriever.ensure_index()

    orchestrator = build_tool_orchestrator(settings, crm, calendar, catalog, calculator)
    manager = ConversationManager(
        settings=settings,
        session_store=sessions,
        retriever=retriever,
        crm_service=crm,
        tool_orchestrator=orchestrator,
        planner=ConversationPlanner(),
        llm_engine=None,
    )

    retrieval_start = perf_counter()
    await retriever.retrieve("What does the clinic say about whitening aftercare?")
    retrieval_ms = (perf_counter() - retrieval_start) * 1000

    tool_start = perf_counter()
    await orchestrator.execute_many(
        [
            ToolCall(name="catalog_tool", arguments={"query": "root canal price", "limit": 3}),
        ]
    )
    tool_ms = (perf_counter() - tool_start) * 1000

    end_to_end_start = perf_counter()
    response = []
    async for event in manager.stream(
        ChatRequest(session_id="bench-session", user_id="bench-user", message="What is your cancellation policy?")
    ):
        response.append(event)
    e2e_ms = (perf_counter() - end_to_end_start) * 1000

    print(f"retrieval_ms={retrieval_ms:.2f}")
    print(f"tool_ms={tool_ms:.2f}")
    print(f"end_to_end_ms={e2e_ms:.2f}")
    print(f"events={len(response)}")


if __name__ == "__main__":
    asyncio.run(main())
