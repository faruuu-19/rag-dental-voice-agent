from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from assistant_ext.runtime import RAGToolRuntime
from assistant_ext.schemas import ToolCall
from conversation_manager import ConversationService, new_session_memory
from llm_engine import OllamaLLM


async def main() -> None:
    runtime = RAGToolRuntime(ROOT)
    await runtime.init()
    service = ConversationService(llm=OllamaLLM(), use_llm_for_general=False, runtime=runtime)
    session = new_session_memory()

    retrieval_start = perf_counter()
    await runtime.retriever.retrieve("What does the clinic say about whitening aftercare?", runtime.settings.top_k)
    retrieval_ms = (perf_counter() - retrieval_start) * 1000

    tool_start = perf_counter()
    await runtime.orchestrator.execute_many(
        [ToolCall(name="catalog_tool", arguments={"query": "root canal price", "limit": 3})]
    )
    tool_ms = (perf_counter() - tool_start) * 1000

    turn_start = perf_counter()
    reply = await service.reply(session, "What does the clinic say about whitening aftercare?")
    end_to_end_ms = (perf_counter() - turn_start) * 1000

    print(f"retrieval_ms={retrieval_ms:.2f}")
    print(f"tool_ms={tool_ms:.2f}")
    print(f"end_to_end_ms={end_to_end_ms:.2f}")
    print(f"context={reply.context}")


if __name__ == "__main__":
    asyncio.run(main())
