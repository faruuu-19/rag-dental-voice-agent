"""Measure citation rate + groundedness through the real ConversationManager."""
from __future__ import annotations
import asyncio, os, re, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from app.config import Settings
from app.schemas import ChatRequest
from app.services.calendar import CalendarService
from app.services.calculator import CalculatorService
from app.services.catalog import CatalogService
from app.services.conversation import ConversationManager
from app.services.crm import CRMService
from app.services.llm import create_llm_engine
from app.services.planner import ConversationPlanner
from app.services.rag import Retriever
from app.services.session_store import SessionStore
from app.services.tooling import build_tool_orchestrator

# (question, gold source, keyword that must appear if the answer is grounded)
CASES = [
    ("What is your cancellation policy?", "policy_cancellation_policy.md", "twenty-four|24"),
    ("What should I avoid after teeth whitening?", "aftercare_whitening.md", "coffee"),
    ("Does my plan have a yearly cap?", "insurance_annual_maximums.md", "annual maximum|cap"),
    ("What happens if I arrive late?", "policy_late_policy.md", "late|reschedul|shorten"),
    ("Where can I park?", "office_parking.md", "park"),
    ("Can I be sedated if I'm anxious?", "office_sedation.md", "sedat"),
]


async def main() -> None:
    s = Settings.from_env()
    crm = CRMService(str(s.crm_db_path)); cal = CalendarService(str(s.tools_db_path))
    cat = CatalogService(str(s.tools_db_path)); calc = CalculatorService()
    for x in (crm, cal, cat): await x.init()
    r = Retriever(s); await r.ensure_index()
    llm = create_llm_engine(s)
    mgr = ConversationManager(
        settings=s, session_store=SessionStore(), retriever=r, crm_service=crm,
        tool_orchestrator=build_tool_orchestrator(s, crm, cal, cat, calc),
        planner=ConversationPlanner(llm_engine=llm if s.use_llm_planner else None),
        llm_engine=llm,
    )
    print(f"engine={type(llm).__name__} model={getattr(llm,'model_name','-')}")

    cited = exact_cited = grounded = 0
    lats = []
    for i, (q, gold, kw) in enumerate(CASES):
        t = time.perf_counter()
        text = ""; hits = []
        async for ev in mgr.stream(ChatRequest(session_id=f"cite-{i}", user_id=f"cite-user-{i}", message=q)):
            if ev.get("event") == "context":
                hits = [h["source"] for h in ev["retrieval_hits"]]
            if ev.get("event") == "done":
                text = ev["text"]
        lats.append(time.perf_counter() - t)
        tags = re.findall(r"\[source:([^\]]+)\]", text)
        doc_tags = [t_ for t_ in tags if t_ not in {"crm_tool", "calendar_tool", "catalog_tool", "calculator_tool"}]
        has_cite = bool(doc_tags)
        is_exact = any(t_ == gold for t_ in doc_tags)
        is_grounded = bool(re.search(kw, text, re.I))
        cited += has_cite; exact_cited += is_exact; grounded += is_grounded
        print(f"[{'C' if has_cite else '-'}{'X' if is_exact else '-'}{'G' if is_grounded else '-'}] "
              f"{lats[-1]:5.1f}s {q}")
        print(f"      tags={doc_tags} top_hit={hits[0] if hits else None}")
        print(f"      {text.strip()[:180]}")

    n = len(CASES)
    print(f"\ncited_any={cited}/{n} ({cited/n*100:.0f}%)  exact_gold_tag={exact_cited}/{n} ({exact_cited/n*100:.0f}%)  "
          f"grounded={grounded}/{n} ({grounded/n*100:.0f}%)  mean_latency={statistics.mean(lats):.1f}s")


asyncio.run(main())
