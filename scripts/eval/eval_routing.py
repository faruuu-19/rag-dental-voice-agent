"""Tool-routing accuracy for the heuristic planner + cache-hit latency measurement."""
from __future__ import annotations
import asyncio, os, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from app.config import Settings
from app.services.planner import HeuristicPlanner
from app.services.rag import Retriever

# (message, expected tool names as a set)
CASES = [
    ("My name is Sana Malik and I prefer morning appointments", {"crm_tool"}),
    ("I'm back", {"crm_tool"}),
    ("remember me please", {"crm_tool"}),
    ("My email is sana@example.com", {"crm_tool"}),
    ("You can reach me at my phone number +1 555 123 4567", {"crm_tool"}),
    ("Remember that: I am allergic to latex", {"crm_tool"}),
    ("How much is a root canal?", {"catalog_tool"}),
    ("What does teeth whitening cost?", {"catalog_tool"}),
    ("What is the price of a crown?", {"catalog_tool"}),
    ("Tell me about your cleaning service", {"catalog_tool"}),
    ("calculate 450 + 120", {"calculator_tool"}),
    ("(450 + 120) * 0.8", {"calculator_tool"}),
    ("Book me an appointment on 2026-05-06 10:30 for a routine cleaning",
     {"calendar_tool", "catalog_tool"}),
    ("Book a root canal for 2026-06-01 09:00", {"calendar_tool", "catalog_tool"}),
    ("Show my upcoming appointments", {"calendar_tool"}),
    ("list my appointments", {"calendar_tool"}),
    ("What is your cancellation policy?", set()),
    ("How long does whitening last?", set()),
    ("What are your opening hours?", set()),
    ("Does insurance cover implants?", set()),
    ("What should I do after an extraction?", set()),
    ("Where do I park?", set()),
]

# messages that MUST trigger retrieval
RAG_EXPECTED = [
    ("What is your cancellation policy?", True),
    ("Does my insurance cover a crown?", True),
    ("What are your clinic hours?", True),
    ("What is the aftercare for a filling?", True),
    ("calculate 2 + 2", False),
    ("Show my upcoming appointments", False),
]


async def main() -> None:
    p = HeuristicPlanner()
    exact = 0
    tp = fp = fn = 0
    for msg, expected in CASES:
        plan = p.plan(message=msg, user_id="u1")
        got = {c.name for c in plan.tool_calls}
        if got == expected:
            exact += 1
        else:
            print(f"  ROUTING MISS: {msg!r} expected={expected or '{}'} got={got or '{}'}")
        tp += len(got & expected); fp += len(got - expected); fn += len(expected - got)
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    print(f"routing_cases={len(CASES)} exact_set_match={exact/len(CASES)*100:.1f}% ({exact}/{len(CASES)})")
    print(f"tool_precision={prec*100:.1f}% tool_recall={rec*100:.1f}% tool_f1={f1*100:.1f}%")

    rag_ok = sum(1 for m, e in RAG_EXPECTED if p.plan(message=m, user_id="u1").requires_rag == e)
    print(f"rag_gating_accuracy={rag_ok/len(RAG_EXPECTED)*100:.1f}% ({rag_ok}/{len(RAG_EXPECTED)})")

    # ---- query-embedding cache effect ----
    s = Settings.from_env()
    s = Settings(**{**s.__dict__, "index_dir": Path("data/index_eval_st")})
    r = Retriever(s)
    await r.load()
    q = "What is your cancellation policy?"
    cold, warm = [], []
    for i in range(20):
        r._query_cache.clear()
        t = time.perf_counter(); await r.retrieve(q); cold.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter(); await r.retrieve(q); warm.append((time.perf_counter() - t) * 1000)
    print(f"retrieval_cold_ms={statistics.mean(cold):.2f} retrieval_cached_ms={statistics.mean(warm):.3f} "
          f"speedup={statistics.mean(cold)/statistics.mean(warm):.0f}x")


asyncio.run(main())
