"""Functional smoke test: grounding, citations, memory, booking, MCP."""
from __future__ import annotations
import asyncio, json, sys
import websockets

URL = "ws://127.0.0.1:8123/ws/chat"


async def ask(ws, msg, uid="smoke-user", sid="smoke-session"):
    import time as _t; _s=_t.perf_counter()
    await ws.send(json.dumps({"type": "chat", "session_id": sid, "user_id": uid, "message": msg}))
    ctx, text = None, ""
    while True:
        ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=120))
        if ev.get("event") == "context":
            ctx = ev
        if ev.get("event") == "done":
            text = ev["text"]; break
        if ev.get("event") == "error":
            text = "ERROR: " + str(ev.get("message")); break
    print(f"       [turn took {_t.perf_counter()-_s:.1f}s]")
    return ctx, text


async def main():
    async with websockets.connect(URL, max_size=None) as ws:
        checks = []
        for q, expect_src in [
            ("What is your cancellation policy?", "policy_cancellation_policy.md"),
            ("What should I avoid after teeth whitening?", "aftercare_whitening.md"),
            ("Does my plan have a yearly cap?", "insurance_annual_maximums.md"),
        ]:
            ctx, text = await ask(ws, q)
            srcs = [h["source"] for h in ctx["retrieval_hits"]]
            ok = expect_src in srcs
            cited = "[source:" in text
            checks.append(ok and cited)
            print(f"[{'PASS' if ok and cited else 'FAIL'}] {q}")
            print(f"       top_sources={srcs[:3]} cited={cited} retrieval_ms={ctx['retrieval_ms']}")
            print(f"       answer: {text[:150]}")

        # memory across turns
        _, t = await ask(ws, "My name is Sana Malik and I prefer morning appointments")
        ctx, t2 = await ask(ws, "I'm back", sid="smoke-session-2")
        got_name = "Sana" in t2  # models shorten to a first name; recall is what matters
        checks.append(got_name)
        print(f"[{'PASS' if got_name else 'FAIL'}] CRM memory across sessions -> {t2[:120]}")

        # price lookup + booking
        ctx, t3 = await ask(ws, "How much is a root canal?")
        has_price = "260" in t3 or "$" in t3
        checks.append(has_price)
        print(f"[{'PASS' if has_price else 'FAIL'}] catalog price -> {t3[:120]}")

        ctx, t4 = await ask(ws, "Book a root canal for 2026-09-15 10:30")
        booked = "booked" in t4.lower()
        checks.append(booked)
        print(f"[{'PASS' if booked else 'FAIL'}] booking -> {t4[:120]}")

        ctx, t5 = await ask(ws, "Show my upcoming appointments")
        listed = "2026-09-15" in t5
        checks.append(listed)
        print(f"[{'PASS' if listed else 'FAIL'}] list appointments -> {t5[:120]}")

        ctx, t6 = await ask(ws, "calculate (450 + 120) * 0.8")
        calc = "456" in t6
        checks.append(calc)
        print(f"[{'PASS' if calc else 'FAIL'}] calculator -> {t6[:120]}")

        print(f"\nSMOKE: {sum(checks)}/{len(checks)} passed")


asyncio.run(main())
