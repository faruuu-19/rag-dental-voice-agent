"""Concurrent WebSocket load test against the running FastAPI server."""
from __future__ import annotations
import asyncio, json, statistics, sys, time
import websockets

URL = "ws://127.0.0.1:8123/ws/chat"
PROMPTS = [
    "What is your cancellation policy?",
    "How much does a root canal cost?",
    "What should I do after a tooth extraction?",
    "Does my insurance cover a crown?",
    "Book a routine cleaning on 2026-05-06 10:30",
    "What are your opening hours?",
    "My name is Sana Malik and I prefer morning appointments",
    "calculate (450 + 120) * 0.8",
]


async def one_user(idx: int, turns: int, lat: list, ttft: list, errs: list) -> None:
    try:
        async with websockets.connect(URL, max_size=None) as ws:
            for t in range(turns):
                msg = PROMPTS[(idx + t) % len(PROMPTS)]
                start = time.perf_counter()
                await ws.send(json.dumps({
                    "type": "chat", "session_id": f"load-{idx}",
                    "user_id": f"load-user-{idx}", "message": msg,
                }))
                first = None
                while True:
                    ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
                    if ev.get("event") == "token" and first is None:
                        first = (time.perf_counter() - start) * 1000
                    if ev.get("event") == "done":
                        break
                    if ev.get("event") == "error":
                        errs.append(ev.get("message")); break
                lat.append((time.perf_counter() - start) * 1000)
                if first is not None:
                    ttft.append(first)
    except Exception as exc:
        errs.append(repr(exc))


async def run(users: int, turns: int) -> None:
    lat, ttft, errs = [], [], []
    t0 = time.perf_counter()
    await asyncio.gather(*(one_user(i, turns, lat, ttft, errs) for i in range(users)))
    wall = time.perf_counter() - t0
    lat.sort(); ttft.sort()
    def pct(a, p): return a[min(int(len(a) * p), len(a) - 1)] if a else float("nan")
    print(f"users={users} turns/user={turns} completed_turns={len(lat)} errors={len(errs)} "
          f"wall_s={wall:.2f} throughput_turns_per_s={len(lat)/wall:.1f}")
    print(f"  e2e_ms   mean={statistics.mean(lat):.1f} p50={pct(lat,.5):.1f} p95={pct(lat,.95):.1f} p99={pct(lat,.99):.1f} max={lat[-1]:.1f}")
    print(f"  ttft_ms  mean={statistics.mean(ttft):.1f} p50={pct(ttft,.5):.1f} p95={pct(ttft,.95):.1f}")
    if errs:
        print("  sample errors:", errs[:3])


if __name__ == "__main__":
    asyncio.run(run(int(sys.argv[1]), int(sys.argv[2])))
