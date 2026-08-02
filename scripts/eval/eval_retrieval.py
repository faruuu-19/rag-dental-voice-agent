"""Retrieval quality + latency eval. Usage: python eval_retrieval.py [hashing|st]"""
from __future__ import annotations
import asyncio, os, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
os.chdir(ROOT)

MODE = sys.argv[1] if len(sys.argv) > 1 else "st"
if MODE == "hashing":
    # force the fallback embedder by making the import fail
    import builtins
    _real = builtins.__import__
    def _blocked(name, *a, **k):
        if name.startswith("sentence_transformers"):
            raise ImportError("blocked for baseline eval")
        return _real(name, *a, **k)
    builtins.__import__ = _blocked

from app.config import Settings
from app.services.rag import Retriever
from goldset import GOLD


async def main() -> None:
    settings = Settings.from_env()
    settings = Settings(**{**settings.__dict__, "index_dir": Path(f"data/index_eval_{MODE}")})
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    r = Retriever(settings)
    print(f"mode={MODE} embedder={r.embedder._mode} dim={r.embedder.dimension}")

    t0 = time.perf_counter()
    n = await r.rebuild()
    build_s = time.perf_counter() - t0
    print(f"chunks_indexed={n} index_build_s={build_s:.2f}")

    hits_at = {1: 0, 3: 0, 4: 0}
    rr = []
    lat = []
    misses = []
    for q, gold in GOLD:
        t = time.perf_counter()
        res = await r.retrieve(q, top_k=10)
        lat.append((time.perf_counter() - t) * 1000)
        srcs = [h.source for h in res]
        rank = srcs.index(gold) + 1 if gold in srcs else 0
        rr.append(1.0 / rank if rank else 0.0)
        for k in hits_at:
            if rank and rank <= k:
                hits_at[k] += 1
        if not (rank and rank <= 4):
            misses.append((q, gold, srcs[:3]))

    total = len(GOLD)
    print(f"queries={total}")
    for k in sorted(hits_at):
        print(f"recall@{k}={hits_at[k]/total*100:.1f}%  ({hits_at[k]}/{total})")
    print(f"MRR@10={statistics.mean(rr):.3f}")
    lat.sort()
    print(f"retrieval_latency_ms mean={statistics.mean(lat):.2f} p50={lat[len(lat)//2]:.2f} "
          f"p95={lat[int(len(lat)*0.95)]:.2f} max={lat[-1]:.2f}")
    print(f"misses_at_4={len(misses)}")
    for m in misses:
        print("  MISS:", m[0], "| gold:", m[1], "| got:", m[2])


asyncio.run(main())
