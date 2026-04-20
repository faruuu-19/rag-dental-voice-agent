from __future__ import annotations

import asyncio
import base64
import json
import os
import statistics
import time
from pathlib import Path

import websockets

WS_URL = os.getenv("VOICE_BENCHMARK_WS_URL", "ws://127.0.0.1:8000/ws/chat")
AUDIO_PATH = Path(os.getenv("VOICE_BENCHMARK_AUDIO", "scripts/demo_booking.wav"))
RUNS = int(os.getenv("VOICE_BENCHMARK_RUNS", "3"))
CHUNK_SIZE = int(os.getenv("VOICE_BENCHMARK_CHUNK_SIZE", "4096"))
OUTPUT_PATH = Path("voice_benchmark_results.json")


async def run_once(run_index: int, audio_bytes: bytes) -> dict:
    stream_id = f"voice-bench-{run_index}"
    async with websockets.connect(WS_URL, max_size=8_000_000) as websocket:
        session_event = json.loads(await websocket.recv())
        session = session_event["session"]

        started = time.perf_counter()
        for offset in range(0, len(audio_bytes), CHUNK_SIZE):
            chunk = audio_bytes[offset: offset + CHUNK_SIZE]
            await websocket.send(json.dumps({
                "audio": base64.b64encode(chunk).decode("ascii"),
                "audio_format": "wav",
                "stream_id": stream_id,
                "is_final": offset + CHUNK_SIZE >= len(audio_bytes),
                "voice_reply": True,
                "session": session,
            }))

        transcript = None
        reply = None
        end_latency = None
        voice_latency = None
        end_timings = {}
        voice_timings = {}

        while True:
            event = json.loads(await websocket.recv())
            event_type = event.get("type")
            if event_type == "transcript":
                transcript = event.get("text")
            elif event_type == "end":
                reply = event.get("reply")
                end_latency = time.perf_counter() - started
                end_timings = event.get("timings") or {}
            elif event_type == "voice":
                voice_latency = time.perf_counter() - started
                voice_timings = event.get("timings") or {}
                if not event.get("available", True):
                    voice_timings["available"] = False
                break
            elif event_type == "error":
                raise RuntimeError(event["detail"])

        return {
            "run_index": run_index,
            "transcript": transcript,
            "reply": reply,
            "text_latency_s": round(end_latency or 0.0, 3),
            "voice_latency_s": round(voice_latency or 0.0, 3),
            "server_text_timings": end_timings,
            "server_voice_timings": voice_timings,
        }


async def main() -> None:
    audio_bytes = AUDIO_PATH.read_bytes()
    results = []
    for run_index in range(RUNS):
        results.append(await run_once(run_index, audio_bytes))

    text_latencies = [item["text_latency_s"] for item in results]
    voice_latencies = [item["voice_latency_s"] for item in results]
    report = {
        "ws_url": WS_URL,
        "audio_path": str(AUDIO_PATH),
        "runs": RUNS,
        "avg_text_latency_s": round(statistics.mean(text_latencies), 3),
        "avg_voice_latency_s": round(statistics.mean(voice_latencies), 3),
        "min_voice_latency_s": round(min(voice_latencies), 3),
        "max_voice_latency_s": round(max(voice_latencies), 3),
        "results": results,
    }
    OUTPUT_PATH.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nResults saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
