from __future__ import annotations

import asyncio
import base64
import json
import os
import statistics
import time
from pathlib import Path

import websockets

WS_URL = os.getenv("AUDIO_STRESS_WS_URL", "ws://127.0.0.1:8000/ws/chat")
AUDIO_PATH = Path(os.getenv("AUDIO_STRESS_AUDIO", "scripts/demo_booking.wav"))
OUTPUT_PATH = Path("audio_stress_test_results.json")
CONCURRENT_USERS = int(os.getenv("AUDIO_STRESS_USERS", "4"))
CHUNK_SIZE = int(os.getenv("AUDIO_STRESS_CHUNK_SIZE", "4096"))
VOICE_REPLY = os.getenv("AUDIO_STRESS_VOICE_REPLY", "true").strip().lower() == "true"


async def run_audio_user(user_index: int, audio_bytes: bytes) -> dict:
    stream_id = f"audio-user-{user_index}"
    async with websockets.connect(WS_URL, max_size=4_000_000) as websocket:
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
                "voice_reply": VOICE_REPLY,
                "session": session,
            }))

        buffered_events = 0
        delta_count = 0
        transcript = None
        reply = None
        voice_latency = None
        server_text_timings = {}
        server_voice_timings = {}
        while True:
            event = json.loads(await websocket.recv())
            event_type = event.get("type")
            if event_type == "audio_buffered":
                buffered_events += 1
            elif event_type == "transcript":
                transcript = event["text"]
            elif event_type == "delta":
                delta_count += 1
            elif event_type == "end":
                reply = event["reply"]
                duration = time.perf_counter() - started
                server_text_timings = event.get("timings") or {}
                if not VOICE_REPLY:
                    return {
                        "user_index": user_index,
                        "latency_s": round(duration, 3),
                        "transcript": transcript,
                        "reply": reply,
                        "delta_events": delta_count,
                        "audio_buffered_events": buffered_events,
                        "server_text_timings": server_text_timings,
                    }
            elif event_type == "voice":
                voice_latency = time.perf_counter() - started
                server_voice_timings = event.get("timings") or {}
                return {
                    "user_index": user_index,
                    "latency_s": round(duration, 3),
                    "voice_latency_s": round(voice_latency, 3) if voice_latency is not None else None,
                    "transcript": transcript,
                    "reply": reply,
                    "delta_events": delta_count,
                    "audio_buffered_events": buffered_events,
                    "server_text_timings": server_text_timings,
                    "server_voice_timings": server_voice_timings,
                }
            elif event_type == "error":
                raise RuntimeError(f"user {user_index}: {event['detail']}")


async def main() -> None:
    audio_bytes = AUDIO_PATH.read_bytes()
    results = await asyncio.gather(*[run_audio_user(index, audio_bytes) for index in range(CONCURRENT_USERS)])

    latencies = [item["latency_s"] for item in results]
    report = {
        "ws_url": WS_URL,
        "audio_path": str(AUDIO_PATH),
        "concurrent_users": CONCURRENT_USERS,
        "voice_reply": VOICE_REPLY,
        "avg_latency_s": round(statistics.mean(latencies), 3),
        "max_latency_s": round(max(latencies), 3),
        "results": results,
    }
    voice_latencies = [item["voice_latency_s"] for item in results if item.get("voice_latency_s") is not None]
    if voice_latencies:
        report["avg_voice_latency_s"] = round(statistics.mean(voice_latencies), 3)
        report["max_voice_latency_s"] = round(max(voice_latencies), 3)
    OUTPUT_PATH.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nResults saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
