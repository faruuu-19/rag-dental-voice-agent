from __future__ import annotations

import argparse
import asyncio
import base64
import json
from pathlib import Path

import websockets


async def stream_audio(ws_url: str, audio_path: Path, chunk_size: int, stream_id: str) -> None:
    audio_bytes = audio_path.read_bytes()

    async with websockets.connect(ws_url, max_size=4_000_000) as websocket:
        session_event = json.loads(await websocket.recv())
        print("session:", session_event["session"]["session_id"])
        session = session_event["session"]

        for offset in range(0, len(audio_bytes), chunk_size):
            chunk = audio_bytes[offset: offset + chunk_size]
            payload = {
                "audio": base64.b64encode(chunk).decode("ascii"),
                "audio_format": "wav",
                "stream_id": stream_id,
                "is_final": offset + chunk_size >= len(audio_bytes),
                "session": session,
            }
            await websocket.send(json.dumps(payload))

        while True:
            event = json.loads(await websocket.recv())
            event_type = event.get("type")
            if event_type == "audio_buffered":
                print(f"buffered: {event['buffered_bytes']} bytes final={event['is_final']}")
            elif event_type == "transcript":
                print("transcript:", event["text"])
            elif event_type == "start":
                print("intent:", event["intent"], "state:", event["state"])
            elif event_type == "delta":
                print(event["content"], end="", flush=True)
            elif event_type == "end":
                print("\nreply:", event["reply"])
                print("updated session:", event["session"]["session_id"])
                break
            elif event_type == "error":
                raise RuntimeError(event["detail"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Send WAV audio to the SmileCare WebSocket endpoint.")
    parser.add_argument("--ws-url", default="ws://127.0.0.1:8000/ws/chat")
    parser.add_argument("--audio-path", default="scripts/demo_booking.wav")
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--stream-id", default="demo-audio")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(stream_audio(args.ws_url, Path(args.audio_path), args.chunk_size, args.stream_id))
