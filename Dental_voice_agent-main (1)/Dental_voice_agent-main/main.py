from __future__ import annotations

import asyncio
import base64
import binascii
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from assistant_ext.runtime import RAGToolRuntime
from assistant_ext.tools.mcp_server import configure_mcp_services, mcp
from asr_engine import ASRTranscript, ASRUnavailableError, WhisperASR
from conversation_manager import ConversationService, SessionMemory, new_session_memory
from llm_engine import OllamaLLM
from tts_engine import PiperTTS, TTSUnavailableError

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"

llm = OllamaLLM()
asr = WhisperASR()
tts = PiperTTS()
runtime = RAGToolRuntime(BASE_DIR)
service = ConversationService(llm, runtime=runtime)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await runtime.init()
    configure_mcp_services(
        crm_service=runtime.crm,
        calendar_service=runtime.calendar,
        catalog_service=runtime.catalog,
        calculator_service=runtime.calculator,
    )
    async with mcp.session_manager.run():
        yield
    await llm.close()


app = FastAPI(
    title="SmileCare Conversational AI",
    version="2.0.0",
    summary="Stateless local dental clinic assistant with FastAPI, WebSocket streaming, and Ollama.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
app.mount("/mcp", mcp.streamable_http_app())
app.state.llm = llm
app.state.asr = asr
app.state.tts = tts
app.state.service = service
app.state.runtime = runtime


class SessionPayload(BaseModel):
    session_id: Optional[str] = None
    profile_id: Optional[str] = None
    window_size: int = 8
    history: List[Dict[str, str]] = Field(default_factory=list)
    intent: Optional[str] = None
    state: Optional[str] = None
    entities: Dict[str, Any] = Field(default_factory=dict)
    policy_flags: Dict[str, Any] = Field(default_factory=dict)
    conversation_summary: str = ""
    long_term_memory: Dict[str, Any] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    message: Optional[str] = Field(default=None, min_length=1)
    audio: Optional[str] = None
    audio_format: str = "wav"
    sample_rate: Optional[int] = None
    channels: int = 1
    voice_reply: bool = False
    session: Optional[SessionPayload] = None

    @model_validator(mode="after")
    def validate_input(self) -> "ChatRequest":
        if bool(self.message and self.message.strip()) == bool(self.audio):
            raise ValueError("Provide exactly one of 'message' or 'audio'.")
        return self


class ChatResponse(BaseModel):
    reply: str
    intent: str
    state: str
    session: Dict[str, Any]
    context: Optional[Dict[str, Any]] = None
    input_mode: str
    transcript: Optional[str] = None
    audio_reply: Optional[str] = None
    audio_reply_format: Optional[str] = None
    audio_reply_sample_rate: Optional[int] = None
    tts_model: Optional[str] = None
    timings: Optional[Dict[str, Any]] = None


class SessionResponse(BaseModel):
    session: Dict[str, Any]


@dataclass
class AudioBuffer:
    audio_format: str = "wav"
    sample_rate: Optional[int] = None
    channels: int = 1
    chunks: List[bytes] = field(default_factory=list)
    buffered_bytes: int = 0

    def append(
        self,
        chunk: bytes,
        audio_format: Optional[str] = None,
        sample_rate: Optional[int] = None,
        channels: Optional[int] = None,
    ) -> None:
        if audio_format:
            self.audio_format = audio_format
        if sample_rate:
            self.sample_rate = sample_rate
        if channels:
            self.channels = channels
        self.chunks.append(chunk)
        self.buffered_bytes += len(chunk)

    def consume(self) -> bytes:
        payload = b"".join(self.chunks)
        self.chunks.clear()
        self.buffered_bytes = 0
        return payload


def _service() -> ConversationService:
    return app.state.service


def _asr() -> WhisperASR:
    return app.state.asr


def _tts() -> PiperTTS:
    return app.state.tts


async def _transcribe_audio_payload(
    encoded_audio: str,
    audio_format: str,
    sample_rate: Optional[int] = None,
    channels: int = 1,
) -> ASRTranscript:
    return await _asr().transcribe_base64_audio(
        encoded_audio,
        audio_format=audio_format,
        sample_rate=sample_rate,
        channels=channels,
    )


async def _resolve_chat_input(payload: ChatRequest) -> tuple[str, str, Optional[str]]:
    if payload.message:
        return payload.message.strip(), "text", None

    transcript = await _transcribe_audio_payload(
        payload.audio or "",
        payload.audio_format,
        sample_rate=payload.sample_rate,
        channels=payload.channels,
    )
    return transcript.text, "audio", transcript.text


async def _build_tts_payload(reply_text: str) -> Optional[dict]:
    try:
        audio = await _tts().synthesize(reply_text)
    except TTSUnavailableError:
        return None

    return {
        "audio": base64.b64encode(audio.audio_bytes).decode("ascii"),
        "audio_format": audio.audio_format,
        "sample_rate": audio.sample_rate,
        "model": audio.model,
        "mime_type": audio.mime_type,
        "cached": audio.cached,
    }


async def _build_tts_payload_with_metrics(reply_text: str) -> tuple[Optional[dict], float]:
    started = time.perf_counter()
    payload = await _build_tts_payload(reply_text)
    return payload, time.perf_counter() - started


async def _collect_audio_message(
    payload: dict,
    audio_streams: Dict[str, AudioBuffer],
    websocket: WebSocket,
) -> tuple[Optional[str], Optional[str], Optional[str], Optional[dict]]:
    stream_id = str(payload.get("stream_id") or "default")
    encoded_audio = payload.get("audio")
    is_final = bool(payload.get("is_final", True))

    if not encoded_audio:
        if not is_final:
            return None, None, None, None
        buffer = audio_streams.get(stream_id)
        if not buffer or buffer.buffered_bytes <= 0:
            raise ASRUnavailableError("No buffered audio was available to finalize.")
        await websocket.send_json({
            "type": "audio_buffered",
            "stream_id": stream_id,
            "buffered_bytes": buffer.buffered_bytes,
            "is_final": True,
        })
        audio_bytes = buffer.consume()
        audio_streams.pop(stream_id, None)
        started = time.perf_counter()
        transcript = await _asr().transcribe_bytes(
            audio_bytes,
            audio_format=buffer.audio_format,
            sample_rate=buffer.sample_rate,
            channels=buffer.channels,
        )
        elapsed = time.perf_counter() - started
        await websocket.send_json({
            "type": "transcript",
            "stream_id": stream_id,
            "text": transcript.text,
            "duration_seconds": round(transcript.duration_seconds, 3),
            "model": transcript.model,
            "cached": transcript.cached,
            "timings": {
                "asr_s": round(elapsed, 3),
            },
        })
        return transcript.text, "audio", transcript.text, {
            "asr_s": round(elapsed, 3),
            "asr_cached": transcript.cached,
        }

    try:
        chunk = base64.b64decode(encoded_audio, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ASRUnavailableError("Audio payload must be valid base64.") from exc

    buffer = audio_streams.setdefault(stream_id, AudioBuffer())
    buffer.append(
        chunk,
        audio_format=payload.get("audio_format"),
        sample_rate=payload.get("sample_rate"),
        channels=payload.get("channels"),
    )
    await websocket.send_json({
        "type": "audio_buffered",
        "stream_id": stream_id,
        "buffered_bytes": buffer.buffered_bytes,
        "is_final": is_final,
    })

    if not is_final:
        return None, None, None, None

    audio_bytes = buffer.consume()
    audio_streams.pop(stream_id, None)
    started = time.perf_counter()
    transcript = await _asr().transcribe_bytes(
        audio_bytes,
        audio_format=buffer.audio_format,
        sample_rate=buffer.sample_rate,
        channels=buffer.channels,
    )
    elapsed = time.perf_counter() - started
    await websocket.send_json({
        "type": "transcript",
        "stream_id": stream_id,
        "text": transcript.text,
        "duration_seconds": round(transcript.duration_seconds, 3),
        "model": transcript.model,
        "cached": transcript.cached,
        "timings": {
            "asr_s": round(elapsed, 3),
        },
    })
    return transcript.text, "audio", transcript.text, {
        "asr_s": round(elapsed, 3),
        "asr_cached": transcript.cached,
    }


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/health")
async def health() -> dict:
    llm_health = await app.state.llm.health()
    asr_health = await _asr().health()
    tts_health = await _tts().health()
    return {
        "status": "ok",
        "backend_mode": "stateless",
        "session_storage": "client-side payload",
        "llm": llm_health,
        "asr": asr_health,
        "tts": tts_health,
        "rag_tools": app.state.runtime.health(),
    }


@app.get("/api/tools")
async def list_tools() -> dict:
    return {"tools": app.state.runtime.tool_definitions()}


@app.get("/api/profile/{profile_id}")
async def read_profile(profile_id: str) -> dict:
    profile = await app.state.runtime.get_profile(profile_id)
    return {"profile": profile.model_dump(mode="json") if profile else None}


@app.post("/api/reindex")
async def reindex() -> dict:
    chunks = await app.state.runtime.reindex()
    return {"status": "ok", "chunks_indexed": chunks}


@app.post("/sessions", response_model=SessionResponse)
async def create_session() -> SessionResponse:
    return SessionResponse(session=new_session_memory().to_dict())


@app.delete("/sessions/{session_id}", response_model=SessionResponse)
async def reset_session(session_id: str) -> SessionResponse:
    session = SessionMemory.from_dict({"session_id": session_id})
    session.reset(new_session_id=False)
    return SessionResponse(session=session.to_dict())


@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    session = SessionMemory.from_dict(payload.session.model_dump() if payload.session else None)
    total_started = time.perf_counter()
    asr_timings = None
    if payload.message:
        message_text, input_mode, transcript = payload.message.strip(), "text", None
    else:
        asr_started = time.perf_counter()
        transcript_result = await _transcribe_audio_payload(
            payload.audio or "",
            payload.audio_format,
            sample_rate=payload.sample_rate,
            channels=payload.channels,
        )
        asr_elapsed = time.perf_counter() - asr_started
        message_text, input_mode, transcript = transcript_result.text, "audio", transcript_result.text
        asr_timings = {
            "asr_s": round(asr_elapsed, 3),
            "asr_cached": transcript_result.cached,
        }

    reply_started = time.perf_counter()
    reply = await _service().reply(session, message_text)
    reply_elapsed = time.perf_counter() - reply_started
    tts_payload = None
    tts_elapsed = None
    if payload.voice_reply:
        tts_payload, tts_elapsed_value = await _build_tts_payload_with_metrics(reply.text)
        tts_elapsed = tts_elapsed_value if tts_payload is not None else None

    timings = {
        "reply_s": round(reply_elapsed, 3),
        "total_s": round(time.perf_counter() - total_started, 3),
    }
    if asr_timings:
        timings.update(asr_timings)
    if tts_elapsed is not None:
        timings["tts_s"] = round(tts_elapsed, 3)
        timings["tts_cached"] = bool(tts_payload and tts_payload.get("cached"))
    return ChatResponse(
        reply=reply.text,
        intent=reply.intent,
        state=reply.state,
        session=reply.session,
        context=reply.context,
        input_mode=input_mode,
        transcript=transcript,
        audio_reply=tts_payload["audio"] if tts_payload else None,
        audio_reply_format=tts_payload["audio_format"] if tts_payload else None,
        audio_reply_sample_rate=tts_payload["sample_rate"] if tts_payload else None,
        tts_model=tts_payload["model"] if tts_payload else None,
        timings=timings,
    )


@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket) -> None:
    await websocket.accept()
    await websocket.send_json({"type": "session", "session": new_session_memory().to_dict()})
    audio_streams: Dict[str, AudioBuffer] = {}

    try:
        while True:
            payload = await websocket.receive_json()
            action = payload.get("action", "message")

            if action == "new_session":
                audio_streams.clear()
                current = SessionMemory.from_dict(payload.get("session"))
                await websocket.send_json({
                    "type": "session",
                    "session": new_session_memory(profile_id=current.profile_id).to_dict(),
                })
                continue

            if action == "reset":
                audio_streams.clear()
                current = SessionMemory.from_dict(payload.get("session"))
                current.reset(new_session_id=False)
                await websocket.send_json({"type": "reset", "session": current.to_dict()})
                continue

            message = (payload.get("message") or "").strip()
            input_mode = "text"
            transcript = None
            stage_timings: Dict[str, Any] = {}
            total_started = time.perf_counter()
            if message and payload.get("audio"):
                await websocket.send_json({"type": "error", "detail": "Provide either text or audio, not both."})
                continue
            is_audio_payload = bool(payload.get("audio")) or (
                bool(payload.get("is_final")) and bool(payload.get("stream_id"))
            )
            if is_audio_payload:
                message, input_mode, transcript, asr_timings = await _collect_audio_message(payload, audio_streams, websocket)
                if not message:
                    continue
                if asr_timings:
                    stage_timings.update(asr_timings)
            if not message:
                await websocket.send_json({"type": "error", "detail": "Message cannot be empty."})
                continue

            session = SessionMemory.from_dict(payload.get("session"))
            await websocket.send_json({
                "type": "start",
                "session": session.to_dict(),
                "intent": session.intent.value if session.intent else "OUT_OF_SCOPE",
                "state": session.state.value if session.state else "IDLE",
                "input_mode": input_mode,
                "transcript": transcript,
            })

            reply_started = time.perf_counter()
            reply = await _service().reply(session, message)
            stage_timings["reply_s"] = round(time.perf_counter() - reply_started, 3)

            tts_task = None
            if bool(payload.get("voice_reply")):
                tts_task = asyncio.create_task(_build_tts_payload_with_metrics(reply.text))

            if reply.context:
                await websocket.send_json({"type": "context", "context": reply.context})

            for chunk in _service()._chunk_text(reply.text):
                await websocket.send_json({"type": "delta", "content": chunk})
                await asyncio.sleep(0)

            stage_timings["total_to_text_s"] = round(time.perf_counter() - total_started, 3)
            await websocket.send_json({
                "type": "end",
                "reply": reply.text,
                "intent": reply.intent,
                "state": reply.state,
                "session": reply.session,
                "context": reply.context,
                "input_mode": input_mode,
                "transcript": transcript,
                "timings": stage_timings,
            })

            if tts_task is not None:
                tts_payload, tts_elapsed = await tts_task
                voice_timings = {
                    **stage_timings,
                    "tts_s": round(tts_elapsed, 3),
                    "tts_cached": bool(tts_payload and tts_payload.get("cached")),
                    "total_to_voice_s": round(time.perf_counter() - total_started, 3),
                }
                await websocket.send_json({
                    "type": "voice",
                    "available": tts_payload is not None,
                    "audio": tts_payload["audio"] if tts_payload is not None else None,
                    "audio_format": tts_payload["audio_format"] if tts_payload is not None else None,
                    "sample_rate": tts_payload["sample_rate"] if tts_payload is not None else None,
                    "model": tts_payload["model"] if tts_payload is not None else None,
                    "mime_type": tts_payload["mime_type"] if tts_payload is not None else None,
                    "timings": voice_timings,
                })
    except WebSocketDisconnect:
        return
    except (ASRUnavailableError, Exception) as exc:
        await websocket.send_json({"type": "error", "detail": str(exc)})
        await websocket.close(code=1011)
