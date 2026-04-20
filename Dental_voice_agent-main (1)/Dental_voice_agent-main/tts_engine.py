from __future__ import annotations

import asyncio
import os
import tempfile
import wave
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


class TTSUnavailableError(RuntimeError):
    pass


@dataclass
class TTSAudio:
    audio_bytes: bytes
    sample_rate: int
    model: str
    audio_format: str = "wav"
    mime_type: str = "audio/wav"
    cached: bool = False


class PiperTTS:
    def __init__(
        self,
        model_path: Optional[str] = None,
        config_path: Optional[str] = None,
        binary_path: Optional[str] = None,
        speaker: Optional[int] = None,
        length_scale: Optional[float] = None,
        max_concurrency: Optional[int] = None,
        cache_size: Optional[int] = None,
    ) -> None:
        raw_model_path = model_path or os.getenv("TTS_MODEL_PATH")
        self.model_path = Path(raw_model_path).expanduser() if raw_model_path else None
        self.config_path = Path(config_path or os.getenv("TTS_CONFIG_PATH", "")).expanduser() if (
            config_path or os.getenv("TTS_CONFIG_PATH")
        ) else None
        self.binary_path = binary_path or os.getenv("TTS_PIPER_BIN") or "piper"
        self.speaker = speaker if speaker is not None else self._parse_optional_int(os.getenv("TTS_SPEAKER"))
        self.length_scale = (
            length_scale if length_scale is not None else self._parse_optional_float(os.getenv("TTS_LENGTH_SCALE"))
        )
        concurrency = max_concurrency or int(os.getenv("TTS_MAX_CONCURRENCY", "1"))
        self.cache_size = cache_size if cache_size is not None else int(os.getenv("TTS_CACHE_SIZE", "64"))
        self._semaphore = asyncio.Semaphore(max(1, concurrency))
        self._cache: OrderedDict[str, TTSAudio] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0

    async def health(self) -> dict:
        available, details = self._availability()
        return {
            "available": available,
            "backend": "piper",
            "binary": self.binary_path,
            "model_path": str(self.model_path) if self.model_path else None,
            "config_path": str(self.config_path) if self.config_path else None,
            "speaker": self.speaker,
            "cache_entries": len(self._cache),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            **details,
        }

    async def synthesize(self, text: str) -> TTSAudio:
        normalized = " ".join(text.split()).strip()
        if not normalized:
            raise TTSUnavailableError("Assistant reply is empty, so no voice output was generated.")

        available, details = self._availability()
        if not available:
            raise TTSUnavailableError(details["error"])

        cached = self._get_cached(normalized)
        if cached is not None:
            return cached

        async with self._semaphore:
            audio = await self._synthesize_with_piper(normalized)
        self._store_cached(normalized, audio)
        return audio

    def _availability(self) -> tuple[bool, dict]:
        if not self.binary_path:
            return False, {"error": "Piper binary path is not configured."}
        if self.model_path is None:
            return False, {"error": "Set TTS_MODEL_PATH to a local Piper voice model (.onnx)."}
        if not self.model_path.exists():
            return False, {"error": f"TTS model was not found at {self.model_path}."}
        if self.config_path and not self.config_path.exists():
            return False, {"error": f"TTS config was not found at {self.config_path}."}
        return True, {"model": self.model_path.name}

    async def _synthesize_with_piper(self, text: str) -> TTSAudio:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir="/tmp") as handle:
            output_path = Path(handle.name)

        command = [self.binary_path, "--model", str(self.model_path), "--output_file", str(output_path)]
        if self.config_path is not None:
            command.extend(["--config", str(self.config_path)])
        if self.speaker is not None:
            command.extend(["--speaker", str(self.speaker)])
        if self.length_scale is not None:
            command.extend(["--length_scale", str(self.length_scale)])

        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            output_path.unlink(missing_ok=True)
            raise TTSUnavailableError(
                "Piper is not installed or not on PATH. Set TTS_PIPER_BIN or install the Piper binary locally."
            ) from exc

        stdout, stderr = await process.communicate(text.encode("utf-8"))
        if process.returncode != 0:
            output_path.unlink(missing_ok=True)
            detail = stderr.decode("utf-8", errors="ignore").strip() or stdout.decode("utf-8", errors="ignore").strip()
            raise TTSUnavailableError(detail or "Piper failed to synthesize assistant speech.")

        try:
            audio_bytes = output_path.read_bytes()
            sample_rate = self._read_sample_rate(output_path)
        finally:
            output_path.unlink(missing_ok=True)

        return TTSAudio(
            audio_bytes=audio_bytes,
            sample_rate=sample_rate,
            model=self.model_path.name,
        )

    def _get_cached(self, normalized_text: str) -> Optional[TTSAudio]:
        if self.cache_size <= 0:
            return None
        cached = self._cache.get(normalized_text)
        if cached is None:
            self._cache_misses += 1
            return None
        self._cache.move_to_end(normalized_text)
        self._cache_hits += 1
        return TTSAudio(
            audio_bytes=cached.audio_bytes,
            sample_rate=cached.sample_rate,
            model=cached.model,
            audio_format=cached.audio_format,
            mime_type=cached.mime_type,
            cached=True,
        )

    def _store_cached(self, normalized_text: str, audio: TTSAudio) -> None:
        if self.cache_size <= 0:
            return
        self._cache[normalized_text] = TTSAudio(
            audio_bytes=audio.audio_bytes,
            sample_rate=audio.sample_rate,
            model=audio.model,
            audio_format=audio.audio_format,
            mime_type=audio.mime_type,
            cached=False,
        )
        self._cache.move_to_end(normalized_text)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    @staticmethod
    def _read_sample_rate(output_path: Path) -> int:
        try:
            with wave.open(str(output_path), "rb") as wav_file:
                return wav_file.getframerate()
        except wave.Error as exc:
            raise TTSUnavailableError("Piper returned an invalid WAV file.") from exc

    @staticmethod
    def _parse_optional_int(value: Optional[str]) -> Optional[int]:
        if value is None or value == "":
            return None
        return int(value)

    @staticmethod
    def _parse_optional_float(value: Optional[str]) -> Optional[float]:
        if value is None or value == "":
            return None
        return float(value)
