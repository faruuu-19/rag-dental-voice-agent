from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import io
import os
import re
import threading
import wave
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional


class ASRUnavailableError(RuntimeError):
    pass


@dataclass
class ASRTranscript:
    text: str
    duration_seconds: float
    model: str
    cached: bool = False


class WhisperASR:
    DOMAIN_HINT = (
        "This is a dental clinic scheduling conversation. "
        "Important phrases include book an appointment, cancel an appointment, reschedule an appointment, "
        "routine check-up, cleaning, filling, teeth whitening, orthodontic consultation, braces, root canal, "
        "emergency care, Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday, AM, PM, "
        "email address, phone number, Dua Fatma, Amna Hameed, and Maria Gonzalez."
    )

    def __init__(
        self,
        model_name: Optional[str] = None,
        language: Optional[str] = None,
        max_concurrency: Optional[int] = None,
        cache_size: Optional[int] = None,
    ):
        self.model_name = model_name or os.getenv("ASR_MODEL") or "small.en"
        self.language = language or os.getenv("ASR_LANGUAGE") or "en"
        concurrency = max_concurrency or int(os.getenv("ASR_MAX_CONCURRENCY", "1"))
        self.cache_size = cache_size if cache_size is not None else int(os.getenv("ASR_CACHE_SIZE", "32"))
        self._semaphore = asyncio.Semaphore(max(1, concurrency))
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._model = None
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[str, ASRTranscript] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0

    async def health(self) -> dict:
        try:
            self._require_dependencies()
        except ASRUnavailableError as exc:
            return {
                "available": False,
                "model": self.model_name,
                "language": self.language,
                "loaded": False,
                "error": str(exc),
            }

        return {
            "available": True,
            "model": self.model_name,
            "language": self.language,
            "loaded": self._model is not None,
            "supported_formats": ["wav", "pcm_s16le"],
            "cache_entries": len(self._cache),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
        }

    async def transcribe_base64_audio(
        self,
        encoded_audio: str,
        audio_format: str = "wav",
        sample_rate: Optional[int] = None,
        channels: int = 1,
    ) -> ASRTranscript:
        if not encoded_audio:
            raise ASRUnavailableError("Audio payload is empty.")
        try:
            audio_bytes = base64.b64decode(encoded_audio, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ASRUnavailableError("Audio payload must be valid base64.") from exc
        return await self.transcribe_bytes(
            audio_bytes,
            audio_format=audio_format,
            sample_rate=sample_rate,
            channels=channels,
        )

    async def transcribe_bytes(
        self,
        audio_bytes: bytes,
        audio_format: str = "wav",
        sample_rate: Optional[int] = None,
        channels: int = 1,
    ) -> ASRTranscript:
        if not audio_bytes:
            raise ASRUnavailableError("Audio payload is empty.")

        cache_key = self._cache_key(audio_bytes, audio_format, sample_rate, channels)
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        async with self._semaphore:
            transcript = await asyncio.to_thread(
                self._transcribe_bytes_sync,
                audio_bytes,
                audio_format,
                sample_rate,
                channels,
            )
        self._store_cached(cache_key, transcript)
        return transcript

    def _transcribe_bytes_sync(
        self,
        audio_bytes: bytes,
        audio_format: str,
        sample_rate: Optional[int],
        channels: int,
    ) -> ASRTranscript:
        np, whisper = self._require_dependencies()
        audio = self._decode_audio_bytes(audio_bytes, audio_format, np, sample_rate=sample_rate, channels=channels)
        model = self._get_model(whisper)
        with self._infer_lock:
            result = model.transcribe(
                audio.samples,
                language=self.language,
                fp16=False,
                task="transcribe",
                temperature=0.0,
                beam_size=5,
                best_of=5,
                condition_on_previous_text=False,
                initial_prompt=self.DOMAIN_HINT,
            )
        text = self._clean_transcript_text(str(result.get("text", "")))
        if not text:
            raise ASRUnavailableError("ASR could not detect intelligible speech in the supplied audio.")
        if self._looks_low_quality(result, text):
            raise ASRUnavailableError(
                "I couldn't clearly understand that voice input. Please speak a little more slowly and keep the request shorter."
            )
        return ASRTranscript(text=text, duration_seconds=audio.duration_seconds, model=self.model_name)

    def _cache_key(
        self,
        audio_bytes: bytes,
        audio_format: str,
        sample_rate: Optional[int],
        channels: int,
    ) -> str:
        digest = hashlib.sha1(audio_bytes).hexdigest()
        return f"{self.model_name}:{self.language}:{audio_format}:{sample_rate}:{channels}:{digest}"

    def _get_cached(self, cache_key: str) -> Optional[ASRTranscript]:
        if self.cache_size <= 0:
            return None
        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached is None:
                self._cache_misses += 1
                return None
            self._cache.move_to_end(cache_key)
            self._cache_hits += 1
            return ASRTranscript(
                text=cached.text,
                duration_seconds=cached.duration_seconds,
                model=cached.model,
                cached=True,
            )

    def _store_cached(self, cache_key: str, transcript: ASRTranscript) -> None:
        if self.cache_size <= 0:
            return
        with self._cache_lock:
            self._cache[cache_key] = ASRTranscript(
                text=transcript.text,
                duration_seconds=transcript.duration_seconds,
                model=transcript.model,
                cached=False,
            )
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)

    def _get_model(self, whisper_module):
        if self._model is not None:
            return self._model

        with self._load_lock:
            if self._model is None:
                self._model = whisper_module.load_model(self.model_name)
        return self._model

    def _require_dependencies(self):
        try:
            import numpy as np
        except ImportError as exc:
            raise ASRUnavailableError(
                "Audio transcription requires numpy. Install the optional audio dependencies first."
            ) from exc

        try:
            import whisper
        except ImportError as exc:
            raise ASRUnavailableError(
                "Audio transcription requires openai-whisper. Install the optional audio dependencies first."
            ) from exc

        return np, whisper

    @staticmethod
    def _decode_audio_bytes(
        audio_bytes: bytes,
        audio_format: str,
        np,
        sample_rate: Optional[int] = None,
        channels: int = 1,
    ):
        format_name = audio_format.lower()
        if format_name in {"wav", "wave"}:
            return WhisperASR._decode_wav_audio(audio_bytes, np)
        if format_name in {"pcm_s16le", "s16le", "raw"}:
            return WhisperASR._decode_pcm_s16le(audio_bytes, np, sample_rate=sample_rate, channels=channels)
        raise ASRUnavailableError("Unsupported audio format. Use 'wav' or 'pcm_s16le'.")

    @staticmethod
    def _decode_wav_audio(audio_bytes: bytes, np):

        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
                sample_rate = wav_file.getframerate()
                channels = wav_file.getnchannels()
                sample_width = wav_file.getsampwidth()
                frames = wav_file.readframes(wav_file.getnframes())
        except wave.Error as exc:
            raise ASRUnavailableError("The supplied audio is not a valid WAV payload.") from exc

        if sample_width == 1:
            data = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
            data = (data - 128.0) / 128.0
        elif sample_width == 2:
            data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sample_width == 4:
            data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ASRUnavailableError("Unsupported WAV sample width. Use 8-bit, 16-bit, or 32-bit PCM.")

        if len(data) == 0:
            raise ASRUnavailableError("The supplied WAV payload does not contain any audio frames.")

        if channels > 1:
            try:
                data = data.reshape(-1, channels).mean(axis=1)
            except ValueError as exc:
                raise ASRUnavailableError("Invalid WAV channel layout.") from exc

        return WhisperASR._normalize_audio(data, sample_rate, np)

    @staticmethod
    def _decode_pcm_s16le(audio_bytes: bytes, np, sample_rate: Optional[int], channels: int):
        if not sample_rate or sample_rate <= 0:
            raise ASRUnavailableError("Raw PCM audio requires a positive sample_rate.")
        if channels <= 0:
            raise ASRUnavailableError("Raw PCM audio requires a positive channel count.")
        if len(audio_bytes) % 2 != 0:
            raise ASRUnavailableError("Raw PCM audio must contain 16-bit aligned samples.")

        data = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if len(data) == 0:
            raise ASRUnavailableError("The supplied PCM payload does not contain any audio samples.")

        if channels > 1:
            if len(data) % channels != 0:
                raise ASRUnavailableError("Invalid PCM payload for the declared number of channels.")
            data = data.reshape(-1, channels).mean(axis=1)

        return WhisperASR._normalize_audio(data, sample_rate, np)

    @staticmethod
    def _normalize_audio(data, sample_rate: int, np):
        duration_seconds = float(len(data)) / float(sample_rate or 1)
        if sample_rate != 16000:
            duration = max(duration_seconds, 0.0)
            target_samples = max(1, int(round(duration * 16000)))
            source_positions = np.linspace(0, len(data) - 1, num=len(data), dtype=np.float32)
            target_positions = np.linspace(0, len(data) - 1, num=target_samples, dtype=np.float32)
            data = np.interp(target_positions, source_positions, data).astype(np.float32)
        data = WhisperASR._apply_vad(data.astype(np.float32), np)
        if len(data) == 0:
            raise ASRUnavailableError("The supplied audio did not contain a clear spoken segment.")
        trimmed_duration = float(len(data)) / 16000.0
        return _DecodedAudio(samples=data.astype(np.float32), duration_seconds=max(trimmed_duration, 0.0))

    @staticmethod
    def _apply_vad(data, np):
        frame_size = 480
        if len(data) <= frame_size:
            return data

        frame_energies = []
        frame_slices = []
        for start in range(0, len(data), frame_size):
            frame = data[start:start + frame_size]
            if len(frame) == 0:
                continue
            frame_energies.append(float(np.sqrt(np.mean(frame * frame) + 1e-9)))
            frame_slices.append((start, start + len(frame)))

        energies = np.array(frame_energies, dtype=np.float32)
        if len(energies) == 0:
            return data

        noise_floor = float(np.percentile(energies, 35))
        threshold = max(0.012, noise_floor * 2.8)
        active = energies >= threshold
        if not active.any():
            return data

        merged_segments = []
        current_start = None
        last_active_index = None
        max_gap_frames = 8
        padding_frames = 4

        for index, is_active in enumerate(active):
            if is_active:
                if current_start is None:
                    current_start = max(0, index - padding_frames)
                last_active_index = index
                continue

            if current_start is not None and last_active_index is not None and index - last_active_index > max_gap_frames:
                merged_segments.append((current_start, min(len(active) - 1, last_active_index + padding_frames)))
                current_start = None
                last_active_index = None

        if current_start is not None and last_active_index is not None:
            merged_segments.append((current_start, min(len(active) - 1, last_active_index + padding_frames)))

        collected = []
        for start_frame, end_frame in merged_segments:
            start_sample = frame_slices[start_frame][0]
            end_sample = frame_slices[end_frame][1]
            collected.append(data[start_sample:end_sample])

        return np.concatenate(collected) if collected else data

    @staticmethod
    def _clean_transcript_text(text: str) -> str:
        cleaned = " ".join(text.split())
        if not cleaned:
            return ""
        words = cleaned.split()
        words = WhisperASR._collapse_repeated_phrases(words)
        normalized = WhisperASR._normalize_domain_terms(" ".join(words).strip(" ,.;"))
        normalized = WhisperASR._normalize_spoken_datetime_terms(normalized)
        return normalized

    @staticmethod
    def _collapse_repeated_phrases(words: list[str]) -> list[str]:
        if len(words) < 2:
            return words
        collapsed: list[str] = []
        i = 0
        while i < len(words):
            repeated = False
            max_window = min(6, (len(words) - i) // 2)
            for window in range(max_window, 0, -1):
                left = words[i:i + window]
                right = words[i + window:i + (2 * window)]
                if left == right:
                    collapsed.extend(left)
                    i += 2 * window
                    while words[i:i + window] == left:
                        i += window
                    repeated = True
                    break
            if not repeated:
                collapsed.append(words[i])
                i += 1
        return collapsed

    @staticmethod
    def _looks_low_quality(result: dict, text: str) -> bool:
        segments = result.get("segments") or []
        if not segments:
            return False

        avg_logprob = sum(float(segment.get("avg_logprob", 0.0)) for segment in segments) / len(segments)
        no_speech = max(float(segment.get("no_speech_prob", 0.0)) for segment in segments)
        compression_ratio = max(float(segment.get("compression_ratio", 1.0)) for segment in segments)
        words = text.lower().split()
        unique_ratio = len(set(words)) / max(len(words), 1)

        if no_speech > 0.72 and len(words) < 8:
            return True
        if avg_logprob < -1.15 and len(words) > 4:
            return True
        if compression_ratio > 2.6:
            return True
        if len(words) >= 8 and unique_ratio < 0.35:
            return True
        return False

    @staticmethod
    def _normalize_domain_terms(text: str) -> str:
        normalized = text
        replacements = {
            "orthodontic consideration": "orthodontic consultation",
            "orthodontic consultasian": "orthodontic consultation",
            "orthodontic consult": "orthodontic consultation",
            "routine checkup": "routine check-up",
            "routine check up": "routine check-up",
            "deep whitening": "teeth whitening",
            "teeth whiting": "teeth whitening",
            "root canal treatment": "root canal",
            "pm on a": "PM on a",
            "am on a": "AM on a",
            "2 p m": "2 PM",
            "3 p m": "3 PM",
            "4 p m": "4 PM",
            "5 p m": "5 PM",
            "10 p m": "10 PM",
            "11 a m": "11 AM",
            "12 p m": "12 PM",
        }
        for source, target in replacements.items():
            normalized = normalized.replace(source, target)
            normalized = normalized.replace(source.title(), target)

        normalized = normalized.replace(" p.m.", " PM").replace(" a.m.", " AM")
        normalized = normalized.replace(" p m", " PM").replace(" a m", " AM")
        normalized = normalized.replace(" monday next week", " Monday")
        normalized = normalized.replace(" thursday next week", " Thursday")
        normalized = normalized.replace(" friday next week", " Friday")
        normalized = normalized.replace(" saturday next week", " Saturday")
        normalized = normalized.replace(" tuesday next week", " Tuesday")
        normalized = normalized.replace(" wednesday next week", " Wednesday")

        normalized = " ".join(normalized.split())
        return normalized

    @staticmethod
    def _normalize_spoken_datetime_terms(text: str) -> str:
        normalized = text
        normalized = normalized.replace("a.m.", "AM").replace("p.m.", "PM")
        normalized = normalized.replace("a.m", "AM").replace("p.m", "PM")
        normalized = normalized.replace(" a m", " AM").replace(" p m", " PM")
        normalized = re.sub(r"\brip\b(?=.*\b(detail|details|appointment|booking)\b)", "repeat", normalized, flags=re.IGNORECASE)
        normalized = normalized.replace(" at 4th AM", " at 4 AM").replace(" at 4th PM", " at 4 PM")
        normalized = normalized.replace(" Monday 4th, AM", " Monday at 4 AM")
        normalized = normalized.replace(" Monday 4th, PM", " Monday at 4 PM")
        normalized = normalized.replace(" Tuesday 4th, AM", " Tuesday at 4 AM")
        normalized = normalized.replace(" Wednesday 4th, AM", " Wednesday at 4 AM")
        normalized = re.sub(r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\s+(\d{1,2})(st|nd|rd|th)?\s*,?\s*(AM|PM)\b", r"\1 at \2 \4", normalized)
        normalized = re.sub(r"\b(\d{1,2})(st|nd|rd|th)\b", r"\1", normalized)
        normalized = re.sub(r"\s+", " ", normalized)
        return normalized.strip()


@dataclass
class _DecodedAudio:
    samples: object
    duration_seconds: float
