from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator

from app.config import Settings


class LlamaCppEngine:
    def __init__(self, settings: Settings) -> None:
        from llama_cpp import Llama

        self.settings = settings
        self.model = Llama(
            model_path=settings.llm_model_path,
            n_ctx=settings.llm_context_size,
            n_threads=settings.llm_threads,
            n_gpu_layers=settings.llm_gpu_layers,
            verbose=False,
        )

    async def complete(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> str:
        return await asyncio.to_thread(self._complete_sync, messages, max_tokens or self.settings.llm_max_tokens)

    def _complete_sync(self, messages: list[dict[str, str]], max_tokens: int) -> str:
        response = self.model.create_chat_completion(
            messages=messages,
            temperature=self.settings.llm_temperature,
            max_tokens=max_tokens,
        )
        message = response["choices"][0]["message"]
        return message.get("content", "").strip()

    async def stream(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        max_tokens = max_tokens or self.settings.llm_max_tokens

        def runner() -> None:
            try:
                stream = self.model.create_chat_completion(
                    messages=messages,
                    temperature=self.settings.llm_temperature,
                    max_tokens=max_tokens,
                    stream=True,
                )
                for chunk in stream:
                    token = chunk["choices"][0].get("delta", {}).get("content")
                    if token:
                        loop.call_soon_threadsafe(queue.put_nowait, token)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        thread = threading.Thread(target=runner, daemon=True)
        thread.start()

        while True:
            token = await queue.get()
            if token is None:
                break
            yield token


class OllamaEngine:
    """Local generation through the Ollama HTTP API (no API key, no quota)."""

    def __init__(self, settings: Settings) -> None:
        import httpx

        self.settings = settings
        self.model_name = settings.ollama_model
        self.base_url = settings.ollama_base_url.rstrip("/")
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=settings.ollama_timeout_seconds)

    def _payload(self, messages: list[dict[str, str]], max_tokens: int | None, stream: bool) -> dict:
        return {
            "model": self.model_name,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": self.settings.llm_temperature,
                "num_predict": max_tokens or self.settings.llm_max_tokens,
                "num_ctx": self.settings.llm_context_size,
            },
        }

    async def complete(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> str:
        response = await self._client.post("/api/chat", json=self._payload(messages, max_tokens, False))
        response.raise_for_status()
        return (response.json().get("message", {}).get("content") or "").strip()

    async def stream(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> AsyncIterator[str]:
        async with self._client.stream("POST", "/api/chat", json=self._payload(messages, max_tokens, True)) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                chunk = json.loads(line)
                if chunk.get("error"):
                    raise RuntimeError(chunk["error"])
                token = chunk.get("message", {}).get("content")
                if token:
                    yield token
                if chunk.get("done"):
                    break


class GroqEngine:
    """Hosted generation through Groq's OpenAI-compatible chat endpoint."""

    def __init__(self, settings: Settings) -> None:
        import httpx

        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is required when LLM_PROVIDER=groq")

        self.settings = settings
        self.model_name = settings.groq_model
        self.base_url = settings.groq_base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=settings.groq_timeout_seconds,
            headers={"Authorization": f"Bearer {settings.groq_api_key}"},
        )

    def _payload(self, messages: list[dict[str, str]], max_tokens: int | None, stream: bool) -> dict:
        return {
            "model": self.model_name,
            "messages": messages,
            "stream": stream,
            "temperature": self.settings.llm_temperature,
            "max_completion_tokens": max_tokens or self.settings.llm_max_tokens,
        }

    async def complete(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> str:
        response = await self._client.post(
            "/chat/completions",
            json=self._payload(messages, max_tokens, False),
        )
        response.raise_for_status()
        return (response.json()["choices"][0]["message"].get("content") or "").strip()

    async def stream(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> AsyncIterator[str]:
        async with self._client.stream(
            "POST",
            "/chat/completions",
            json=self._payload(messages, max_tokens, True),
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                line = line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line.removeprefix("data:").strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                token = chunk.get("choices", [{}])[0].get("delta", {}).get("content")
                if token:
                    yield token


class GeminiEngine:
    def __init__(self, settings: Settings) -> None:
        from google import genai

        self.settings = settings
        self.client = genai.Client(api_key=settings.gemini_api_key)
        self.model_name = settings.gemini_model

    def _split(self, messages: list[dict[str, str]]) -> tuple[str, list[dict]]:
        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages
            if m["role"] != "system"
        ]
        return "\n\n".join(system_parts), contents

    def _config(self, system_instruction: str, max_tokens: int | None):
        from google.genai import types

        # Gemini 3.x counts reasoning tokens against max_output_tokens, so an
        # unbounded thinking budget silently truncates the visible answer.
        thinking = None
        level = (self.settings.gemini_thinking_level or "").upper()
        if level and level != "DEFAULT":
            thinking = types.ThinkingConfig(thinking_level=level)

        return types.GenerateContentConfig(
            system_instruction=system_instruction or None,
            temperature=self.settings.llm_temperature,
            max_output_tokens=max_tokens or self.settings.llm_max_tokens,
            thinking_config=thinking,
        )

    async def complete(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> str:
        system_instruction, contents = self._split(messages)
        response = await self.client.aio.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=self._config(system_instruction, max_tokens),
        )
        return (response.text or "").strip()

    async def stream(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> AsyncIterator[str]:
        system_instruction, contents = self._split(messages)
        stream = await self.client.aio.models.generate_content_stream(
            model=self.model_name,
            contents=contents,
            config=self._config(system_instruction, max_tokens),
        )
        async for chunk in stream:
            if chunk.text:
                yield chunk.text


def _ollama_reachable(settings: Settings) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=2) as response:
            return response.status == 200
    except Exception:
        return False


def create_llm_engine(settings: Settings) -> "OllamaEngine | GroqEngine | GeminiEngine | LlamaCppEngine | None":
    """Pick a generation backend. LLM_PROVIDER pins one; 'auto' prefers local."""
    provider = (settings.llm_provider or "auto").strip().lower()

    if provider in {"ollama", "auto"}:
        if provider == "ollama" or _ollama_reachable(settings):
            try:
                return OllamaEngine(settings)
            except Exception:
                if provider == "ollama":
                    raise

    if provider in {"groq", "auto"} and settings.groq_api_key:
        try:
            return GroqEngine(settings)
        except Exception:
            if provider == "groq":
                raise

    if provider in {"gemini", "auto"} and settings.gemini_api_key:
        try:
            return GeminiEngine(settings)
        except Exception:
            pass

    if provider in {"llamacpp", "auto"} and settings.llm_model_path:
        try:
            return LlamaCppEngine(settings)
        except Exception:
            pass

    return None
