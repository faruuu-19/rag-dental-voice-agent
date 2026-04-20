from __future__ import annotations

import asyncio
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


def create_llm_engine(settings: Settings) -> LlamaCppEngine | None:
    if not settings.llm_model_path:
        return None
    try:
        return LlamaCppEngine(settings)
    except Exception:
        return None
