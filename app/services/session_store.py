from __future__ import annotations

import asyncio
from collections import defaultdict

from app.schemas import ChatTurn


class SessionStore:
    def __init__(self) -> None:
        self._turns: dict[str, list[ChatTurn]] = defaultdict(list)
        self._lock = asyncio.Lock()

    async def append(self, session_id: str, turn: ChatTurn) -> None:
        async with self._lock:
            self._turns[session_id].append(turn)

    async def recent(self, session_id: str, max_turns: int) -> list[ChatTurn]:
        async with self._lock:
            return list(self._turns[session_id][-max_turns:])

    async def count(self, session_id: str) -> int:
        async with self._lock:
            return len(self._turns[session_id])
