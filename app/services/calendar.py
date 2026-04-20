from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime

from app.schemas import CalendarEvent


class CalendarService:
    def __init__(self, database_path: str) -> None:
        self.database_path = database_path

    async def init(self) -> None:
        await asyncio.to_thread(self._init_sync)

    async def book(self, user_id: str, service_name: str, appointment_date: str, notes: str | None = None) -> CalendarEvent:
        normalized_date = self._normalize_date(appointment_date)
        appointment_id = await asyncio.to_thread(self._book_sync, user_id, service_name, normalized_date, notes)
        return CalendarEvent(
            appointment_id=appointment_id,
            user_id=user_id,
            service_name=service_name,
            appointment_date=normalized_date,
            notes=notes,
            status="scheduled",
        )

    async def list_for_user(self, user_id: str) -> list[CalendarEvent]:
        return await asyncio.to_thread(self._list_for_user_sync, user_id)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _init_sync(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS appointments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    service_name TEXT NOT NULL,
                    appointment_date TEXT NOT NULL,
                    notes TEXT,
                    status TEXT NOT NULL DEFAULT 'scheduled',
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            connection.commit()

    def _book_sync(self, user_id: str, service_name: str, appointment_date: str, notes: str | None) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO appointments (user_id, service_name, appointment_date, notes)
                VALUES (?, ?, ?, ?)
                """,
                (user_id, service_name, appointment_date, notes),
            )
            connection.commit()
            return int(cursor.lastrowid)

    def _list_for_user_sync(self, user_id: str) -> list[CalendarEvent]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id AS appointment_id, user_id, service_name, appointment_date, notes, status
                FROM appointments
                WHERE user_id = ?
                ORDER BY appointment_date ASC, id ASC
                """,
                (user_id,),
            ).fetchall()
            return [CalendarEvent.model_validate(dict(row)) for row in rows]

    def _normalize_date(self, value: str) -> str:
        try:
            return datetime.fromisoformat(value).isoformat(sep=" ", timespec="minutes")
        except ValueError:
            return value
