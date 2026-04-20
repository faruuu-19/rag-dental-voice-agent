from __future__ import annotations

import asyncio
import sqlite3

from assistant_ext.schemas import CustomerProfile


class CRMService:
    def __init__(self, database_path: str) -> None:
        self.database_path = database_path

    async def init(self) -> None:
        await asyncio.to_thread(self._init_sync)

    async def get_customer(self, user_id: str) -> CustomerProfile | None:
        return await asyncio.to_thread(self._get_customer_sync, user_id)

    async def upsert_customer(
        self,
        user_id: str,
        full_name: str | None = None,
        email: str | None = None,
        phone: str | None = None,
        preferred_time: str | None = None,
        notes: str | None = None,
    ) -> CustomerProfile:
        current = await self.get_customer(user_id)
        payload = {
            "full_name": full_name if full_name is not None else (current.full_name if current else None),
            "email": email if email is not None else (current.email if current else None),
            "phone": phone if phone is not None else (current.phone if current else None),
            "preferred_time": preferred_time if preferred_time is not None else (current.preferred_time if current else None),
            "notes": notes if notes is not None else (current.notes if current else None),
        }
        await asyncio.to_thread(self._upsert_sync, user_id, payload)
        profile = await self.get_customer(user_id)
        assert profile is not None
        return profile

    async def append_note(self, user_id: str, note: str) -> CustomerProfile:
        current = await self.get_customer(user_id)
        combined = note if current is None or not current.notes else f"{current.notes}\n- {note}"
        return await self.upsert_customer(user_id=user_id, notes=combined)

    async def log_interaction(self, user_id: str, role: str, message: str) -> None:
        await asyncio.to_thread(self._log_interaction_sync, user_id, role, message)

    async def recent_interactions(self, user_id: str, limit: int = 5) -> list[dict[str, str]]:
        return await asyncio.to_thread(self._recent_interactions_sync, user_id, limit)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _init_sync(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS customers (
                    user_id TEXT PRIMARY KEY,
                    full_name TEXT,
                    email TEXT,
                    phone TEXT,
                    preferred_time TEXT,
                    notes TEXT,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    message TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            connection.commit()

    def _get_customer_sync(self, user_id: str) -> CustomerProfile | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT user_id, full_name, email, phone, preferred_time, notes, updated_at
                FROM customers
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()
            if row is None:
                return None
            return CustomerProfile.model_validate(dict(row))

    def _upsert_sync(self, user_id: str, payload: dict[str, str | None]) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO customers (user_id, full_name, email, phone, preferred_time, notes, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(user_id) DO UPDATE SET
                    full_name = excluded.full_name,
                    email = excluded.email,
                    phone = excluded.phone,
                    preferred_time = excluded.preferred_time,
                    notes = excluded.notes,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    user_id,
                    payload["full_name"],
                    payload["email"],
                    payload["phone"],
                    payload["preferred_time"],
                    payload["notes"],
                ),
            )
            connection.commit()

    def _log_interaction_sync(self, user_id: str, role: str, message: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO interactions (user_id, role, message) VALUES (?, ?, ?)",
                (user_id, role, message),
            )
            connection.commit()

    def _recent_interactions_sync(self, user_id: str, limit: int) -> list[dict[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT role, message, created_at
                FROM interactions
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
            return [dict(row) for row in rows]
