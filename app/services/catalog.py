from __future__ import annotations

import asyncio
import re
import sqlite3


# Question words and filler that would otherwise match every row.
_STOPWORDS = {
    "the", "and", "for", "with", "how", "much", "does", "cost", "costs", "price",
    "prices", "what", "who", "why", "when", "where", "are", "you", "your", "can",
    "get", "have", "has", "about", "tell", "need", "want", "would", "like",
    "please", "there", "this", "that", "any", "all", "from", "into", "over",
}


def _terms(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2 and t not in _STOPWORDS}


DEFAULT_SERVICES = [
    ("Dental consultation", "Consultation", 40, 30, "General exam and treatment planning visit."),
    ("Routine cleaning", "Preventive", 55, 45, "Scaling and polishing for healthy teeth and gums."),
    ("Deep cleaning", "Periodontal", 140, 60, "Scaling and root planing for gum disease management."),
    ("Composite filling", "Restorative", 90, 40, "Tooth-colored filling for small to medium cavities."),
    ("Root canal", "Endodontic", 260, 90, "Pulp treatment that preserves the natural tooth."),
    ("Tooth extraction", "Surgical", 120, 45, "Simple extraction for damaged or decayed teeth."),
    ("Wisdom tooth consult", "Surgical", 65, 30, "Assessment visit for wisdom tooth pain or removal planning."),
    ("Dental crown", "Restorative", 420, 75, "Custom crown restoration after fracture or root canal."),
    ("Teeth whitening", "Cosmetic", 180, 60, "In-clinic whitening treatment with shade review."),
    ("Clear aligner consult", "Orthodontic", 85, 40, "Smile alignment consultation and treatment eligibility."),
]


class CatalogService:
    def __init__(self, database_path: str) -> None:
        self.database_path = database_path

    async def init(self) -> None:
        await asyncio.to_thread(self._init_sync)

    async def search(self, query: str, limit: int = 5) -> list[dict[str, str | int | float]]:
        return await asyncio.to_thread(self._search_sync, query, limit)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _init_sync(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS services (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    price_usd REAL NOT NULL,
                    duration_minutes INTEGER NOT NULL,
                    summary TEXT NOT NULL
                )
                """
            )
            row = connection.execute("SELECT COUNT(*) FROM services").fetchone()
            if row and row[0] == 0:
                connection.executemany(
                    """
                    INSERT INTO services (name, category, price_usd, duration_minutes, summary)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    DEFAULT_SERVICES,
                )
            connection.commit()

    def _search_sync(self, query: str, limit: int) -> list[dict[str, str | int | float]]:
        """Rank services by keyword overlap with the query.

        Callers pass whole user sentences ("How much is a root canal?"), so a
        single LIKE over the raw string matches nothing. Scoring token overlap
        in Python keeps that working; the catalog is a handful of rows, so
        reading it in full is cheaper than the round trips a SQL rewrite needs.
        """
        terms = _terms(query)
        with self._connect() as connection:
            rows = [
                dict(row)
                for row in connection.execute(
                    "SELECT name, category, price_usd, duration_minutes, summary FROM services"
                ).fetchall()
            ]

        if not terms:
            return sorted(rows, key=lambda r: r["price_usd"])[:limit]

        lowered = query.lower()
        scored: list[tuple[float, float, dict]] = []
        for row in rows:
            name = str(row["name"]).lower()
            score = 0.0
            if name in lowered:  # whole service name appears verbatim
                score += 10.0
            name_terms = _terms(name)
            score += 3.0 * len(terms & name_terms)
            score += 2.0 * len(terms & _terms(str(row["category"])))
            score += 1.0 * len(terms & _terms(str(row["summary"])))
            if score:
                scored.append((-score, float(row["price_usd"]), row))

        scored.sort(key=lambda item: (item[0], item[1]))
        return [row for _, _, row in scored[:limit]]
