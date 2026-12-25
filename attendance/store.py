"""SQLite storage. Holds names, face embeddings and attendance; never photos."""

import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

_SCHEMA = """
CREATE TABLE IF NOT EXISTS people (
    name TEXT PRIMARY KEY,
    embedding BLOB NOT NULL,
    consent_at TEXT NOT NULL,
    expires_on TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attendance (
    name TEXT NOT NULL REFERENCES people(name) ON DELETE CASCADE,
    day TEXT NOT NULL,
    time TEXT NOT NULL,
    PRIMARY KEY (name, day)
);
"""


class Store:
    def __init__(self, path: Path) -> None:
        self._path = path
        with closing(self._connect()) as db, db:
            db.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self._path)
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA secure_delete = ON")  # overwrite deleted face data on disk
        return db

    def add(self, name: str, embedding: np.ndarray, now: datetime, keep_days: int) -> None:
        expires_on = (now.date() + timedelta(days=keep_days)).isoformat()
        row = (name, embedding.astype("<f4").tobytes(), now.isoformat("T", "seconds"), expires_on)
        with closing(self._connect()) as db, db:
            db.execute("INSERT INTO people VALUES (?, ?, ?, ?)", row)

    def templates(self) -> dict[str, np.ndarray]:
        with closing(self._connect()) as db:
            rows = db.execute("SELECT name, embedding FROM people").fetchall()
        return {name: np.frombuffer(blob, dtype="<f4") for name, blob in rows}

    def people(self) -> list[tuple[str, str, str]]:
        with closing(self._connect()) as db:
            return db.execute(
                "SELECT name, consent_at, expires_on FROM people ORDER BY name"
            ).fetchall()

    def mark(self, name: str, now: datetime) -> bool:
        """Record attendance once per day. False when already marked today."""
        row = (name, now.date().isoformat(), now.strftime("%H:%M:%S"))
        with closing(self._connect()) as db, db:
            return db.execute(
                "INSERT INTO attendance VALUES (?, ?, ?) ON CONFLICT DO NOTHING", row
            ).rowcount == 1

    def attendance(self, day: date) -> list[tuple[str, str]]:
        with closing(self._connect()) as db:
            return db.execute(
                "SELECT name, time FROM attendance WHERE day = ? ORDER BY time",
                (day.isoformat(),),
            ).fetchall()

    def delete(self, name: str) -> bool:
        """Erase a person's face data and attendance history."""
        with closing(self._connect()) as db, db:
            return db.execute("DELETE FROM people WHERE name = ?", (name,)).rowcount == 1

    def purge_expired(self, today: date) -> int:
        with closing(self._connect()) as db, db:
            return db.execute(
                "DELETE FROM people WHERE expires_on < ?", (today.isoformat(),)
            ).rowcount
