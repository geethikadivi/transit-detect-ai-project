"""Local SQLite persistence and query helpers for Transit Detect AI (Phase 6)."""

from __future__ import annotations

import contextlib
import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import logging
from pathlib import Path
import sqlite3
from typing import Iterator

from src.validator import normalize_plate_text

logger = logging.getLogger(__name__)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    registration_number TEXT NOT NULL,
    raw_text TEXT NOT NULL DEFAULT '',
    detected_date TEXT NOT NULL,
    detected_time TEXT NOT NULL,
    detected_at TEXT NOT NULL,
    source TEXT NOT NULL,
    bus_confidence REAL,
    plate_confidence REAL,
    ocr_confidence REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'confirmed'
);
CREATE INDEX IF NOT EXISTS idx_detections_reg ON detections (registration_number);
CREATE INDEX IF NOT EXISTS idx_detections_date ON detections (detected_date);
"""


class DatabaseError(RuntimeError):
    """Raised when SQLite storage or query operations fail."""


@dataclass(frozen=True)
class DetectionRecord:
    """Single persisted bus registration detection event."""

    id: int
    registration_number: str
    raw_text: str
    detected_date: str
    detected_time: str
    detected_at: str
    source: str
    bus_confidence: float | None
    plate_confidence: float | None
    ocr_confidence: float
    status: str


def _escape_like(term: str) -> str:
    """Escape SQLite LIKE wildcards so user search terms match literally."""
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _row_to_record(row: sqlite3.Row) -> DetectionRecord:
    """Convert a SQLite row into an immutable ``DetectionRecord``."""
    return DetectionRecord(
        id=int(row["id"]),
        registration_number=str(row["registration_number"]),
        raw_text=str(row["raw_text"]),
        detected_date=str(row["detected_date"]),
        detected_time=str(row["detected_time"]),
        detected_at=str(row["detected_at"]),
        source=str(row["source"]),
        bus_confidence=(
            float(row["bus_confidence"]) if row["bus_confidence"] is not None else None
        ),
        plate_confidence=(
            float(row["plate_confidence"])
            if row["plate_confidence"] is not None
            else None
        ),
        ocr_confidence=float(row["ocr_confidence"]),
        status=str(row["status"]),
    )


class DetectionDatabase:
    """Parameterized SQLite repository for validated bus registration detections."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection, manage transaction, and close reliably."""
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), timeout=10.0)
            conn.row_factory = sqlite3.Row
        except sqlite3.Error as exc:
            raise DatabaseError(
                f"Failed to open SQLite database at {self.db_path}: {exc}"
            ) from exc

        try:
            with conn:
                yield conn
        except sqlite3.Error as exc:
            raise DatabaseError(f"SQLite operation failed: {exc}") from exc
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create the detections table and indexes if they do not exist."""
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def record_detection(
        self,
        registration_number: str,
        source: str,
        ocr_confidence: float,
        bus_confidence: float | None = None,
        plate_confidence: float | None = None,
        raw_text: str = "",
        detected_at: datetime | None = None,
        cooldown_seconds: float = 0.0,
        status: str = "confirmed",
    ) -> int | None:
        """Insert a validated bus registration event unless suppressed by cooldown.

        Returns the newly inserted row ID, or ``None`` if suppressed as a duplicate.
        """
        normalized = normalize_plate_text(registration_number)
        if not normalized:
            raise ValueError("registration_number must not be empty.")
        if not 0.0 <= ocr_confidence <= 1.0:
            raise ValueError("ocr_confidence must be between 0.0 and 1.0.")
        if cooldown_seconds < 0.0:
            raise ValueError("cooldown_seconds must be non-negative.")

        ts = (detected_at or datetime.now()).replace(microsecond=0)
        date_str = ts.strftime("%Y-%m-%d")
        time_str = ts.strftime("%H:%M:%S")
        ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")

        self.initialize()
        with self._connect() as conn:
            if cooldown_seconds > 0.0:
                row = conn.execute(
                    """
                    SELECT detected_at FROM detections
                    WHERE registration_number = ?
                    ORDER BY detected_at DESC, id DESC
                    LIMIT 1
                    """,
                    (normalized,),
                ).fetchone()
                if row is not None:
                    last_dt = datetime.strptime(str(row["detected_at"]), "%Y-%m-%d %H:%M:%S")
                    if abs((ts - last_dt).total_seconds()) < cooldown_seconds:
                        logger.debug(
                            "Skipped duplicate DB insert for %s within %.1fs cooldown.",
                            normalized,
                            cooldown_seconds,
                        )
                        return None

            cursor = conn.execute(
                """
                INSERT INTO detections (
                    registration_number,
                    raw_text,
                    detected_date,
                    detected_time,
                    detected_at,
                    source,
                    bus_confidence,
                    plate_confidence,
                    ocr_confidence,
                    status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    normalized,
                    raw_text.strip(),
                    date_str,
                    time_str,
                    ts_str,
                    str(source),
                    float(bus_confidence) if bus_confidence is not None else None,
                    float(plate_confidence) if plate_confidence is not None else None,
                    float(ocr_confidence),
                    status,
                ),
            )
            return int(cursor.lastrowid) if cursor.lastrowid is not None else None

    def get_detection(self, record_id: int) -> DetectionRecord | None:
        """Retrieve a single detection record by primary key ID."""
        self.initialize()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM detections WHERE id = ?",
                (int(record_id),),
            ).fetchone()
        return _row_to_record(row) if row is not None else None

    @staticmethod
    def _build_where_clause(
        search_query: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        source: str | None = None,
    ) -> tuple[str, list[object]]:
        clauses: list[str] = []
        params: list[object] = []

        if search_query and search_query.strip():
            cleaned = normalize_plate_text(search_query) or search_query.strip().upper()
            clauses.append("registration_number LIKE ? ESCAPE '\\'")
            params.append(f"%{_escape_like(cleaned)}%")

        if start_date and start_date.strip():
            clauses.append("detected_date >= ?")
            params.append(start_date.strip())

        if end_date and end_date.strip():
            clauses.append("detected_date <= ?")
            params.append(end_date.strip())

        if source and source.strip():
            clauses.append("source LIKE ? ESCAPE '\\'")
            params.append(f"%{_escape_like(source.strip())}%")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where_sql, params

    def list_detections(
        self,
        search_query: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        source: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[DetectionRecord]:
        """Search and filter detection history, ordered newest first."""
        if limit < 1:
            raise ValueError("limit must be at least 1.")
        if offset < 0:
            raise ValueError("offset must be non-negative.")

        self.initialize()
        where_sql, params = self._build_where_clause(
            search_query=search_query,
            start_date=start_date,
            end_date=end_date,
            source=source,
        )
        sql = (
            f"SELECT * FROM detections {where_sql} "
            "ORDER BY detected_at DESC, id DESC LIMIT ? OFFSET ?"
        )
        params.extend([int(limit), int(offset)])

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_record(row) for row in rows]

    def count_detections(
        self,
        search_query: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        source: str | None = None,
    ) -> int:
        """Count detection records matching the optional filter criteria."""
        self.initialize()
        where_sql, params = self._build_where_clause(
            search_query=search_query,
            start_date=start_date,
            end_date=end_date,
            source=source,
        )
        sql = f"SELECT COUNT(*) AS cnt FROM detections {where_sql}"
        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def delete_detection(self, record_id: int) -> bool:
        """Delete a single detection record by ID; returns True if a row was removed."""
        self.initialize()
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM detections WHERE id = ?",
                (int(record_id),),
            )
            return cursor.rowcount > 0

    def delete_older_than(
        self,
        days: int,
        reference_date: date | None = None,
    ) -> int:
        """Delete records older than ``days`` days for local data retention."""
        if days < 0:
            raise ValueError("days must be non-negative.")

        cutoff = (reference_date or date.today()) - timedelta(days=days)
        cutoff_str = cutoff.strftime("%Y-%m-%d")
        self.initialize()
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM detections WHERE detected_date < ?",
                (cutoff_str,),
            )
            return int(cursor.rowcount)

    def clear_all(self) -> int:
        """Delete all detection records and return the number of removed rows."""
        self.initialize()
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM detections")
            return int(cursor.rowcount)

    def export_csv(
        self,
        output_path: Path | str,
        search_query: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        source: str | None = None,
        limit: int = 10000,
    ) -> int:
        """Export matching detection history rows to a CSV file and return row count."""
        records = self.list_detections(
            search_query=search_query,
            start_date=start_date,
            end_date=end_date,
            source=source,
            limit=limit,
        )
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "id",
                    "registration_number",
                    "raw_text",
                    "detected_date",
                    "detected_time",
                    "detected_at",
                    "source",
                    "bus_confidence",
                    "plate_confidence",
                    "ocr_confidence",
                    "status",
                ]
            )
            for rec in records:
                writer.writerow(
                    [
                        rec.id,
                        rec.registration_number,
                        rec.raw_text,
                        rec.detected_date,
                        rec.detected_time,
                        rec.detected_at,
                        rec.source,
                        f"{rec.bus_confidence:.4f}" if rec.bus_confidence is not None else "",
                        f"{rec.plate_confidence:.4f}" if rec.plate_confidence is not None else "",
                        f"{rec.ocr_confidence:.4f}",
                        rec.status,
                    ]
                )
        return len(records)
