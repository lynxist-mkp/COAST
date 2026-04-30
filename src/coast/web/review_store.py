from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_REVIEW_STATUS = "待审查"
REVIEW_STATUS_OPTIONS = ("待审查", "已审查", "待复查")


@dataclass(frozen=True)
class ReviewRecord:
    run_path: str
    sample_key: str
    review_status: str = DEFAULT_REVIEW_STATUS
    tags: list[str] | None = None
    note: str = ""
    bookmarked: bool = False
    queued_for_review: bool = False
    updated_at: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "tags", list(self.tags or []))


class SQLiteReviewStore:
    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS review_records (
                    run_path TEXT NOT NULL,
                    sample_key TEXT NOT NULL,
                    review_status TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    note TEXT NOT NULL,
                    bookmarked INTEGER NOT NULL,
                    queued_for_review INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (run_path, sample_key)
                )
                """
            )

    def _default_record(self, run_path: str, sample_key: str) -> ReviewRecord:
        return ReviewRecord(
            run_path=run_path,
            sample_key=sample_key,
            review_status=DEFAULT_REVIEW_STATUS,
            tags=[],
            note="",
            bookmarked=False,
            queued_for_review=False,
            updated_at="",
        )

    def get(self, run_path: str, sample_key: str) -> ReviewRecord:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT run_path, sample_key, review_status, tags_json, note,
                       bookmarked, queued_for_review, updated_at
                FROM review_records
                WHERE run_path = ? AND sample_key = ?
                """,
                (run_path, sample_key),
            ).fetchone()
        if row is None:
            return self._default_record(run_path, sample_key)
        return ReviewRecord(
            run_path=str(row["run_path"]),
            sample_key=str(row["sample_key"]),
            review_status=str(row["review_status"] or DEFAULT_REVIEW_STATUS),
            tags=list(json.loads(row["tags_json"] or "[]")),
            note=str(row["note"] or ""),
            bookmarked=bool(row["bookmarked"]),
            queued_for_review=bool(row["queued_for_review"]),
            updated_at=str(row["updated_at"] or ""),
        )

    def list_records(self) -> list[ReviewRecord]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT run_path, sample_key, review_status, tags_json, note,
                       bookmarked, queued_for_review, updated_at
                FROM review_records
                ORDER BY updated_at DESC, run_path, sample_key
                """
            ).fetchall()
        return [
            ReviewRecord(
                run_path=str(row["run_path"]),
                sample_key=str(row["sample_key"]),
                review_status=str(row["review_status"] or DEFAULT_REVIEW_STATUS),
                tags=list(json.loads(row["tags_json"] or "[]")),
                note=str(row["note"] or ""),
                bookmarked=bool(row["bookmarked"]),
                queued_for_review=bool(row["queued_for_review"]),
                updated_at=str(row["updated_at"] or ""),
            )
            for row in rows
        ]

    def record_map(self) -> dict[tuple[str, str], ReviewRecord]:
        return {(record.run_path, record.sample_key): record for record in self.list_records()}

    def quick_update(
        self,
        *,
        run_path: str,
        sample_key: str,
        review_status: str,
        bookmarked: bool,
        queued_for_review: bool,
    ) -> ReviewRecord:
        current = self.get(run_path, sample_key)
        return self.upsert(
            run_path=run_path,
            sample_key=sample_key,
            review_status=review_status,
            tags=current.tags or [],
            note=current.note,
            bookmarked=bookmarked,
            queued_for_review=queued_for_review,
        )

    def upsert(
        self,
        *,
        run_path: str,
        sample_key: str,
        review_status: str,
        tags: list[str],
        note: str,
        bookmarked: bool,
        queued_for_review: bool,
    ) -> ReviewRecord:
        normalized_status = review_status if review_status in REVIEW_STATUS_OPTIONS else DEFAULT_REVIEW_STATUS
        normalized_tags = [tag for tag in (item.strip() for item in tags) if tag]
        updated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO review_records (
                    run_path, sample_key, review_status, tags_json, note,
                    bookmarked, queued_for_review, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_path, sample_key) DO UPDATE SET
                    review_status = excluded.review_status,
                    tags_json = excluded.tags_json,
                    note = excluded.note,
                    bookmarked = excluded.bookmarked,
                    queued_for_review = excluded.queued_for_review,
                    updated_at = excluded.updated_at
                """,
                (
                    run_path,
                    sample_key,
                    normalized_status,
                    json.dumps(normalized_tags, ensure_ascii=False),
                    note,
                    int(bookmarked),
                    int(queued_for_review),
                    updated_at,
                ),
            )
        return self.get(run_path, sample_key)


__all__ = [
    "DEFAULT_REVIEW_STATUS",
    "REVIEW_STATUS_OPTIONS",
    "ReviewRecord",
    "SQLiteReviewStore",
]
