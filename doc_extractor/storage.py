"""
doc_extractor.storage
~~~~~~~~~~~~~~~~~~~~~
Offline-first SQLite WAL storage for SpecForm extracted form records.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "specform_records.db"


class LocalSubmissionStore:
    """Thread-safe SQLite WAL store for offline-first English form submissions."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS form_submissions (
                        id TEXT PRIMARY KEY,
                        source_image TEXT NOT NULL,
                        extracted_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        sync_status TEXT NOT NULL DEFAULT 'PENDING',
                        retry_count INTEGER NOT NULL DEFAULT 0,
                        last_error TEXT
                    );
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_form_submissions_status ON form_submissions(sync_status);"
                )
                conn.commit()

    def save_submission(
        self,
        source_image: str,
        extracted_data: Dict[str, Any],
        record_id: Optional[str] = None,
    ) -> str:
        """Commits an extracted payload to SQLite immediately with sync_status='PENDING'."""
        rec_id = record_id or str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        payload_str = json.dumps(extracted_data, ensure_ascii=False)

        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO form_submissions (
                        id, source_image, extracted_json, created_at, sync_status, retry_count, last_error
                    ) VALUES (?, ?, ?, ?, 'PENDING', 0, NULL)
                    ON CONFLICT(id) DO UPDATE SET
                        source_image = excluded.source_image,
                        extracted_json = excluded.extracted_json,
                        sync_status = 'PENDING',
                        last_error = NULL;
                    """,
                    (rec_id, str(source_image), payload_str, created_at),
                )
                conn.commit()
        return rec_id

    def get_submission(self, record_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM form_submissions WHERE id = ?",
                    (record_id,),
                ).fetchone()
                return dict(row) if row is not None else None

    def get_pending_submissions(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT * FROM form_submissions
                    WHERE sync_status = 'PENDING'
                    ORDER BY created_at ASC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
                return [dict(r) for r in rows]

    def list_submissions(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id, source_image, created_at, sync_status, retry_count, last_error
                    FROM form_submissions
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
                return [dict(r) for r in rows]

    def update_submission(self, record_id: str, extracted_data: Dict[str, Any]) -> bool:
        """Updates extracted_json after manual user edits and resets sync_status to PENDING."""
        payload_str = json.dumps(extracted_data, ensure_ascii=False)
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    UPDATE form_submissions
                    SET extracted_json = ?, sync_status = 'PENDING', last_error = NULL
                    WHERE id = ?
                    """,
                    (payload_str, record_id),
                )
                conn.commit()
                return cur.rowcount > 0

    def mark_synced(self, record_id: str) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE form_submissions
                    SET sync_status = 'SYNCED', last_error = NULL
                    WHERE id = ?
                    """,
                    (record_id,),
                )
                conn.commit()

    def record_retry_failure(
        self,
        record_id: str,
        error_message: str,
        max_retries: Optional[int] = None,
    ) -> str:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT retry_count FROM form_submissions WHERE id = ?",
                    (record_id,),
                ).fetchone()
                new_retry = (int(row["retry_count"]) + 1) if row else 1
                new_status = (
                    "FAILED"
                    if (max_retries is not None and new_retry >= max_retries)
                    else "PENDING"
                )
                conn.execute(
                    """
                    UPDATE form_submissions
                    SET retry_count = ?, sync_status = ?, last_error = ?
                    WHERE id = ?
                    """,
                    (new_retry, new_status, str(error_message)[:500], record_id),
                )
                conn.commit()
                return new_status
