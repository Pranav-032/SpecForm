"""
doc_extractor.sync_worker
~~~~~~~~~~~~~~~~~~~~~~~~~
Fault-tolerant outbox sync worker for flaky/poor network connections.
Uses short connect timeouts + generous read timeouts, exponential backoff with jitter,
and X-Idempotency-Key headers so dropped connections never create duplicate submissions.
"""

from __future__ import annotations

import json
import os
import random
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from .storage import LocalSubmissionStore

DEFAULT_UPSTREAM_SYNC_URL = "http://127.0.0.1:8000/api/v1/mock-upstream"


def get_upstream_sync_url(override_url: Optional[str] = None) -> str:
    if override_url:
        return override_url
    return os.environ.get("UPSTREAM_SYNC_URL", DEFAULT_UPSTREAM_SYNC_URL)


def sync_pending_records(
    store: LocalSubmissionStore,
    upstream_url: Optional[str] = None,
    timeout: Tuple[float, float] = (3.0, 20.0),
    max_backoff_seconds: float = 16.0,
    max_retries: Optional[int] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    post_fn: Callable[..., Any] = requests.post,
) -> Dict[str, Any]:
    """
    Flushes PENDING records from `store` to `upstream_url`.
    Gracefully catches ConnectionError, Timeout, and 5xx HTTP errors—leaving
    records marked PENDING in SQLite without crashing the pipeline.
    """
    target_url = get_upstream_sync_url(upstream_url)
    pending = store.get_pending_submissions()

    synced_ids: List[str] = []
    still_pending_ids: List[str] = []
    errors: Dict[str, str] = {}

    for rec in pending:
        rec_id = rec["id"]
        retry_count = int(rec.get("retry_count") or 0)

        if retry_count > 0 and max_backoff_seconds > 0:
            delay = min(max_backoff_seconds, float(2 ** min(retry_count, 5)) + random.uniform(0.0, 0.5))
            sleep_fn(delay)

        try:
            extracted_obj = json.loads(rec["extracted_json"])
        except Exception:
            extracted_obj = {"raw": rec["extracted_json"]}

        body = {
            "id": rec_id,
            "source_image": rec["source_image"],
            "created_at": rec["created_at"],
            "extracted_json": extracted_obj,
        }
        headers = {
            "Content-Type": "application/json",
            "X-Idempotency-Key": rec_id,
        }

        try:
            resp = post_fn(
                target_url,
                json=body,
                headers=headers,
                timeout=timeout,
            )
            if 200 <= resp.status_code < 300:
                store.mark_synced(rec_id)
                synced_ids.append(rec_id)
            elif resp.status_code >= 500:
                err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                store.record_retry_failure(rec_id, err, max_retries=max_retries)
                still_pending_ids.append(rec_id)
                errors[rec_id] = err
            else:
                err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                store.record_retry_failure(rec_id, err, max_retries=max_retries)
                still_pending_ids.append(rec_id)
                errors[rec_id] = err
        except (requests.ConnectionError, requests.Timeout) as exc:
            err = f"{type(exc).__name__}: {exc}"
            store.record_retry_failure(rec_id, err, max_retries=max_retries)
            still_pending_ids.append(rec_id)
            errors[rec_id] = err
        except requests.RequestException as exc:
            err = f"RequestException: {exc}"
            store.record_retry_failure(rec_id, err, max_retries=max_retries)
            still_pending_ids.append(rec_id)
            errors[rec_id] = err

    return {
        "target_url": target_url,
        "total_pending": len(pending),
        "synced_count": len(synced_ids),
        "pending_count": len(still_pending_ids),
        "synced_ids": synced_ids,
        "still_pending_ids": still_pending_ids,
        "errors": errors,
    }
