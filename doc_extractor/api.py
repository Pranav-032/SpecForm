"""
doc_extractor.api
~~~~~~~~~~~~~~~~~
Local offline-first FastAPI endpoints for SpecForm:
  - POST /api/v1/forms/extract-and-store  -> auto-detects or extracts template, saves to SQLite WAL
  - POST /api/v1/forms/sync               -> flushes PENDING records to UPSTREAM_SYNC_URL
  - POST /api/v1/mock-upstream            -> idempotent local receiver for offline/sync testing
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from . import FormExtractionEngine
from .storage import LocalSubmissionStore
from .sync_worker import sync_pending_records

_MOCK_UPSTREAM_RECEIVED: Dict[str, Dict[str, Any]] = {}
_SHARED_STORE: Optional[LocalSubmissionStore] = None
_SHARED_ENGINE: Optional[FormExtractionEngine] = None


def get_shared_store() -> LocalSubmissionStore:
    global _SHARED_STORE
    if _SHARED_STORE is None:
        _SHARED_STORE = LocalSubmissionStore()
    return _SHARED_STORE


def get_shared_engine() -> FormExtractionEngine:
    global _SHARED_ENGINE
    if _SHARED_ENGINE is None:
        _SHARED_ENGINE = FormExtractionEngine()
    return _SHARED_ENGINE


def extract_and_store_payload(
    payload: Dict[str, Any],
    store: Optional[LocalSubmissionStore] = None,
    engine: Optional[FormExtractionEngine] = None,
) -> Dict[str, Any]:
    """Core handler used by FastAPI and offline callers: extracts & persists immediately."""
    active_store = store or get_shared_store()
    active_engine = engine or get_shared_engine()

    if payload.get("mode") == "auto" and payload.get("image_path") and not payload.get("pages"):
        result = active_engine.extract_auto(
            payload["image_path"],
            document_id=str(payload.get("document_id", "auto_form")),
            output_snippet_dir=payload.get("output_snippet_dir"),
        )
    else:
        result = active_engine.extract(payload)

    result_dict = result.to_dict()
    source_image = (
        result_dict["pages"][0]["image_path"]
        if result_dict.get("pages")
        else str(payload.get("image_path", "unknown"))
    )
    record_id = active_store.save_submission(
        source_image=source_image,
        extracted_data=result_dict,
    )
    return {
        "record_id": record_id,
        "sync_status": "PENDING",
        "extracted": result_dict,
    }


try:
    from fastapi import FastAPI, Header, HTTPException, status
    from fastapi.responses import JSONResponse

    app = FastAPI(title="SpecForm Offline English Form API", version="3.0.0")

    @app.post("/api/v1/forms/extract-and-store", status_code=status.HTTP_202_ACCEPTED)
    def api_extract_and_store(payload: Dict[str, Any]) -> JSONResponse:
        try:
            out = extract_and_store_payload(payload)
            return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=out)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/forms/sync")
    def api_sync(upstream_url: Optional[str] = None) -> Dict[str, Any]:
        return sync_pending_records(get_shared_store(), upstream_url=upstream_url)

    @app.post("/api/v1/mock-upstream")
    def api_mock_upstream(
        body: Dict[str, Any],
        x_idempotency_key: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        key = x_idempotency_key or str(body.get("id", ""))
        if key not in _MOCK_UPSTREAM_RECEIVED:
            _MOCK_UPSTREAM_RECEIVED[key] = body
        return {"status": "accepted", "idempotency_key": key, "deduplicated": True}

except ImportError:
    app = None
