"""
doc_extractor.web_app
~~~~~~~~~~~~~~~~~~~~~
Zero-dependency offline local web server for SpecForm:
  - Serves the interactive Upload / Scan / Bounding-Box Overlay / Editable KV UI (`doc_extractor/static/index.html`)
  - POST /api/v1/forms/extract-and-store  -> decodes uploaded/scanned image, runs auto-detect or template pipeline
  - PUT  /api/v1/forms/records/<id>       -> persists manually edited keys/values back to SQLite WAL
  - GET  /api/v1/crop                     -> serves cropped region snippet PNGs
  - POST /api/v1/forms/sync               -> flushes PENDING records to UPSTREAM_SYNC_URL
  - POST /api/v1/mock-upstream            -> local idempotent mock receiver
"""

from __future__ import annotations

import os

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("DISABLE_TQDM", "1")

import argparse
import base64
import json
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import parse_qs, urlparse

from . import (
    ExtractionPayload,
    FieldConfig,
    FormExtractionEngine,
    PagePayload,
    parse_asynapse_boxes,
)
from .storage import LocalSubmissionStore
from .sync_worker import sync_pending_records

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_HTML = Path(__file__).resolve().parent / "static" / "index.html"
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"

_STORE = LocalSubmissionStore()
_ENGINE: FormExtractionEngine | None = None
_MOCK_UPSTREAM: Dict[str, Any] = {}


def get_engine() -> FormExtractionEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = FormExtractionEngine()
    return _ENGINE


def get_preset_fields(preset: str) -> List[FieldConfig]:
    if preset == "form6_page2":
        return [
            FieldConfig(field_id="cb_indian_passport", expected_type="checkbox", lang="english", region_type="checkbox", bbox=[0.748, 0.094, 0.794, 0.120]),
            FieldConfig(field_id="family_member_name", expected_type="person_name", lang="english", bbox=[0.223, 0.338, 0.495, 0.360]),
            FieldConfig(field_id="family_relationship", expected_type="english_text", lang="english", bbox=[0.760, 0.338, 0.845, 0.360]),
            FieldConfig(field_id="family_epic_no", expected_type="alphanumeric", lang="english", bbox=[0.224, 0.365, 0.370, 0.387]),
            FieldConfig(field_id="birth_village_town", expected_type="english_text", lang="english", bbox=[0.530, 0.442, 0.605, 0.463]),
            FieldConfig(field_id="birth_district", expected_type="english_text", lang="english", bbox=[0.142, 0.462, 0.215, 0.482]),
            FieldConfig(field_id="birth_state", expected_type="english_text", lang="english", bbox=[0.598, 0.462, 0.735, 0.483]),
            FieldConfig(field_id="declaration_date", expected_type="date", lang="digits", bbox=[0.077, 0.654, 0.192, 0.674]),
            FieldConfig(field_id="declaration_place", expected_type="english_text", lang="english", bbox=[0.084, 0.673, 0.160, 0.692]),
        ]
    if preset == "form6_page1_test2":
        return [
            FieldConfig(field_id="assembly_constituency_no", expected_type="digits", lang="digits", bbox=[0.498, 0.135, 0.548, 0.154]),
            FieldConfig(field_id="assembly_constituency_name", expected_type="english_text", lang="english", bbox=[0.658, 0.135, 0.772, 0.154]),
            FieldConfig(field_id="name_english_first_middle", expected_type="person_name", lang="english", bbox=[0.395, 0.358, 0.782, 0.382], is_combed=True),
            FieldConfig(field_id="name_english_surname", expected_type="person_name", lang="english", bbox=[0.182, 0.398, 0.440, 0.421], is_combed=True),
            FieldConfig(field_id="cb_father", expected_type="checkbox", lang="english", region_type="checkbox", bbox=[0.042, 0.454, 0.090, 0.476]),
            FieldConfig(field_id="relative_name_english", expected_type="person_name", lang="english", bbox=[0.044, 0.542, 0.790, 0.565], is_combed=True),
            FieldConfig(field_id="mobile_no_grid", expected_type="phone", lang="digits", bbox=[0.494, 0.577, 0.820, 0.599], is_combed=True),
            FieldConfig(field_id="email_id", expected_type="email", lang="english", bbox=[0.406, 0.610, 0.705, 0.633]),
            FieldConfig(field_id="cb_male", expected_type="checkbox", lang="english", region_type="checkbox", bbox=[0.203, 0.715, 0.248, 0.736]),
            FieldConfig(field_id="dob_dd_mm_yyyy_grid", expected_type="date", lang="digits", bbox=[0.272, 0.737, 0.592, 0.759], is_combed=True),
            FieldConfig(field_id="address_house_no", expected_type="house_no", lang="english", bbox=[0.142, 0.887, 0.380, 0.910]),
            FieldConfig(field_id="address_pincode", expected_type="pincode", lang="digits", bbox=[0.258, 0.926, 0.345, 0.946]),
            FieldConfig(field_id="address_district", expected_type="english_text", lang="english", bbox=[0.238, 0.945, 0.315, 0.964]),
            FieldConfig(field_id="address_state", expected_type="english_text", lang="english", bbox=[0.638, 0.945, 0.770, 0.965]),
        ]
    boxes_json = PROJECT_ROOT / "ASYNAPSE2.0" / "bounding_boxes" / "eci_form_6" / "page_1" / "boxes.json"
    return parse_asynapse_boxes(boxes_json)


class SpecFormRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status_code: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw else {}

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html = STATIC_HTML.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/v1/forms/records":
            self._send_json(200, _STORE.list_submissions())
            return

        if parsed.path == "/api/v1/crop":
            qs = parse_qs(parsed.query)
            crop_str = (qs.get("path") or [""])[0]
            crop_path = Path(crop_str).resolve() if crop_str else None
            snippet_root = (PROJECT_ROOT / "data" / "snippets").resolve()
            if crop_path and crop_path.exists() and str(crop_path).startswith(str(snippet_root)):
                img_bytes = crop_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(img_bytes)))
                self.end_headers()
                self.wfile.write(img_bytes)
            else:
                self.send_response(404)
                self.end_headers()
            return

        self._send_json(404, {"detail": "Not found"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/v1/forms/extract-and-store":
            try:
                body = self._read_json()
                b64 = str(body.get("image_base64", ""))
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                img_bytes = base64.b64decode(b64)
                UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
                fname = Path(str(body.get("filename", "form.png"))).name
                saved_path = UPLOAD_DIR / f"{uuid.uuid4().hex[:8]}_{fname}"
                saved_path.write_bytes(img_bytes)

                preset = str(body.get("preset", "auto"))
                engine = get_engine()
                if preset == "auto":
                    result = engine.extract_auto(
                        image_path=saved_path,
                        document_id=f"UI_{saved_path.stem}",
                    ).to_dict()
                else:
                    payload = ExtractionPayload(
                        document_id=f"UI_{saved_path.stem}",
                        pages=[PagePayload(page_number=1, image_path=str(saved_path), fields=get_preset_fields(preset))],
                    )
                    result = engine.extract(payload).to_dict()

                rec_id = _STORE.save_submission(str(saved_path), result)
                self._send_json(202, {"record_id": rec_id, "sync_status": "PENDING", "extracted": result})
            except Exception as exc:
                self._send_json(400, {"detail": str(exc)})
            return

        if parsed.path == "/api/v1/forms/sync":
            port = self.server.server_port
            default_url = f"http://127.0.0.1:{port}/api/v1/mock-upstream"
            summary = sync_pending_records(
                _STORE,
                upstream_url=os.environ.get("UPSTREAM_SYNC_URL", default_url),
            )
            self._send_json(200, summary)
            return

        if parsed.path == "/api/v1/mock-upstream":
            body = self._read_json()
            key = self.headers.get("X-Idempotency-Key") or str(body.get("id", ""))
            _MOCK_UPSTREAM.setdefault(key, body)
            self._send_json(200, {"status": "accepted", "idempotency_key": key})
            return

        self._send_json(404, {"detail": "Not found"})

    def do_PUT(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path.startswith("/api/v1/forms/records/"):
            rec_id = parsed.path.rsplit("/", 1)[-1]
            body = self._read_json()
            extracted = body.get("extracted")
            if not isinstance(extracted, dict):
                self._send_json(400, {"detail": "Missing 'extracted' JSON object"})
                return
            ok = _STORE.update_submission(rec_id, extracted)
            if not ok:
                self._send_json(404, {"detail": f"Record {rec_id} not found"})
                return
            self._send_json(200, {"record_id": rec_id, "sync_status": "PENDING"})
            return

        self._send_json(404, {"detail": "Not found"})


def main() -> None:
    parser = argparse.ArgumentParser(description="SpecForm Offline English Form Web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    from .engines import get_ocr_engine
    eng = get_engine()
    router = get_ocr_engine("english", eng.config.model_dir, config=eng.config)
    print(f"[SpecForm] Active OCR backend: {router.active_engines_summary()}", flush=True)
    print(f"[SpecForm] Ollama reviewer alive: {eng.reviewer.ollama_alive} ({eng.config.ollama_model})", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), SpecFormRequestHandler)
    print(f"SpecForm Web UI running at http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
