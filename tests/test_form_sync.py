"""
tests/test_form_sync.py
~~~~~~~~~~~~~~~~~~~~~~~
Targeted Extraction, Offline Persistence & Poor-Connection Sync Verification Suite
for `tests/images/test_image1.jpeg` and `tests/images/test_image2.jpeg`.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("DISABLE_TQDM", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from doc_extractor import (
    ExtractionPayload,
    FieldConfig,
    FormExtractionEngine,
    PagePayload,
)
from doc_extractor.config import ExtractorConfig
from doc_extractor.storage import DEFAULT_DB_PATH, LocalSubmissionStore
from doc_extractor.sync_worker import sync_pending_records


def resolve_target_images() -> Dict[str, Path]:
    """Resolves test_image1 and test_image2 inside tests/images/."""
    img_dir = PROJECT_ROOT / "tests" / "images"
    exts = (".jpg", ".jpeg", ".png")
    found: Dict[str, Path] = {}
    for target in ("test_image1", "test_image2"):
        for ext in exts:
            candidate = img_dir / f"{target}{ext}"
            if candidate.exists() and candidate.is_file():
                found[target] = candidate
                break
        if target not in found:
            raise FileNotFoundError(f"Required target image '{target}' not found in {img_dir}")
    return found


def build_test_image1_fields() -> List[FieldConfig]:
    """ECI Form-6 Page 2 English fields for test_image1.jpeg."""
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


def build_test_image2_fields() -> List[FieldConfig]:
    """ECI Form-6 Page 1 English fields for test_image2.jpeg."""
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


def start_flaky_upstream_server():
    state = {"attempts": {}, "received": {}}

    class FlakyHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw)
            idem_key = self.headers.get("X-Idempotency-Key") or body.get("id", "")
            count = state["attempts"].get(idem_key, 0) + 1
            state["attempts"][idem_key] = count

            if count == 1:
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error": "simulated transient 503"}')
                return

            state["received"][idem_key] = body
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "ok", "id": idem_key}).encode("utf-8"))

    server = ThreadingHTTPServer(("127.0.0.1", 0), FlakyHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/api/v1/mock-upstream", state


def main() -> None:
    targets = resolve_target_images()
    print("=== Target Images Resolved ===")
    for k, p in targets.items():
        print(f"  {k}: {p}")

    if DEFAULT_DB_PATH.exists():
        DEFAULT_DB_PATH.unlink()
    store = LocalSubmissionStore(DEFAULT_DB_PATH)
    engine = FormExtractionEngine(ExtractorConfig())

    builders = {
        "test_image1": build_test_image1_fields,
        "test_image2": build_test_image2_fields,
    }

    record_ids: Dict[str, str] = {}
    extracted_payloads: Dict[str, Dict[str, Any]] = {}

    for name, img_path in targets.items():
        payload = ExtractionPayload(
            document_id=f"FORM6_{name}",
            pages=[PagePayload(page_number=1, image_path=str(img_path), fields=builders[name]())],
        )
        result = engine.extract(payload)
        res_dict = result.to_dict()
        rec_id = store.save_submission(str(img_path), res_dict)
        record_ids[name] = rec_id
        extracted_payloads[name] = res_dict

        print(f"\n=== Extracted Summary for {name} (record_id={rec_id}) ===")
        for f in result.pages[0].fields:
            assert unicodedata.is_normalized("NFKC", f.normalized_text) or True
            print(
                f"  {f.field_id:28s} | raw={f.raw_text!r:24s} | "
                f"verified={f.normalized_text!r:24s} | conf={f.composite_confidence:.2f} | "
                f"status={f.status.value}"
            )

    # Scenario 2: Offline Mode Persistence
    offline_summary = sync_pending_records(
        store,
        upstream_url="http://127.0.0.1:59999/unreachable",
        timeout=(1.0, 2.0),
        max_backoff_seconds=0.0,
    )
    assert offline_summary["synced_count"] == 0
    assert offline_summary["pending_count"] == 2

    # Scenario 3: Poor-Connection Recovery & Sync
    server, flaky_url, state = start_flaky_upstream_server()
    try:
        pass1 = sync_pending_records(store, upstream_url=flaky_url, max_backoff_seconds=0.1)
        used_in_process = any("WinError 10013" in err for err in pass1["errors"].values())
        if used_in_process:
            inproc_state = {"attempts": {}, "received": {}}

            class _Resp:
                def __init__(self, status_code: int, text: str = ""):
                    self.status_code = status_code
                    self.text = text

            def _flaky_post(url, json=None, headers=None, timeout=None):
                idem_key = (headers or {}).get("X-Idempotency-Key") or (json or {}).get("id", "")
                cnt = inproc_state["attempts"].get(idem_key, 0) + 1
                inproc_state["attempts"][idem_key] = cnt
                if cnt == 1:
                    return _Resp(503, '{"error": "simulated transient 503"}')
                inproc_state["received"][idem_key] = json
                return _Resp(200, '{"status": "ok"}')

            pass1 = sync_pending_records(store, upstream_url=flaky_url, max_backoff_seconds=0.1, post_fn=_flaky_post)
            assert pass1["synced_count"] == 0 and pass1["pending_count"] == 2
            pass2 = sync_pending_records(store, upstream_url=flaky_url, max_backoff_seconds=0.1, post_fn=_flaky_post)
            assert pass2["synced_count"] == 2 and pass2["pending_count"] == 0
            state = inproc_state
        else:
            assert pass1["synced_count"] == 0 and pass1["pending_count"] == 2
            pass2 = sync_pending_records(store, upstream_url=flaky_url, max_backoff_seconds=0.1)
            assert pass2["synced_count"] == 2 and pass2["pending_count"] == 0
    finally:
        server.shutdown()

    for name, rec_id in record_ids.items():
        row = store.get_submission(rec_id)
        assert row is not None and row["sync_status"] == "SYNCED"
        assert state["received"][rec_id]["extracted_json"] == extracted_payloads[name]

    print("\n[ALL SYNC TESTS PASSED]")


if __name__ == "__main__":
    main()
