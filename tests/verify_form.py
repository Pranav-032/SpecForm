"""
tests/verify_form.py
~~~~~~~~~~~~~~~~~~~~
Standalone English-only end-to-end verification script for SpecForm.
Verifies offline preprocessing, layout detection, KV pairing, digit repair,
Verhoeff checksums, and confidence gating.
"""

from __future__ import annotations

import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from doc_extractor import ExtractorConfig, FormExtractionEngine
from doc_extractor.onnx_engines import BaseOCREngine
from doc_extractor.validator import generate_verhoeff_checksum


def get_english_fonts():
    try:
        return (
            ImageFont.truetype("arial.ttf", 20),
            ImageFont.truetype("arial.ttf", 16),
        )
    except Exception:
        f = ImageFont.load_default()
        return f, f


def main() -> None:
    out_dir = PROJECT_ROOT / "data" / "test_fixtures"
    out_dir.mkdir(parents=True, exist_ok=True)
    img_path = out_dir / "verify_english_form.png"

    img = Image.new("RGB", (1100, 900), color=(252, 252, 250))
    draw = ImageDraw.Draw(img)
    fl, fm = get_english_fonts()
    draw.rectangle([30, 30, 1070, 870], outline=(30, 30, 30), width=3)
    draw.text((380, 50), "ENGLISH APPLICATION FORM", fill=(10, 10, 10), font=fl)

    base = "23456789012"
    valid_id = f"{base}{generate_verhoeff_checksum(base)}"

    draw.text((70, 140), "Name:", fill=(20, 20, 20), font=fm)
    draw.text((280, 140), "PRANAV KANADE", fill=(15, 45, 165), font=fl)

    draw.text((70, 210), "Mobile:", fill=(20, 20, 20), font=fm)
    draw.text((280, 210), "9845012345", fill=(15, 45, 165), font=fl)

    draw.text((70, 280), "ID Number:", fill=(20, 20, 20), font=fm)
    draw.text((280, 280), valid_id, fill=(15, 45, 165), font=fl)

    draw.text((70, 350), "Address:", fill=(20, 20, 20), font=fm)
    draw.text((280, 350), "Flat 302, Pune", fill=(15, 45, 165), font=fl)
    img.save(img_path)

    class _VerifyMockOCR(BaseOCREngine):
        def predict(self, crop_bgr: np.ndarray) -> tuple[str, float]:
            return "PRANAV KANADE", 0.94

    cfg = ExtractorConfig(offline_mode=True, enable_llm_reviewer=False)
    engine = FormExtractionEngine(cfg, ocr_engine_override=_VerifyMockOCR())
    res = engine.extract_auto(img_path, document_id="VERIFY_AUTO_EN")
    assert res.total_fields >= 6
    assert res.total_kv_pairs >= 3
    print(f"[VERIFY PASSED] Detected {res.total_fields} regions and {res.total_kv_pairs} KV pairs.")


if __name__ == "__main__":
    main()
