"""
tests/test_harness.py
~~~~~~~~~~~~~~~~~~~~~
End-to-end synthetic multi-page English form harness for SpecForm.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from doc_extractor import ExtractorConfig, FormExtractionEngine
from doc_extractor.onnx_engines import BaseOCREngine
from doc_extractor.validator import generate_verhoeff_checksum, validate_verhoeff


def create_synthetic_forms(output_dir: Path) -> tuple[Path, Path, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    page1_path = output_dir / "form_page_1.png"
    page2_path = output_dir / "form_page_2.png"

    try:
        font_large = ImageFont.truetype("arial.ttf", 22)
        font_med = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font_large = ImageFont.load_default()
        font_med = ImageFont.load_default()

    aadhaar_base = "23456789012"
    valid_aadhaar = f"{aadhaar_base}{generate_verhoeff_checksum(aadhaar_base)}"
    assert validate_verhoeff(valid_aadhaar)

    img1 = Image.new("RGB", (1000, 1400), color=(250, 250, 250))
    draw1 = ImageDraw.Draw(img1)
    draw1.rectangle([40, 40, 960, 1360], outline=(40, 40, 40), width=3)
    draw1.text((320, 60), "APPLICATION FORM - PAGE 1", fill=(20, 20, 20), font=font_large)
    draw1.text((80, 175), "Applicant Name:", fill=(50, 50, 50), font=font_med)
    draw1.rectangle([250, 160, 850, 220], outline=(100, 100, 100), width=2)
    draw1.text((270, 175), "Ramesh Kumar", fill=(10, 10, 100), font=font_large)
    draw1.text((80, 275), "Mobile No:", fill=(50, 50, 50), font=font_med)
    draw1.rectangle([250, 260, 700, 320], outline=(100, 100, 100), width=2)
    draw1.text((270, 275), "9845O1234S", fill=(10, 10, 100), font=font_large)
    draw1.text((80, 375), "ID Number:", fill=(50, 50, 50), font=font_med)
    draw1.rectangle([250, 360, 700, 420], outline=(100, 100, 100), width=2)
    draw1.text((270, 375), valid_aadhaar, fill=(10, 10, 100), font=font_large)
    draw1.text((80, 475), "Date:", fill=(50, 50, 50), font=font_med)
    draw1.rectangle([250, 460, 600, 520], outline=(100, 100, 100), width=2)
    draw1.text((270, 475), "15-08-2024", fill=(10, 10, 100), font=font_large)
    img1.save(page1_path)

    img2 = Image.new("RGB", (1000, 1400), color=(250, 250, 250))
    draw2 = ImageDraw.Draw(img2)
    draw2.rectangle([40, 40, 960, 1360], outline=(40, 40, 40), width=3)
    draw2.text((380, 60), "ANNEXURE - PAGE 2", fill=(20, 20, 20), font=font_large)
    draw2.text((80, 175), "Plot / Ref No:", fill=(50, 50, 50), font=font_med)
    draw2.rectangle([280, 160, 650, 220], outline=(100, 100, 100), width=2)
    draw2.text((300, 175), "142/3A", fill=(10, 10, 100), font=font_large)
    draw2.text((80, 285), "Address:", fill=(50, 50, 50), font=font_med)
    draw2.rectangle([280, 270, 850, 410], outline=(100, 100, 100), width=2)
    draw2.text((300, 290), "Door No 45, Main Road,", fill=(10, 10, 100), font=font_large)
    draw2.text((300, 335), "Kothrud, Pune", fill=(10, 10, 100), font=font_large)
    img2.save(page2_path)

    return page1_path, page2_path, valid_aadhaar


class HarnessMockEngine(BaseOCREngine):
    def __init__(self, valid_aadhaar: str):
        self.valid_aadhaar = valid_aadhaar

    def predict(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        h, w = crop_bgr.shape[:2]
        if w > 550 and h < 90:
            return "Ramesh Kumar", 0.94
        if 380 < w < 520 and h < 90:
            return "9845O1234S", 0.91
        if w <= 380:
            return "15-08-2024", 0.95
        return self.valid_aadhaar, 0.96


def main() -> None:
    fixtures_dir = PROJECT_ROOT / "data" / "test_fixtures"
    p1, p2, valid_aadhaar = create_synthetic_forms(fixtures_dir)
    cfg = ExtractorConfig(offline_mode=True, enable_llm_reviewer=False)
    engine = FormExtractionEngine(cfg, ocr_engine_override=HarnessMockEngine(valid_aadhaar))
    res = engine.extract(
        {
            "document_id": "SYNTH_HARNESS_01",
            "pages": [
                {
                    "page_number": 1,
                    "image_path": str(p1),
                    "fields": [
                        {"field_id": "applicant_name", "bbox": [250, 160, 850, 220], "expected_type": "person_name"},
                        {"field_id": "mobile", "bbox": [250, 260, 700, 320], "expected_type": "phone"},
                        {"field_id": "date", "bbox": [250, 460, 600, 520], "expected_type": "date"},
                    ],
                },
                {
                    "page_number": 2,
                    "image_path": str(p2),
                    "fields": [
                        {"field_id": "address", "bbox": [280, 270, 850, 410], "expected_type": "street_address", "is_multiline": True},
                    ],
                },
            ],
        }
    )
    print(json.dumps(res.to_dict(), indent=2))
    assert res.total_fields == 4
    print("\n[HARNESS PASSED]")


if __name__ == "__main__":
    main()
