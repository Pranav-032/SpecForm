"""
tests/test_comprehensive.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Comprehensive English-only test suite for SpecForm (`doc_extractor`):
  1. Happy-path multi-page extraction
  2. Coordinate format parity (pixels vs normalized)
  3. Multi-line splitting vs single-line dotted text
  4. Blank crop detection & border preservation
  5. Digit repair & alphanumeric letter protection (Survey No '45/1B' != '45/18')
  6. Reference list fuzzy matching & suffix stripping
  7. Malformed / out-of-bounds bbox resilience
  8. Full-form layout detection (printed + handwritten + checkbox) & Key-Value pairing
  9. Offline air-gap verification (zero outbound network calls with local mock)
 10. Latency & memory benchmark
"""

from __future__ import annotations

import socket
import sys
import time
import tracemalloc
import unittest
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from doc_extractor import (
    ExtractorConfig,
    FieldStatus,
    FormExtractionEngine,
)
from doc_extractor.detector import FormLayoutDetector
from doc_extractor.onnx_engines import BaseOCREngine
from doc_extractor.preprocess import (
    detect_and_split_lines,
    is_blank_crop,
    normalize_coordinates,
    strip_borders_and_clean,
)
from doc_extractor.validator import (
    FieldValidator,
    generate_verhoeff_checksum,
    validate_verhoeff,
)


class MockEnglishOCREngine(BaseOCREngine):
    """Deterministic local mock OCR engine for unit tests."""

    def __init__(self, mapping: dict[str, str] | None = None):
        self.mapping = mapping or {}
        self.call_count = 0

    def predict(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        self.call_count += 1
        if is_blank_crop(crop_bgr):
            return "", 1.0
        h, w = crop_bgr.shape[:2]
        key = f"{w}x{h}"
        if key in self.mapping:
            return self.mapping[key], 0.94
        return "Pranav", 0.92


class ComprehensiveSpecFormTestSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_dir = PROJECT_ROOT / "data" / "comprehensive_test_data"
        cls.test_dir.mkdir(parents=True, exist_ok=True)
        cls.snippet_dir = cls.test_dir / "snippets"
        cls.snippet_dir.mkdir(parents=True, exist_ok=True)

        base = "34567890123"
        chk = generate_verhoeff_checksum(base)
        cls.valid_aadhaar = f"{base}{chk}"
        assert validate_verhoeff(cls.valid_aadhaar)

        # Synthetic English form image
        cls.form_img_path = cls.test_dir / "test_form_sheet.png"
        img = Image.new("RGB", (1000, 1200), color=(250, 250, 250))
        draw = ImageDraw.Draw(img)
        draw.rectangle([50, 50, 950, 1150], outline=(40, 40, 40), width=2)
        draw.rectangle([200, 100, 800, 160], outline=(80, 80, 80), width=2)
        draw.text((220, 115), "ROHAN DESHMUKH", fill=(10, 10, 80))
        draw.rectangle([200, 200, 600, 260], outline=(80, 80, 80), width=2)
        draw.text((220, 215), "9845O1234S", fill=(10, 10, 80))
        draw.rectangle([200, 300, 600, 360], outline=(80, 80, 80), width=2)
        draw.text((220, 315), cls.valid_aadhaar, fill=(10, 10, 80))
        draw.rectangle([200, 400, 800, 540], outline=(80, 80, 80), width=2)
        draw.text((220, 415), "Line 1: Flat 302, Main Road,", fill=(10, 10, 80))
        draw.text((220, 455), "Line 2: Kothrud Area,", fill=(10, 10, 80))
        draw.text((220, 495), "Line 3: Pune District.", fill=(10, 10, 80))
        draw.rectangle([200, 600, 600, 660], outline=(80, 80, 80), width=2)
        img.save(cls.form_img_path)

        cls.config = ExtractorConfig(
            auto_accept_threshold=0.85,
            review_threshold=0.60,
            snippet_output_dir=cls.snippet_dir,
            offline_mode=True,
            enable_llm_reviewer=False,
            districts=["Pune", "Mumbai", "Nagpur", "Bengaluru Urban"],
            states=["Maharashtra", "Karnataka"],
        )

    def test_01_happy_path_multipage(self):
        engine = FormExtractionEngine(self.config, ocr_engine_override=MockEnglishOCREngine())
        payload = {
            "document_id": "TEST_HAPPY_01",
            "pages": [
                {
                    "page_number": 1,
                    "image_path": str(self.form_img_path),
                    "fields": [
                        {"field_id": "name", "bbox": [200, 100, 800, 160], "expected_type": "person_name"},
                        {"field_id": "phone", "bbox": [200, 200, 600, 260], "expected_type": "phone"},
                    ],
                },
                {
                    "page_number": 2,
                    "image_path": str(self.form_img_path),
                    "fields": [
                        {"field_id": "aadhaar", "bbox": [200, 300, 600, 360], "expected_type": "aadhaar"},
                    ],
                },
            ],
        }
        res = engine.extract(payload)
        self.assertEqual(len(res.pages), 2)
        self.assertEqual(res.total_fields, 3)
        self.assertGreater(res.auto_accept_count + res.review_count + res.low_confidence_count, 0)

    def test_02_coordinate_parity(self):
        w, h = 1000, 1200
        pixel_bbox = [200, 100, 800, 160]
        norm_bbox = [200 / w, 100 / h, 800 / w, 160 / h]
        self.assertEqual(normalize_coordinates(pixel_bbox, w, h), normalize_coordinates(norm_bbox, w, h))
        self.assertEqual(normalize_coordinates(pixel_bbox, w, h), (200, 100, 800, 160))

    def test_03_multiline_splitting_and_dotted_box(self):
        img = Image.open(self.form_img_path)
        crop_3lines = np.array(img)[400:540, 200:800]
        lines = detect_and_split_lines(crop_3lines)
        self.assertGreaterEqual(len(lines), 2)

        single_img = Image.new("RGB", (400, 42), color=(255, 255, 255))
        d = ImageDraw.Draw(single_img)
        d.text((10, 10), "K. R. Nagar, Plot No. 12.", fill=(0, 0, 0))
        self.assertEqual(len(detect_and_split_lines(np.array(single_img))), 1)

    def test_04_blank_crop_and_border_preservation(self):
        img = Image.open(self.form_img_path)
        blank_crop = np.array(img)[605:655, 205:595]
        self.assertTrue(is_blank_crop(blank_crop))

        test_char_img = Image.new("RGB", (80, 40), color=(255, 255, 255))
        d = ImageDraw.Draw(test_char_img)
        d.line([0, 1, 80, 1], fill=(0, 0, 0), width=2)
        d.line([20, 6, 60, 6], fill=(0, 0, 0), width=3)
        d.line([40, 6, 40, 35], fill=(0, 0, 0), width=3)
        cleaned = strip_borders_and_clean(np.array(test_char_img))
        gray_cleaned = np.mean(cleaned, axis=2)
        self.assertGreater(np.sum(gray_cleaned[10:30, 38:42] < 100), 10)

    def test_05_digit_repair_and_alphanumeric_protection(self):
        val = FieldValidator(self.config)
        p_res = val.validate("phone", "9845O1234S")
        self.assertEqual(p_res.normalized_text, "9845012345")
        self.assertTrue(p_res.is_valid)

        valid_res = val.validate("aadhaar", self.valid_aadhaar)
        self.assertTrue(valid_res.is_valid)
        self.assertEqual(valid_res.rule_score, 1.0)

        invalid_aadhaar = self.valid_aadhaar[:-1] + ("0" if self.valid_aadhaar[-1] != "0" else "1")
        invalid_res = val.validate("aadhaar", invalid_aadhaar)
        self.assertFalse(invalid_res.is_valid)

        self.assertEqual(val.validate("survey_no", "45/1B").normalized_text, "45/1B")
        self.assertEqual(val.validate("survey_no", "102/2A").normalized_text, "102/2A")

    def test_06_reference_fuzzy_matching_and_suffixes(self):
        val = FieldValidator(self.config)
        res1 = val.validate("district", "Pune District")
        self.assertEqual(res1.normalized_text, "Pune")
        self.assertTrue(res1.is_valid)

        res2 = val.validate("state", "Maharashtr")
        self.assertEqual(res2.normalized_text, "Maharashtra")

    def test_07_malformed_inputs_resilience(self):
        norm = normalize_coordinates([800, 300, 200, 100], 1000, 1200)
        self.assertTrue(norm[0] < norm[2] and norm[1] < norm[3])

        norm_neg = normalize_coordinates([-50, -20, 300, 400], 1000, 1200)
        self.assertEqual(norm_neg[:2], (0, 0))

        norm_zero = normalize_coordinates([100, 100, 100, 100], 1000, 1200, min_dim=8)
        self.assertGreaterEqual(norm_zero[2] - norm_zero[0], 8)
        self.assertGreaterEqual(norm_zero[3] - norm_zero[1], 8)

        val = FieldValidator(self.config)
        res_unk = val.validate("custom_unknown_type", "Sample Text")
        self.assertEqual(res_unk.normalized_text, "Sample Text")
        self.assertTrue(res_unk.is_valid)

    def test_08_full_form_detection_and_kv_pairing(self):
        # Verify detector finds printed + handwritten + checkbox regions and pairs them cleanly
        from PIL import ImageFont
        try:
            font = ImageFont.truetype("arial.ttf", 22)
        except Exception:
            font = ImageFont.load_default()
        sample_img = Image.new("RGB", (900, 500), color=(252, 252, 252))
        draw = ImageDraw.Draw(sample_img)
        # Printed labels (black) + handwritten values (blue ink)
        draw.text((60, 80), "Name:", fill=(20, 20, 20), font=font)
        draw.text((220, 80), "Pranav", fill=(20, 50, 190), font=font)
        draw.text((60, 150), "Address:", fill=(20, 20, 20), font=font)
        draw.text((220, 150), "Flat 302, Pune", fill=(20, 50, 190), font=font)
        # Checkbox checked
        draw.rectangle([60, 220, 84, 244], outline=(20, 20, 20), width=2)
        draw.line([64, 232, 72, 240, 81, 224], fill=(20, 50, 190), width=3)
        draw.text((100, 222), "Confirm", fill=(20, 20, 20), font=font)

        kv_img_path = self.test_dir / "kv_sample.png"
        sample_img.save(kv_img_path)

        detector = FormLayoutDetector()
        import cv2
        regions = detector.detect_regions(cv2.imread(str(kv_img_path)))
        rtypes = {r.region_type for r in regions}
        self.assertIn("printed", rtypes)
        self.assertIn("handwritten", rtypes)
        self.assertIn("checkbox", rtypes)

        # Assign synthetic text to verify pairing rules
        for r in regions:
            if r.region_type == "printed":
                r.text = "Name:" if r.bbox[1] < 120 else ("Address:" if r.bbox[1] < 190 else "Confirm")
                r.confidence = 0.95
            elif r.region_type == "handwritten":
                r.text = "Pranav" if r.bbox[1] < 120 else "Flat 302, Pune"
                r.raw_text = r.text
                r.confidence = 0.91

        pairs = detector.pair_regions(regions, 900, 500)
        kv_dict = {p.key_text: p.value_text for p in pairs}
        self.assertEqual(kv_dict.get("Name:"), "Pranav")
        self.assertEqual(kv_dict.get("Address:"), "Flat 302, Pune")
        self.assertEqual(kv_dict.get("Confirm"), "CHECKED")

    def test_09_real_test_images_layout_detection(self):
        img_dir = PROJECT_ROOT / "tests" / "images"
        detector = FormLayoutDetector()
        import cv2
        for fname in ("test_image1.jpeg", "test_image2.jpeg"):
            fpath = img_dir / fname
            if not fpath.exists():
                continue
            regions = detector.detect_regions(cv2.imread(str(fpath)))
            printed_cnt = sum(1 for r in regions if r.region_type == "printed")
            hw_cnt = sum(1 for r in regions if r.region_type == "handwritten")
            cb_cnt = sum(1 for r in regions if r.region_type == "checkbox")
            self.assertGreater(printed_cnt, 5, f"Expected printed boxes in {fname}")
            self.assertGreater(hw_cnt, 3, f"Expected handwritten boxes in {fname}")
            self.assertGreater(cb_cnt, 0, f"Expected checkbox boxes in {fname}")

    def test_10_offline_airgap_guarantee(self):
        engine = FormExtractionEngine(self.config, ocr_engine_override=MockEnglishOCREngine())
        original_connect = socket.socket.connect
        network_accessed = False

        def guarded_connect(sock_self, address):
            nonlocal network_accessed
            network_accessed = True
            raise ConnectionRefusedError(f"Air-gap violation! {address}")

        socket.socket.connect = guarded_connect
        try:
            res = engine.extract(
                {
                    "document_id": "TEST_AIRGAP",
                    "pages": [
                        {
                            "page_number": 1,
                            "image_path": str(self.form_img_path),
                            "fields": [
                                {"field_id": "phone", "bbox": [200, 200, 600, 260], "expected_type": "phone"},
                                {"field_id": "name", "bbox": [200, 100, 600, 160], "expected_type": "person_name"},
                            ],
                        }
                    ],
                }
            )
            self.assertFalse(network_accessed)
            self.assertEqual(res.total_fields, 2)
        finally:
            socket.socket.connect = original_connect

    def test_11_performance_benchmark(self):
        tracemalloc.start()
        engine = FormExtractionEngine(self.config, ocr_engine_override=MockEnglishOCREngine())
        payload = {
            "document_id": "BENCHMARK_DOC",
            "pages": [
                {
                    "page_number": 1,
                    "image_path": str(self.form_img_path),
                    "fields": [
                        {"field_id": f"field_{i}", "bbox": [200, 100 + i * 40, 600, 135 + i * 40], "expected_type": "phone"}
                        for i in range(10)
                    ],
                }
            ],
        }
        start_time = time.perf_counter()
        res = engine.extract(payload)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        peak_mb = peak / (1024 * 1024)
        avg_field_ms = elapsed_ms / res.total_fields
        self.assertLess(avg_field_ms, 150.0)
        self.assertLess(peak_mb, 200.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
