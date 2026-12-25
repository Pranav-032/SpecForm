"""
doc_extractor
~~~~~~~~~~~~~
SpecForm: Offline-first English Document AI & Spatial Key-Value Extraction Engine.
Supports both arbitrary English form auto-detection (printed labels + handwritten entries
+ checkboxes + spatial key-value pairing) and optional JSON template presets.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("DISABLE_TQDM", "1")

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import cv2
import numpy as np
from pydantic import BaseModel, Field

from .config import ExtractorConfig, FieldStatus, FORM6_PRESET_FIELDS, get_form6_preset_fields
from .detector import (
    DetectedRegion,
    FormLayoutDetector,
    KeyValuePair,
    infer_field_type_from_key,
)
from .engines import BaseOCREngine, EnsembleRouterEngine, get_ocr_engine
from .preprocess import (
    apply_field_padding,
    detect_and_split_lines,
    detect_checkbox_state,
    is_blank_crop,
    normalize_coordinates,
    normalize_shadow_and_contrast,
    remove_combed_grid_lines,
    save_snippet,
    strip_borders_and_clean,
)
from .reviewer import SemanticReviewer
from .validator import FieldValidator, ValidationDetail

__version__ = "3.0.0"
logger = logging.getLogger("doc_extractor")


# ---------------------------------------------------------------------------
# Pydantic Input Schemas
# ---------------------------------------------------------------------------

class FieldConfig(BaseModel):
    """Specification for a single field region on a form page."""
    field_id: str
    bbox: List[Union[float, int]] = Field(
        description="Coordinates [x1, y1, x2, y2], either absolute pixels or normalized [0.0 - 1.0]."
    )
    expected_type: str = Field(
        default="english_text",
        description="Data type: 'english_text', 'person_name', 'phone', 'aadhaar', 'date', 'pincode', 'email', 'street_address', 'digits', 'checkbox', or 'custom'.",
    )
    lang: str = Field(
        default="english",
        description="Routing hint: 'english' or 'digits'.",
    )
    region_type: str = Field(
        default="handwritten",
        description="Visual source class: 'printed', 'handwritten', or 'checkbox'.",
    )
    is_multiline: bool = Field(
        default=False,
        description="Whether field contains multiple lines of text (e.g., Address, Remarks).",
    )
    is_combed: bool = Field(
        default=False,
        description="Whether field uses printed combed-cell vertical dividers.",
    )
    paired_field_id: Optional[str] = Field(
        default=None,
        description="Optional paired field_id.",
    )
    custom_regex: Optional[str] = Field(
        default=None,
        description="Optional custom regex pattern if expected_type is 'custom'.",
    )
    label: Optional[str] = Field(
        default=None,
        description="Human-readable label for UI display.",
    )


class PagePayload(BaseModel):
    """Payload representing a single page of a form."""
    page_number: int = 1
    image_path: str = Field(description="Local file path to the form image.")
    fields: List[FieldConfig] = Field(default_factory=list, description="Optional predefined bounding boxes.")


class ExtractionPayload(BaseModel):
    """Root input payload supporting single or multi-page documents."""
    document_id: str = "doc_001"
    pages: List[PagePayload]
    output_snippet_dir: Optional[str] = Field(
        default=None,
        description="Optional override directory for saving cropped field snippets.",
    )


# ---------------------------------------------------------------------------
# Pydantic Output Schemas
# ---------------------------------------------------------------------------

class ExtractedField(BaseModel):
    """Structured extraction and validation result for a single detected or templated box."""
    field_id: str
    label: Optional[str] = None
    region_type: str = "handwritten"  # "printed" | "handwritten" | "checkbox"
    expected_type: str
    raw_text: str
    normalized_text: str
    ocr_confidence: float
    rule_score: float
    composite_confidence: float
    status: FieldStatus
    crop_path: str
    bbox_pixels: List[int]
    norm_bbox: List[float] = Field(default_factory=list)
    is_combed: bool = False
    validation_notes: List[str] = Field(default_factory=list)
    review_model: Optional[str] = None


class ExtractedKeyValuePair(BaseModel):
    """Structured printed-Key -> handwritten-Value pair with field-level confidence."""
    pair_id: str
    key_region_id: Optional[str] = None
    value_region_id: str
    key_text: str
    value_text: str
    raw_value_text: str
    key_bbox: Optional[List[int]] = None
    value_bbox: List[int]
    key_norm_bbox: Optional[List[float]] = None
    value_norm_bbox: List[float]
    key_confidence: float
    value_confidence: float
    composite_confidence: float
    pairing_method: str
    expected_type: str
    status: FieldStatus
    key_crop_path: str = ""
    value_crop_path: str = ""
    validation_notes: List[str] = Field(default_factory=list)
    review_model: str = "rule_fallback"


class PageResult(BaseModel):
    """Results for an individual page."""
    page_number: int
    image_path: str
    image_width: int = 0
    image_height: int = 0
    fields: List[ExtractedField]
    kv_pairs: List[ExtractedKeyValuePair] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    """Complete document extraction record."""
    document_id: str
    timestamp: str
    mode: str = "template"  # "auto" | "template"
    ocr_backend: str = ""
    elapsed_seconds: float = 0.0
    total_fields: int
    total_kv_pairs: int = 0
    auto_accept_count: int
    review_count: int
    low_confidence_count: int
    pages: List[PageResult]

    def to_dict(self) -> Dict[str, Any]:
        """Returns JSON-serializable dictionary representation."""
        return self.model_dump()


def parse_asynapse_boxes(
    boxes_source: Union[str, Path, Dict[str, Any]],
) -> List[FieldConfig]:
    """
    Parses Form-6 bounding box JSON (`boxes.json`) into English-only `FieldConfig` entries.
    Skips non-English regional-script boxes (`*official*`) and photo boxes.
    """
    if isinstance(boxes_source, (str, Path)):
        data = json.loads(Path(boxes_source).read_text(encoding="utf-8"))
    elif isinstance(boxes_source, dict):
        data = boxes_source
    else:
        raise ValueError(f"Unsupported boxes source: {type(boxes_source)}")

    raw_boxes = data.get("boxes") or []
    fields: List[FieldConfig] = []
    for item in raw_boxes:
        fid = str(item["field_id"])
        fclass = str(item.get("field_class", "")).lower()
        if fclass == "photo_box" or fid == "passport_photo" or "official" in fid:
            continue

        bbox = item.get("norm_bbox") or item.get("bbox")
        if not bbox or len(bbox) != 4:
            continue

        is_combed = "grid" in fid or "grid" in fclass
        is_multiline = fclass == "address_block" or "address" in fid

        if fid in {"form_no", "mobile_no_grid", "aadhaar_number_grid", "dob_dd_mm_yyyy_grid"} or fid.endswith("_no"):
            lang = "digits"
        else:
            lang = "english"

        if "checkbox" in fclass or "checkbox" in fid:
            expected_type = "checkbox"
            region_type = "checkbox"
        else:
            region_type = "handwritten"
            if fid == "mobile_no_grid":
                expected_type = "phone"
            elif fid == "email_id":
                expected_type = "email"
            elif fid == "aadhaar_number_grid":
                expected_type = "aadhaar"
            elif fid == "dob_dd_mm_yyyy_grid":
                expected_type = "date"
            elif fclass == "address_block" or "address" in fid:
                expected_type = "street_address"
            elif fclass in {"name_grid", "relative_name_grid"}:
                expected_type = "person_name"
            elif lang == "digits":
                expected_type = "digits"
            else:
                expected_type = "english_text"

        fields.append(
            FieldConfig(
                field_id=fid,
                label=fid.replace("_", " ").title(),
                bbox=[float(v) for v in bbox],
                expected_type=expected_type,
                lang=lang,
                region_type=region_type,
                is_multiline=is_multiline,
                is_combed=is_combed,
            )
        )
    return fields


def build_asynapse_payload(
    image_path: Union[str, Path],
    boxes_source: Optional[Union[str, Path, Dict[str, Any]]] = None,
    document_id: str = "form6_english",
) -> ExtractionPayload:
    """Builds an English `ExtractionPayload` from an aligned image and `boxes.json`."""
    if boxes_source is None:
        boxes_source = (
            Path(__file__).resolve().parent.parent
            / "ASYNAPSE2.0"
            / "bounding_boxes"
            / "eci_form_6"
            / "page_1"
            / "boxes.json"
        )
    fields = parse_asynapse_boxes(boxes_source)
    return ExtractionPayload(
        document_id=document_id,
        pages=[PagePayload(page_number=1, image_path=str(image_path), fields=fields)],
    )


# ---------------------------------------------------------------------------
# Main Orchestrator Engine
# ---------------------------------------------------------------------------

class FormExtractionEngine:
    """
    Offline-first English Form Extraction Engine.
    Supports:
      1. `extract_auto(image_path)` — full-form detection of printed + handwritten +
         checkbox regions with spatial Key-Value pairing on ANY English form.
      2. `extract(payload)` — explicit bounding-box extraction from template payloads.
    """

    def __init__(
        self,
        config: Optional[ExtractorConfig] = None,
        ocr_engine_override: Optional[BaseOCREngine] = None,
    ):
        self.config = config or ExtractorConfig()
        self.ocr_engine_override = ocr_engine_override
        self.validator = FieldValidator(self.config)
        self.reviewer = SemanticReviewer(self.config)
        self.detector = FormLayoutDetector()

    def extract_auto(
        self,
        image_path: Union[str, Path],
        document_id: str = "auto_form",
        output_snippet_dir: Optional[Union[str, Path]] = None,
    ) -> ExtractionResult:
        """
        Detects BOTH printed labels and handwritten entries (plus checkboxes) on ANY
        English form, extracts text + confidence for every box, and pairs keys -> values.
        """
        t0 = time.perf_counter()
        img_path_str = str(image_path)
        img_bgr = self._load_image(img_path_str)
        img_h, img_w = img_bgr.shape[:2]

        snippet_dir = Path(output_snippet_dir or self.config.snippet_output_dir)
        snippet_dir.mkdir(parents=True, exist_ok=True)

        regions: List[DetectedRegion] = self.detector.detect_regions(img_bgr)
        ocr_engine = self.ocr_engine_override or get_ocr_engine(
            "english", self.config.model_dir, config=self.config
        )
        ocr_backend = (
            ocr_engine.active_engines_summary()
            if isinstance(ocr_engine, EnsembleRouterEngine)
            else type(ocr_engine).__name__
        )

        # Only run OCR on handwritten boxes + spatially nearby candidate printed keys
        # (avoids wasting minutes OCR'ing unrelated legal fine print on CPU)
        candidate_key_ids = self.detector.select_candidate_key_region_ids(regions, img_w, img_h)
        fast_printed_available = isinstance(ocr_engine, EnsembleRouterEngine) and (
            ocr_engine.tesseract.is_available or ocr_engine.paddle_en.is_available
        )

        # Preprocess active crops first so single-line TrOCR runs can be batched
        prepared_crops: Dict[str, np.ndarray] = {}
        for reg in regions:
            if reg.region_type == "checkbox":
                continue
            if reg.region_type == "printed" and not fast_printed_available and reg.region_id not in candidate_key_ids:
                continue
            x1, y1, x2, y2 = reg.bbox
            raw_crop = img_bgr[y1:y2, x1:x2]
            decombed = remove_combed_grid_lines(raw_crop) if reg.is_combed else raw_crop
            enhanced = normalize_shadow_and_contrast(decombed)
            cleaned = strip_borders_and_clean(enhanced)
            prepared_crops[reg.region_id] = cleaned

        # Pre-batch TrOCR when no Tesseract/PaddleOCR is available for maximum CPU throughput
        batched_trocr_results: Dict[str, tuple[str, float]] = {}
        if (
            self.ocr_engine_override is None
            and isinstance(ocr_engine, EnsembleRouterEngine)
            and ocr_engine.trocr.is_available
            and not ocr_engine.tesseract.is_available
            and not ocr_engine.paddle_en.is_available
        ):
            batch_ids: List[str] = []
            batch_imgs: List[np.ndarray] = []
            for reg in regions:
                if reg.region_id in prepared_crops and not reg.is_multiline and not is_blank_crop(prepared_crops[reg.region_id]):
                    batch_ids.append(reg.region_id)
                    batch_imgs.append(prepared_crops[reg.region_id])
            if batch_imgs:
                batch_out = ocr_engine.trocr.predict_batch(batch_imgs, batch_size=8)
                batched_trocr_results = dict(zip(batch_ids, batch_out))

        fields_out: List[ExtractedField] = []
        for reg in regions:
            x1, y1, x2, y2 = reg.bbox
            raw_crop = img_bgr[y1:y2, x1:x2]
            if reg.region_type == "checkbox":
                crop_to_save = raw_crop
                raw_text = reg.checkbox_state or "UNCHECKED"
                ocr_conf = reg.checkbox_conf
            elif reg.region_id not in prepared_crops:
                # Non-candidate boilerplate printed box: keep bbox for UI overlay without slow CPU OCR
                crop_to_save = raw_crop
                raw_text = ""
                ocr_conf = 1.0
            else:
                cleaned = prepared_crops[reg.region_id]
                crop_to_save = cleaned

                if is_blank_crop(cleaned):
                    raw_text, ocr_conf = "", 1.0
                elif reg.region_id in batched_trocr_results:
                    raw_text, ocr_conf = batched_trocr_results[reg.region_id]
                else:
                    raw_text, ocr_conf = self._run_ocr_on_crop(
                        ocr_engine,
                        cleaned,
                        lang="english",
                        expected_type=reg.expected_type,
                        is_multiline=reg.is_multiline,
                        region_type=reg.region_type,
                    )

            crop_path = save_snippet(
                crop_bgr=crop_to_save,
                output_dir=snippet_dir,
                field_id=reg.region_id,
                page_idx=1,
                doc_id=document_id,
            )
            reg.crop_path = crop_path
            reg.raw_text = raw_text
            reg.text = raw_text
            reg.confidence = ocr_conf

            val_detail = self.validator.validate(
                expected_type=reg.expected_type,
                raw_text=raw_text,
                lang="english",
            )
            comp_score = self._compute_composite(raw_text, ocr_conf, val_detail)
            status = self._classify_status(comp_score, val_detail)

            fields_out.append(
                ExtractedField(
                    field_id=reg.region_id,
                    label=reg.region_id,
                    region_type=reg.region_type,
                    expected_type=reg.expected_type,
                    raw_text=raw_text,
                    normalized_text=val_detail.normalized_text,
                    ocr_confidence=round(ocr_conf, 4),
                    rule_score=round(val_detail.rule_score, 4),
                    composite_confidence=comp_score,
                    status=status,
                    crop_path=crop_path,
                    bbox_pixels=reg.bbox,
                    norm_bbox=reg.norm_bbox,
                    is_combed=reg.is_combed,
                    validation_notes=list(val_detail.notes),
                    review_model="rule_fallback",
                )
            )

        # Pair printed labels (keys) with handwritten entries & checked checkboxes (values)
        raw_pairs: List[KeyValuePair] = self.detector.pair_regions(regions, img_w, img_h)

        # Re-validate each paired value using its inferred expected_type from the printed key
        kv_models: List[ExtractedKeyValuePair] = []
        auto_accept_count = 0
        review_count = 0
        low_conf_count = 0

        for p in raw_pairs:
            inferred_type, inferred_lang = infer_field_type_from_key(
                p.key_text, is_combed=(p.pairing_method == "combed_grid")
            )
            if p.pairing_method == "checkbox_option":
                inferred_type = "checkbox"
                inferred_lang = "english"

            # If digits type and dual-engine available, re-run specialized digit ensemble on value crop
            val_detail = self.validator.validate(
                expected_type=inferred_type,
                raw_text=p.raw_value_text,
                lang=inferred_lang,
            )
            comp_score = self._compute_composite(p.raw_value_text, p.value_confidence, val_detail)
            if p.key_region_id:
                comp_score = round(0.25 * p.key_confidence + 0.75 * comp_score, 4)
            status = self._classify_status(comp_score, val_detail)

            kv_models.append(
                ExtractedKeyValuePair(
                    pair_id=p.pair_id,
                    key_region_id=p.key_region_id,
                    value_region_id=p.value_region_id,
                    key_text=p.key_text,
                    value_text=val_detail.normalized_text or p.value_text,
                    raw_value_text=p.raw_value_text,
                    key_bbox=p.key_bbox,
                    value_bbox=p.value_bbox,
                    key_norm_bbox=p.key_norm_bbox,
                    value_norm_bbox=p.value_norm_bbox,
                    key_confidence=p.key_confidence,
                    value_confidence=p.value_confidence,
                    composite_confidence=comp_score,
                    pairing_method=p.pairing_method,
                    expected_type=inferred_type,
                    status=status,
                    key_crop_path=p.key_crop_path,
                    value_crop_path=p.value_crop_path,
                    validation_notes=list(val_detail.notes),
                    review_model="rule_fallback",
                )
            )

        if self.ocr_engine_override is None and kv_models:
            self._release_torch_cache()
            self.reviewer.review_kv_pairs_batch(kv_models)

        for kv in kv_models:
            if kv.status == FieldStatus.AUTO_ACCEPT:
                auto_accept_count += 1
            elif kv.status == FieldStatus.REVIEW:
                review_count += 1
            else:
                low_conf_count += 1

        now_iso = datetime.now(timezone.utc).isoformat()
        return ExtractionResult(
            document_id=document_id,
            timestamp=now_iso,
            mode="auto",
            ocr_backend=ocr_backend,
            elapsed_seconds=round(time.perf_counter() - t0, 2),
            total_fields=len(fields_out),
            total_kv_pairs=len(kv_models),
            auto_accept_count=auto_accept_count,
            review_count=review_count,
            low_confidence_count=low_conf_count,
            pages=[
                PageResult(
                    page_number=1,
                    image_path=img_path_str,
                    image_width=img_w,
                    image_height=img_h,
                    fields=fields_out,
                    kv_pairs=kv_models,
                )
            ],
        )

    def extract(
        self,
        payload: Union[Dict[str, Any], str, Path, ExtractionPayload],
    ) -> ExtractionResult:
        """Template-based extraction for predefined bounding box payloads."""
        parsed_payload = self._parse_payload(payload)
        snippet_dir = Path(parsed_payload.output_snippet_dir or self.config.snippet_output_dir)
        snippet_dir.mkdir(parents=True, exist_ok=True)

        pages_results: List[PageResult] = []
        total_fields = 0
        auto_accept_count = 0
        review_count = 0
        low_conf_count = 0

        for page in parsed_payload.pages:
            img_bgr = self._load_image(page.image_path)
            img_h, img_w = img_bgr.shape[:2]
            page_fields_out: List[ExtractedField] = []

            for field_cfg in page.fields:
                total_fields += 1
                etype_norm = field_cfg.expected_type.lower().strip()

                norm_bbox = normalize_coordinates(field_cfg.bbox, img_w, img_h)
                padded_bbox = apply_field_padding(
                    norm_bbox, img_w, img_h, lang=field_cfg.lang, config=self.config
                )
                px1, py1, px2, py2 = padded_bbox

                raw_crop = img_bgr[py1:py2, px1:px2]
                decombed_crop = remove_combed_grid_lines(raw_crop) if field_cfg.is_combed else raw_crop
                enhanced_crop = normalize_shadow_and_contrast(decombed_crop)
                cleaned_crop = strip_borders_and_clean(enhanced_crop)

                crop_path = save_snippet(
                    crop_bgr=cleaned_crop,
                    output_dir=snippet_dir,
                    field_id=field_cfg.field_id,
                    page_idx=page.page_number,
                    doc_id=parsed_payload.document_id,
                )

                engines_agreed = False
                if etype_norm == "checkbox":
                    raw_text, ocr_conf = detect_checkbox_state(raw_crop)
                elif is_blank_crop(cleaned_crop):
                    raw_text, ocr_conf = "", 1.0
                else:
                    ocr_engine = self.ocr_engine_override or get_ocr_engine(
                        field_cfg.lang, self.config.model_dir, config=self.config
                    )
                    raw_text, ocr_conf, engines_agreed = self._run_ocr_detailed(
                        ocr_engine,
                        cleaned_crop,
                        lang=field_cfg.lang,
                        expected_type=field_cfg.expected_type,
                        is_multiline=field_cfg.is_multiline,
                        region_type=field_cfg.region_type,
                    )

                val_detail = self.validator.validate(
                    expected_type=field_cfg.expected_type,
                    raw_text=raw_text,
                    custom_regex=field_cfg.custom_regex,
                    lang=field_cfg.lang,
                    engines_agreed=engines_agreed,
                )
                composite_score = self._compute_composite(raw_text, ocr_conf, val_detail)
                status = self._classify_status(composite_score, val_detail)

                page_fields_out.append(
                    ExtractedField(
                        field_id=field_cfg.field_id,
                        label=field_cfg.label or field_cfg.field_id,
                        region_type=field_cfg.region_type,
                        expected_type=field_cfg.expected_type,
                        raw_text=raw_text,
                        normalized_text=val_detail.normalized_text,
                        ocr_confidence=round(ocr_conf, 4),
                        rule_score=round(val_detail.rule_score, 4),
                        composite_confidence=composite_score,
                        status=status,
                        crop_path=crop_path,
                        bbox_pixels=[px1, py1, px2, py2],
                        norm_bbox=[round(px1 / img_w, 4), round(py1 / img_h, 4), round(px2 / img_w, 4), round(py2 / img_h, 4)],
                        is_combed=field_cfg.is_combed,
                        validation_notes=list(val_detail.notes),
                        review_model="rule_fallback",
                    )
                )

            if self.ocr_engine_override is None:
                self._release_torch_cache()
                self.reviewer.review_page_batch(page_fields_out)

            # Build KV-pair view for template mode as well so UI/API work uniformly
            kv_models = [
                ExtractedKeyValuePair(
                    pair_id=f"kv_{i:03d}",
                    key_region_id=None,
                    value_region_id=pf.field_id,
                    key_text=pf.label or pf.field_id,
                    value_text=pf.normalized_text,
                    raw_value_text=pf.raw_text,
                    key_bbox=None,
                    value_bbox=pf.bbox_pixels,
                    key_norm_bbox=None,
                    value_norm_bbox=pf.norm_bbox,
                    key_confidence=1.0,
                    value_confidence=pf.ocr_confidence,
                    composite_confidence=pf.composite_confidence,
                    pairing_method="template_box",
                    expected_type=pf.expected_type,
                    status=pf.status,
                    key_crop_path="",
                    value_crop_path=pf.crop_path,
                    validation_notes=list(pf.validation_notes),
                    review_model=pf.review_model or "rule_fallback",
                )
                for i, pf in enumerate(page_fields_out, start=1)
            ]

            for pf in page_fields_out:
                if pf.status == FieldStatus.AUTO_ACCEPT:
                    auto_accept_count += 1
                elif pf.status == FieldStatus.REVIEW:
                    review_count += 1
                else:
                    low_conf_count += 1

            pages_results.append(
                PageResult(
                    page_number=page.page_number,
                    image_path=page.image_path,
                    image_width=img_w,
                    image_height=img_h,
                    fields=page_fields_out,
                    kv_pairs=kv_models,
                )
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        return ExtractionResult(
            document_id=parsed_payload.document_id,
            timestamp=now_iso,
            mode="template",
            total_fields=total_fields,
            total_kv_pairs=sum(len(p.kv_pairs) for p in pages_results),
            auto_accept_count=auto_accept_count,
            review_count=review_count,
            low_confidence_count=low_conf_count,
            pages=pages_results,
        )

    def _run_ocr_on_crop(
        self,
        ocr_engine: BaseOCREngine,
        cleaned_crop: np.ndarray,
        lang: str,
        expected_type: str,
        is_multiline: bool,
        region_type: str,
    ) -> tuple[str, float]:
        txt, conf, _ = self._run_ocr_detailed(
            ocr_engine, cleaned_crop, lang, expected_type, is_multiline, region_type
        )
        return txt, conf

    def _run_ocr_detailed(
        self,
        ocr_engine: BaseOCREngine,
        cleaned_crop: np.ndarray,
        lang: str,
        expected_type: str,
        is_multiline: bool,
        region_type: str,
    ) -> tuple[str, float, bool]:
        def _infer(crop_img: np.ndarray) -> tuple[str, float, bool]:
            if isinstance(ocr_engine, EnsembleRouterEngine):
                return ocr_engine.predict_field_detailed(
                    crop_img,
                    lang=lang,
                    expected_type=expected_type,
                    is_multiline=is_multiline,
                    validator=self.validator,
                    region_type=region_type,
                )
            txt, prob = ocr_engine.predict(crop_img)
            return txt, prob, False

        if is_multiline:
            lines = detect_and_split_lines(cleaned_crop)
            line_texts: List[str] = []
            line_probs: List[float] = []
            for line_img, _ in lines:
                txt, prob, _ = _infer(line_img)
                if txt.strip():
                    line_texts.append(txt.strip())
                    line_probs.append(prob)
            raw_text = " ".join(line_texts)
            ocr_conf = float(np.mean(line_probs)) if line_probs else 0.40
            return raw_text, ocr_conf, False

        return _infer(cleaned_crop)

    def _compute_composite(
        self, raw_text: str, ocr_conf: float, val_detail: ValidationDetail
    ) -> float:
        if not raw_text.strip() or val_detail.status_override == FieldStatus.EMPTY:
            score = round(val_detail.rule_score, 4)
        else:
            score = round(
                max(0.0, min(1.0, (self.config.ocr_weight * ocr_conf) + (self.config.rule_weight * val_detail.rule_score))),
                4,
            )
        if val_detail.confidence_cap is not None:
            score = round(min(score, val_detail.confidence_cap), 4)
        return score

    def _classify_status(self, composite_score: float, val_detail: ValidationDetail) -> FieldStatus:
        if val_detail.status_override is not None:
            return val_detail.status_override
        if composite_score >= self.config.auto_accept_threshold and val_detail.is_valid:
            return FieldStatus.AUTO_ACCEPT
        if composite_score >= self.config.review_threshold:
            return FieldStatus.REVIEW
        return FieldStatus.LOW_CONFIDENCE

    @staticmethod
    def _release_torch_cache() -> None:
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _parse_payload(
        self, payload: Union[Dict[str, Any], str, Path, ExtractionPayload]
    ) -> ExtractionPayload:
        if isinstance(payload, ExtractionPayload):
            return payload
        if isinstance(payload, (str, Path)):
            path_obj = Path(payload)
            if path_obj.exists() and path_obj.is_file():
                with open(path_obj, "r", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                data = json.loads(str(payload))
            return ExtractionPayload.model_validate(data)
        if isinstance(payload, dict):
            return ExtractionPayload.model_validate(payload)
        raise ValueError(f"Unsupported payload type: {type(payload)}")

    def _load_image(self, img_path_str: str) -> np.ndarray:
        img_path = Path(img_path_str)
        if not img_path.exists():
            raise FileNotFoundError(f"Form image file not found: {img_path_str}")
        img = cv2.imread(str(img_path))
        if img is None:
            data = np.fromfile(str(img_path), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not decode image at: {img_path_str}")
        return img
