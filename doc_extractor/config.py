"""
doc_extractor.config
~~~~~~~~~~~~~~~~~~~~
Central configuration, confidence thresholds, padding ratios, and English
post-processing rules for SpecForm offline Document AI.
"""

from __future__ import annotations

import shutil
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class FieldStatus(str, Enum):
    """Calibrated confidence status for human-in-the-loop review gating."""
    AUTO_ACCEPT = "AUTO_ACCEPT"
    REVIEW = "REVIEW"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    EMPTY = "EMPTY"


# Administrative suffixes to strip during location normalization
ADMIN_SUFFIXES: List[str] = [
    "taluk", "taluka", "tq", "district", "dist", "village",
    "tehsil", "mandal", "city", "town", "state", "ut",
]

# Common English honorific prefixes
HONORIFIC_PREFIXES: List[str] = [
    "mr", "mrs", "ms", "dr", "prof", "shri", "smt", "sri", "kumari", "kum",
]


def _default_tesseract_cmd() -> Optional[str]:
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"D:\Tesseract-OCR\tesseract.exe",
    ):
        if Path(candidate).exists():
            return candidate
    return None


def _default_tessdata_dir() -> Optional[str]:
    cmd = _default_tesseract_cmd()
    if cmd:
        tessdata = Path(cmd).parent / "tessdata"
        if tessdata.exists():
            return str(tessdata)
    return None


class ExtractorConfig(BaseModel):
    """Runtime configuration for SpecForm English Document Extraction Engine."""

    # Confidence Thresholds
    auto_accept_threshold: float = Field(
        default=0.85,
        description="Composite score >= threshold is classified as AUTO_ACCEPT.",
    )
    review_threshold: float = Field(
        default=0.60,
        description="Composite score between review and auto_accept is REVIEW; below is LOW_CONFIDENCE.",
    )

    # Composite Score Weights (must sum to 1.0)
    ocr_weight: float = Field(
        default=0.65,
        description="Weight given to raw OCR token / sequence probabilities.",
    )
    rule_weight: float = Field(
        default=0.35,
        description="Weight given to deterministic rule validation / checksum match.",
    )

    # Token Probability Calibration Weight
    min_token_prob_weight: float = Field(
        default=0.30,
        description="Weight of minimum token confidence when computing composite OCR score.",
    )

    # Bounding Box Padding Ratios (English / Digits)
    default_padding_top: float = Field(default=0.08, description="Top padding ratio for text/numeric fields.")
    default_padding_bottom: float = Field(default=0.08, description="Bottom padding ratio for text/numeric fields.")
    default_padding_horizontal: float = Field(default=0.08, description="Horizontal padding ratio for text/numeric fields.")

    # Model & Asset Paths
    model_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent / "models",
        description="Base directory containing cached offline model weights.",
    )
    hf_cache_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent / "models" / "hf_cache",
        description="Local HuggingFace cache directory for TrOCR weights.",
    )
    paddle_model_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent / "models" / "paddle_cache",
        description="Local PaddleOCR model cache directory.",
    )
    snippet_output_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "data" / "snippets",
        description="Directory where cropped field snippets are persisted for UI verification.",
    )

    # Multi-Engine English OCR Configuration
    trocr_model_name: str = Field(
        default="microsoft/trocr-base-handwritten",
        description="HuggingFace TrOCR model ID for English handwriting.",
    )
    trocr_printed_model_name: str = Field(
        default="microsoft/trocr-base-printed",
        description="HuggingFace TrOCR model ID for printed English labels when Tesseract is unavailable.",
    )
    trocr_num_beams: int = Field(
        default=4,
        description="Beam search width for PyTorch TrOCR decoding.",
    )
    trocr_max_new_tokens: int = Field(
        default=64,
        description="Maximum generated tokens per field crop in TrOCR.",
    )
    paddle_lang: str = Field(
        default="en",
        description="PaddleOCR language code ('en').",
    )
    tesseract_cmd: Optional[str] = Field(
        default_factory=_default_tesseract_cmd,
        description="Path to local Tesseract OCR executable (auto-detected if on PATH).",
    )
    tesseract_tessdata_dir: Optional[str] = Field(
        default_factory=_default_tessdata_dir,
        description="Path to local Tesseract tessdata directory.",
    )
    fallback_confidence_threshold: float = Field(
        default=0.70,
        description="Primary OCR confidence below this threshold triggers secondary fallback engine.",
    )
    english_retry_threshold: float = Field(
        default=0.65,
        description="English TrOCR confidence below this threshold triggers +15% padded retry.",
    )
    use_gpu: bool = Field(
        default=True,
        description="Automatically use CUDA GPU if available, falling back to CPU.",
    )
    offline_mode: bool = Field(
        default=False,
        description="If True, strictly restricts HuggingFace/Paddle loaders to local_files_only=True.",
    )

    # Local Ollama Reviewer Configuration (English-Only)
    ollama_base_url: str = Field(
        default="http://127.0.0.1:11434",
        description="Local Ollama REST API base URL.",
    )
    ollama_model: str = Field(
        default="gemma3:4b",
        description="Local Ollama model for English OCR cleanup and key-value verification.",
    )
    enable_llm_reviewer: bool = Field(
        default=True,
        description="Enable local Ollama semantic verification (degrades gracefully if Ollama is stopped).",
    )
    ollama_timeout_seconds: float = Field(
        default=90.0,
        description="HTTP timeout for local Ollama /api/generate calls.",
    )

    # Optional Reference Lists (for optional fuzzy matching)
    districts: List[str] = Field(default_factory=list)
    states: List[str] = Field(default_factory=list)

    class Config:
        arbitrary_types_allowed = True


# ---------------------------------------------------------------------------
# Optional Election Commission of India Form-6 English Preset Schema
# ---------------------------------------------------------------------------
FORM6_PRESET_FIELDS: List[Dict[str, object]] = [
    {"field_id": "form6_new_voter_cb", "label": "1. New Voter Checkbox", "expected_type": "checkbox", "lang": "english", "is_combed": False, "bbox": [0.08, 0.12, 0.11, 0.15]},
    {"field_id": "form6_name_en", "label": "1(b). Applicant Name (English)", "expected_type": "person_name", "lang": "english", "is_combed": True, "bbox": [0.22, 0.26, 0.85, 0.31]},
    {"field_id": "form6_relative_name_en", "label": "2(b). Relative Name (English)", "expected_type": "person_name", "lang": "english", "is_combed": True, "bbox": [0.22, 0.39, 0.85, 0.44]},
    {"field_id": "form6_mobile", "label": "3. Mobile Number", "expected_type": "phone", "lang": "digits", "is_combed": True, "bbox": [0.22, 0.46, 0.60, 0.50]},
    {"field_id": "form6_email", "label": "4. Email ID", "expected_type": "email", "lang": "english", "is_combed": False, "bbox": [0.22, 0.51, 0.78, 0.55]},
    {"field_id": "form6_aadhaar", "label": "5. Aadhaar Number (12-digit)", "expected_type": "aadhaar", "lang": "digits", "is_combed": True, "bbox": [0.22, 0.57, 0.68, 0.61]},
    {"field_id": "form6_dob", "label": "6. Date of Birth (DD/MM/YYYY)", "expected_type": "date", "lang": "digits", "is_combed": True, "bbox": [0.22, 0.63, 0.52, 0.67]},
    {"field_id": "form6_gender_male_cb", "label": "7(a). Gender Male Checkbox", "expected_type": "checkbox", "lang": "english", "is_combed": False, "bbox": [0.22, 0.69, 0.25, 0.72]},
    {"field_id": "form6_gender_female_cb", "label": "7(b). Gender Female Checkbox", "expected_type": "checkbox", "lang": "english", "is_combed": False, "bbox": [0.35, 0.69, 0.38, 0.72]},
    {"field_id": "form6_house_no", "label": "8(a). House / Building No.", "expected_type": "house_no", "lang": "english", "is_combed": False, "bbox": [0.22, 0.74, 0.48, 0.78]},
    {"field_id": "form6_street", "label": "8(b). Street / Area / Locality", "expected_type": "street_address", "lang": "english", "is_combed": False, "bbox": [0.50, 0.74, 0.88, 0.78]},
    {"field_id": "form6_village", "label": "8(c). Village / Town", "expected_type": "village", "lang": "english", "is_combed": False, "bbox": [0.22, 0.79, 0.52, 0.83]},
    {"field_id": "form6_district", "label": "8(e). District", "expected_type": "district", "lang": "english", "is_combed": False, "bbox": [0.22, 0.84, 0.52, 0.88]},
    {"field_id": "form6_pincode", "label": "8(f). PIN Code", "expected_type": "pincode", "lang": "digits", "is_combed": True, "bbox": [0.54, 0.84, 0.76, 0.88]},
    {"field_id": "form6_state", "label": "8(g). State", "expected_type": "state", "lang": "english", "is_combed": False, "bbox": [0.22, 0.89, 0.52, 0.93]},
]


def get_form6_preset_fields() -> List[Dict[str, object]]:
    """Returns a deep copy of the English Form-6 preset field schema."""
    return [dict(item) for item in FORM6_PRESET_FIELDS]
