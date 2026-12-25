"""
doc_extractor.validator
~~~~~~~~~~~~~~~~~~~~~~~
Deterministic English-only accuracy guardrails: context-aware digit confusion repair,
Verhoeff 12-digit ID checksum validation, date/phone/email/PIN normalization,
alphabetic enforcement, and optional reference fuzzy matching.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

try:
    from rapidfuzz import fuzz, process
    _HAS_RAPIDFUZZ = True
except ImportError:
    fuzz = None
    process = None
    _HAS_RAPIDFUZZ = False

from .config import ADMIN_SUFFIXES, ExtractorConfig, FieldStatus

# Strict numeric-only confusion mapping (ONLY applied to phone, aadhaar, pincode, date, digits)
STRICT_NUMERIC_CONFUSION: Dict[str, str] = {
    "O": "0", "o": "0", "Q": "0", "D": "0",
    "I": "1", "l": "1", "i": "1", "|": "1", "!": "1", "]": "1", "[": "1", "(": "1", ")": "1",
    "Z": "2", "z": "2",
    "S": "5", "s": "5", "$": "5",
    "b": "6", "G": "6",
    "T": "7",
    "B": "8",
    "g": "9", "q": "9",
}


def repair_digits(text: str, strict_numeric: bool = True) -> str:
    """
    Normalizes Unicode (NFKC) and repairs visual letter/digit confusions when strict_numeric is True.
    Protects valid letters in alphanumeric strings (e.g. Survey No '142/2B' is preserved).
    """
    if not text:
        return ""

    norm = unicodedata.normalize("NFKC", text)
    if not strict_numeric:
        return norm

    chars = list(norm)
    for i, c in enumerate(chars):
        if c in STRICT_NUMERIC_CONFUSION:
            chars[i] = STRICT_NUMERIC_CONFUSION[c]
    return "".join(chars)


# ---------------------------------------------------------------------------
# Verhoeff Algorithm for 12-Digit Aadhaar Checksum Validation
# ---------------------------------------------------------------------------

_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]

_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]

_VERHOEFF_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def validate_verhoeff(number_str: str) -> bool:
    """Validates a 12-digit number against the Verhoeff D8 checksum algorithm."""
    clean_digits = "".join(filter(str.isdigit, number_str))
    if len(clean_digits) != 12:
        return False

    c = 0
    for i, digit in enumerate(reversed(clean_digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(digit)]]

    return c == 0


def generate_verhoeff_checksum(num_11_digits: str) -> int:
    """Helper to generate the 12th Verhoeff checksum digit for testing."""
    clean = "".join(filter(str.isdigit, num_11_digits))
    c = 0
    for i, digit in enumerate(reversed(clean)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(digit)]]
    return _VERHOEFF_INV[c]


@dataclass
class ValidationDetail:
    normalized_text: str
    rule_score: float
    is_valid: bool
    notes: List[str] = field(default_factory=list)
    transliterated: Optional[str] = None
    status_override: Optional[FieldStatus] = None
    confidence_cap: Optional[float] = None
    review_flags: List[str] = field(default_factory=list)


class FieldValidator:
    """Rule-based validation engine for English form fields."""

    def __init__(self, config: Optional[ExtractorConfig] = None):
        self.config = config or ExtractorConfig()

    def validate(
        self,
        expected_type: str,
        raw_text: str,
        custom_regex: Optional[str] = None,
        lang: str = "english",
        engines_agreed: bool = False,
    ) -> ValidationDetail:
        """Validates and normalizes raw English/numeric OCR text according to expected_type."""
        raw_clean = unicodedata.normalize("NFKC", raw_text).strip()
        etype = expected_type.lower().strip()

        if not raw_clean:
            return ValidationDetail(
                normalized_text="",
                rule_score=0.20,
                is_valid=False,
                notes=["Blank or unfilled field"],
            )

        if etype == "checkbox":
            val = raw_clean.upper()
            return ValidationDetail(
                normalized_text=val if val in ("CHECKED", "UNCHECKED") else raw_clean,
                rule_score=1.0 if val in ("CHECKED", "UNCHECKED") else 0.50,
                is_valid=val in ("CHECKED", "UNCHECKED"),
            )
        if etype in ("phone", "mobile"):
            return self._validate_phone(raw_clean, engines_agreed=engines_agreed)
        if etype == "aadhaar":
            return self._validate_aadhaar(raw_clean, engines_agreed=engines_agreed)
        if etype == "pincode":
            return self._validate_pincode(raw_clean, engines_agreed=engines_agreed)
        if etype == "date":
            return self._validate_date(raw_clean, engines_agreed=engines_agreed)
        if etype == "digits":
            return self._validate_strict_digits(raw_clean, engines_agreed=engines_agreed)
        if etype == "email":
            return self._validate_email(raw_clean)
        if etype in ("survey_no", "survey_number"):
            return self._validate_survey_no(raw_clean)
        if etype in ("house_no", "street_address", "alphanumeric"):
            return self._validate_alphanumeric_address(raw_clean)
        if etype == "person_name":
            return self._validate_person_name(raw_clean)
        if etype == "district" and self.config.districts:
            return self._validate_reference_list(raw_clean, self.config.districts, "District")
        if etype == "state" and self.config.states:
            return self._validate_reference_list(raw_clean, self.config.states, "State")
        if custom_regex:
            return self._validate_custom_regex(raw_clean, custom_regex)
        return self._validate_generic_english_text(raw_clean)

    @staticmethod
    def _has_illegal_numeric_chars(raw: str, allow_slash_dash: bool = False) -> bool:
        nfkc = unicodedata.normalize("NFKC", raw)
        allowed = r"[0-9\s/-]" if allow_slash_dash else r"[0-9\s]"
        stripped = re.sub(allowed, "", nfkc)
        return bool(stripped)

    def _apply_numeric_repair_penalty(
        self, detail: ValidationDetail, raw: str, engines_agreed: bool, allow_slash_dash: bool = False
    ) -> ValidationDetail:
        if not engines_agreed and self._has_illegal_numeric_chars(raw, allow_slash_dash=allow_slash_dash):
            detail.confidence_cap = 0.84
            detail.review_flags.append("REPAIRED_ILLEGAL_SYMBOLS")
            detail.notes.append("Confidence capped <= 0.84 due to illegal symbol repair without dual-engine agreement")
        return detail

    def _validate_phone(self, raw: str, engines_agreed: bool = False) -> ValidationDetail:
        repaired = repair_digits(raw, strict_numeric=True)
        digits = "".join(filter(str.isdigit, repaired))
        notes: List[str] = []

        if re.match(r"^[6-9]\d{9}$", digits) or len(digits) == 10:
            if digits != raw:
                notes.append(f"Repaired OCR noise: '{raw}' -> '{digits}'")
            return self._apply_numeric_repair_penalty(
                ValidationDetail(normalized_text=digits, rule_score=1.0, is_valid=True, notes=notes),
                raw, engines_agreed,
            )

        if len(digits) == 12 and digits.startswith("91") and digits[2] in "6789":
            norm = digits[2:]
            notes.append("Stripped '91' country code")
            return self._apply_numeric_repair_penalty(
                ValidationDetail(normalized_text=norm, rule_score=0.95, is_valid=True, notes=notes),
                raw, engines_agreed,
            )

        notes.append(f"Invalid phone format (got {len(digits)} digits)")
        return ValidationDetail(normalized_text=digits or raw, rule_score=0.30, is_valid=False, notes=notes)

    def _validate_aadhaar(self, raw: str, engines_agreed: bool = False) -> ValidationDetail:
        repaired = repair_digits(raw, strict_numeric=True)
        digits = "".join(filter(str.isdigit, repaired))
        notes: List[str] = []

        if not re.match(r"^\d{12}$", digits):
            notes.append(f"Aadhaar must be 12 digits (found {len(digits)})")
            return ValidationDetail(normalized_text=digits or raw, rule_score=0.20, is_valid=False, notes=notes)

        formatted = f"{digits[:4]} {digits[4:8]} {digits[8:]}"
        if validate_verhoeff(digits):
            notes.append("Repaired digit confusion; Verhoeff checksum valid" if digits != raw else "Verhoeff checksum valid")
            return self._apply_numeric_repair_penalty(
                ValidationDetail(normalized_text=formatted, rule_score=1.0, is_valid=True, notes=notes),
                raw, engines_agreed,
            )

        notes.append("Verhoeff checksum FAILED")
        return ValidationDetail(normalized_text=formatted, rule_score=0.45, is_valid=False, notes=notes)

    def _validate_pincode(self, raw: str, engines_agreed: bool = False) -> ValidationDetail:
        repaired = repair_digits(raw, strict_numeric=True)
        digits = "".join(filter(str.isdigit, repaired))
        notes: List[str] = []

        if re.match(r"^[1-9]\d{5}$", digits) or re.match(r"^\d{5}$", digits):
            if digits != raw:
                notes.append(f"Repaired PIN/ZIP noise: '{raw}' -> '{digits}'")
            return self._apply_numeric_repair_penalty(
                ValidationDetail(normalized_text=digits, rule_score=1.0, is_valid=True, notes=notes),
                raw, engines_agreed,
            )

        notes.append(f"Invalid postal/PIN code (got '{digits or raw}')")
        return ValidationDetail(normalized_text=digits or raw, rule_score=0.30, is_valid=False, notes=notes)

    def _validate_strict_digits(self, raw: str, engines_agreed: bool = False) -> ValidationDetail:
        repaired = repair_digits(raw, strict_numeric=True)
        digits = "".join(filter(str.isdigit, repaired))
        if digits:
            return self._apply_numeric_repair_penalty(
                ValidationDetail(normalized_text=digits, rule_score=0.95, is_valid=True),
                raw, engines_agreed,
            )
        return ValidationDetail(normalized_text=raw, rule_score=0.25, is_valid=False, notes=["No valid digits found"])

    def _validate_date(self, raw: str, engines_agreed: bool = False) -> ValidationDetail:
        placeholder_check = re.sub(r"[^a-z]", "", raw.lower())
        if placeholder_check in {"ddmmyyyy", "dmy", "ddmm", "yyyymmdd", "ddmmyy", "mmddyyyy"}:
            return ValidationDetail(
                normalized_text="",
                rule_score=0.20,
                is_valid=False,
                status_override=FieldStatus.EMPTY,
                notes=[f"Filtered printed date placeholder watermark ('{raw}')"],
            )

        repaired = repair_digits(raw, strict_numeric=True)
        match = re.match(r"^(\d{1,2})[\/\-\.\s]+(\d{1,2})[\/\-\.\s]+(\d{4})$", repaired)
        if match:
            day, month, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
            if 1 <= day <= 31 and 1 <= month <= 12 and 1900 <= year <= 2099:
                formatted = f"{day:02d}/{month:02d}/{year:04d}"
                return self._apply_numeric_repair_penalty(
                    ValidationDetail(normalized_text=formatted, rule_score=1.0, is_valid=True),
                    raw, engines_agreed, allow_slash_dash=True,
                )

        # Compact 8-digit date (e.g. 15082004 -> 15/08/2004)
        compact = "".join(filter(str.isdigit, repaired))
        if len(compact) == 8:
            day, month, year = int(compact[:2]), int(compact[2:4]), int(compact[4:])
            if 1 <= day <= 31 and 1 <= month <= 12 and 1900 <= year <= 2099:
                formatted = f"{day:02d}/{month:02d}/{year:04d}"
                return self._apply_numeric_repair_penalty(
                    ValidationDetail(normalized_text=formatted, rule_score=0.95, is_valid=True),
                    raw, engines_agreed, allow_slash_dash=True,
                )

        return ValidationDetail(
            normalized_text=raw,
            rule_score=0.35,
            is_valid=False,
            notes=["Unrecognized date format (expected DD/MM/YYYY)"],
        )

    def _validate_email(self, raw: str) -> ValidationDetail:
        cleaned = raw.strip().lower()
        cleaned = re.sub(r"\(\s*a\s*\)", "@", cleaned)
        cleaned = re.sub(r"\s+at\s+(?=(?:gmail|yahoo|outlook|hotmail|rediffmail)\.)", "@", cleaned)
        cleaned = re.sub(r"\s*@\s*", "@", cleaned)
        cleaned = re.sub(r"\s*\.\s*", ".", cleaned)
        cleaned = re.sub(r"\s+", "", cleaned)
        if re.match(r"^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}$", cleaned):
            return ValidationDetail(normalized_text=cleaned, rule_score=1.0, is_valid=True)
        return ValidationDetail(
            normalized_text=cleaned,
            rule_score=0.35,
            is_valid=False,
            notes=["Invalid email format"],
        )

    def _validate_alphanumeric_address(self, raw: str) -> ValidationDetail:
        cleaned = re.sub(r"[^\w\s/\-,.\#:]", "", raw).strip()
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        is_ok = len(cleaned) >= 1
        return ValidationDetail(
            normalized_text=cleaned,
            rule_score=0.90 if is_ok else 0.30,
            is_valid=is_ok,
        )

    def _validate_person_name(self, raw: str) -> ValidationDetail:
        notes: List[str] = []
        no_digits = re.sub(r"[0-9]+", "", raw)
        if no_digits != raw:
            notes.append("Stripped digits under alphabetic name rule")
        cleaned = re.sub(r"[^A-Za-z\s.\-']", "", no_digits)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        is_ok = len(cleaned) > 1
        return ValidationDetail(
            normalized_text=cleaned or raw,
            rule_score=0.90 if is_ok else 0.45,
            is_valid=is_ok,
            notes=notes,
        )

    def _validate_survey_no(self, raw: str) -> ValidationDetail:
        repaired = repair_digits(raw, strict_numeric=False)
        repaired = re.sub(r"\s+", "", repaired)
        if re.match(r"^\d+([\/\\-]\d+)?[A-Za-z]?(\*\d+)?$", repaired):
            return ValidationDetail(normalized_text=repaired, rule_score=0.95, is_valid=True)
        return ValidationDetail(normalized_text=raw, rule_score=0.60, is_valid=True, notes=["Non-standard ID format"])

    def _clean_administrative_name(self, raw: str) -> str:
        text = f" {raw.strip()} "
        for suffix in ADMIN_SUFFIXES:
            pattern = re.compile(rf"(?:\s+|^){re.escape(suffix)}(?:\s+|$)", re.IGNORECASE)
            text = pattern.sub(" ", text)
        return text.strip(",.- ")

    def _validate_reference_list(
        self, raw: str, canonical_list: List[str], entity_type: str
    ) -> ValidationDetail:
        cleaned = self._clean_administrative_name(re.sub(r"[^A-Za-z\s.\-']", "", raw))
        if not cleaned:
            return ValidationDetail(normalized_text=raw, rule_score=0.20, is_valid=False, notes=["Empty entity name"])

        for item in canonical_list:
            if item.lower() == cleaned.lower():
                return ValidationDetail(normalized_text=item, rule_score=1.0, is_valid=True)

        best_match: Optional[Tuple[str, float]] = None
        if _HAS_RAPIDFUZZ and process is not None:
            m = process.extractOne(cleaned, canonical_list, scorer=fuzz.token_sort_ratio)
            if m:
                best_match = (str(m[0]), float(m[1]))
        else:
            scored = [
                (item, difflib.SequenceMatcher(None, cleaned.lower(), item.lower()).ratio() * 100.0)
                for item in canonical_list
            ]
            if scored:
                best_match = max(scored, key=lambda x: x[1])

        if best_match and best_match[1] >= 85.0:
            notes = [f"Auto-corrected {entity_type} from '{cleaned}' to '{best_match[0]}' ({best_match[1]:.1f}%)"]
            return ValidationDetail(normalized_text=best_match[0], rule_score=1.0, is_valid=True, notes=notes)

        return ValidationDetail(normalized_text=cleaned or raw, rule_score=0.80, is_valid=True)

    def _validate_custom_regex(self, raw: str, regex_pattern: str) -> ValidationDetail:
        try:
            if re.match(regex_pattern, raw):
                return ValidationDetail(normalized_text=raw, rule_score=1.0, is_valid=True)
            return ValidationDetail(
                normalized_text=raw,
                rule_score=0.40,
                is_valid=False,
                notes=[f"Failed custom regex '{regex_pattern}'"],
            )
        except Exception as e:
            return ValidationDetail(normalized_text=raw, rule_score=0.50, is_valid=False, notes=[f"Regex error: {e}"])

    def _validate_generic_english_text(self, raw: str) -> ValidationDetail:
        cleaned = re.sub(r"\s{2,}", " ", raw).strip()
        rule_score = 0.85 if len(cleaned) > 1 else 0.40
        return ValidationDetail(normalized_text=cleaned, rule_score=rule_score, is_valid=len(cleaned) >= 1)
