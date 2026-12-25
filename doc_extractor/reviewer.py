"""
doc_extractor.reviewer
~~~~~~~~~~~~~~~~~~~~~~
Stage 4: English-Only Semantic & Key-Value Verification via Local Ollama (`gemma3:4b`).
Probes `/api/tags` on startup and degrades gracefully to `rule_fallback` if Ollama is stopped.
"""

from __future__ import annotations

import json
import logging
import unicodedata
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from .config import ExtractorConfig, FieldStatus

logger = logging.getLogger("doc_extractor.reviewer")


@dataclass
class ReviewOutcome:
    """Result returned by SemanticReviewer.review_field()."""
    cleaned_text: str
    review_model: str  # e.g. "gemma3:4b" or "rule_fallback"
    status_override: Optional[FieldStatus] = None
    notes: List[str] = field(default_factory=list)


class SemanticReviewer:
    """
    Post-OCR English semantic reviewer powered by local Ollama (`http://127.0.0.1:11434`).
    Verifies both template-based extracted fields and auto-detected Key-Value pairs.
    """

    STRICT_NUMERIC_TYPES = {"phone", "mobile", "aadhaar", "pincode", "date", "digits", "checkbox"}

    def __init__(self, config: Optional[ExtractorConfig] = None):
        self.config = config or ExtractorConfig()
        self.available_models: Set[str] = set()
        self.ollama_alive: bool = False
        self._probe_ollama()

    def _probe_ollama(self) -> None:
        if not self.config.enable_llm_reviewer:
            return
        url = f"{self.config.ollama_base_url.rstrip('/')}/api/tags"
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                for m in data.get("models", []):
                    name = str(m.get("name") or m.get("model") or "").strip()
                    if name:
                        self.available_models.add(name)
                        self.available_models.add(name.split(":")[0])
                self.ollama_alive = True
        except Exception as e:
            self.ollama_alive = False
            self.available_models.clear()
            logger.debug(f"[Ollama] /api/tags probe failed ({url}): {e}")

    def _has_model(self, model_name: str) -> bool:
        if not self.ollama_alive:
            return False
        return model_name in self.available_models or model_name.split(":")[0] in self.available_models

    def _call_ollama_json(
        self, model: str, prompt: str, num_predict: int = 512
    ) -> Optional[Dict[str, Any]]:
        url = f"{self.config.ollama_base_url.rstrip('/')}/api/generate"
        payload = json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "format": "json",
                "stream": False,
                "keep_alive": "30m",
                "options": {
                    "temperature": 0.0,
                    "num_ctx": 1536,
                    "num_predict": num_predict,
                },
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.ollama_timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                raw_response = (body.get("response") or "").strip()
                if not raw_response:
                    return None
                return json.loads(raw_response)
        except Exception as e:
            logger.warning(f"[Ollama] /api/generate failed ({model} @ {url}): {e}")
            return None

    def review_field(
        self,
        expected_type: str,
        lang: str,
        raw_text: str,
        normalized_text: str,
        status: FieldStatus,
    ) -> ReviewOutcome:
        etype = expected_type.lower().strip()
        if not normalized_text.strip() or status == FieldStatus.EMPTY or etype in self.STRICT_NUMERIC_TYPES:
            return ReviewOutcome(cleaned_text=normalized_text, review_model="rule_fallback")

        model = self.config.ollama_model
        if not self._has_model(model):
            return ReviewOutcome(cleaned_text=normalized_text, review_model="rule_fallback")

        if status in (FieldStatus.LOW_CONFIDENCE, FieldStatus.REVIEW) or etype in (
            "street_address",
            "english_text",
            "person_name",
            "house_no",
        ):
            return self._review_english_llm(model, etype, normalized_text)

        return ReviewOutcome(cleaned_text=normalized_text, review_model="rule_fallback")

    def review_page_batch(self, fields_out: List[Any]) -> None:
        """
        Sends all non-empty reviewable English fields on a page in a single batched
        JSON request to local Ollama (`gemma3:4b`) to clean OCR artifacts without inventing text.
        """
        reviewable = [
            pf for pf in fields_out
            if pf.normalized_text.strip()
            and pf.status != FieldStatus.EMPTY
            and pf.expected_type.lower().strip() not in self.STRICT_NUMERIC_TYPES
        ]
        if not reviewable:
            return

        model = self.config.ollama_model or "gemma3:4b"
        if not self._has_model(model):
            return

        payload_items = [
            {
                "field_id": pf.field_id,
                "label": pf.label,
                "expected_type": pf.expected_type,
                "text": pf.normalized_text,
            }
            for pf in reviewable
        ]
        prompt = (
            "You are an offline English OCR post-processor for scanned paper forms.\n"
            f"Input fields JSON: {json.dumps(payload_items, ensure_ascii=False)}\n"
            "Rules:\n"
            "1. Clean obvious OCR punctuation/spacing artifacts (e.g., stray trailing dots or stray quotes).\n"
            "2. Do NOT invent or hallucinate names, numbers, or addresses not present in the OCR text.\n"
            "3. If a field is unrecoverable gibberish, set is_valid=false.\n"
            'Respond ONLY with strict JSON mapping each field_id to {"corrected_text": "...", "is_valid": true}.'
        )
        parsed = self._call_ollama_json(model, prompt, num_predict=512)
        if not isinstance(parsed, dict):
            return

        for pf in reviewable:
            entry = parsed.get(pf.field_id)
            if not isinstance(entry, dict):
                pf.review_model = model
                continue
            is_valid = bool(entry.get("is_valid", True))
            raw_cand = entry.get("corrected_text") or entry.get("cleaned_text") or pf.normalized_text
            cand_str = unicodedata.normalize("NFKC", str(raw_cand)).strip()

            pf.review_model = model
            if not is_valid:
                pf.status = FieldStatus.LOW_CONFIDENCE
                pf.validation_notes.append(f"[{model}] Flagged invalid/unrecoverable English OCR text")
            elif cand_str and cand_str != pf.normalized_text:
                pf.validation_notes.append(f"[{model}] Refined field: '{pf.normalized_text}' -> '{cand_str}'")
                pf.normalized_text = cand_str

    def review_kv_pairs_batch(self, kv_pairs: List[Any]) -> None:
        """
        Reviews extracted printed-key / handwritten-value pairs in one Ollama JSON call
        to tidy OCR label artifacts and value spacing while preserving numeric digits.
        """
        reviewable = [
            p for p in kv_pairs
            if p.value_text.strip() and p.expected_type not in self.STRICT_NUMERIC_TYPES
        ]
        if not reviewable:
            return

        model = self.config.ollama_model or "gemma3:4b"
        if not self._has_model(model):
            return

        items = [
            {"pair_id": p.pair_id, "key": p.key_text, "value": p.value_text, "type": p.expected_type}
            for p in reviewable
        ]
        prompt = (
            "You are an offline English form Key-Value OCR post-processor.\n"
            f"Input pairs JSON: {json.dumps(items, ensure_ascii=False)}\n"
            "Rules:\n"
            "1. Clean obvious OCR noise in `key` and `value` (stray punctuation, broken spaces).\n"
            "2. Do NOT invent new information not supported by the OCR text.\n"
            "3. Set is_valid=false only if `value` is unrecoverable gibberish.\n"
            'Respond ONLY with strict JSON mapping each pair_id to {"key": "...", "value": "...", "is_valid": true}.'
        )
        parsed = self._call_ollama_json(model, prompt, num_predict=512)
        if not isinstance(parsed, dict):
            return

        for p in reviewable:
            entry = parsed.get(p.pair_id)
            if not isinstance(entry, dict):
                p.review_model = model
                continue
            p.review_model = model
            new_key = unicodedata.normalize("NFKC", str(entry.get("key") or p.key_text)).strip()
            new_val = unicodedata.normalize("NFKC", str(entry.get("value") or p.value_text)).strip()
            if new_key:
                p.key_text = new_key
            if not bool(entry.get("is_valid", True)):
                p.status = FieldStatus.LOW_CONFIDENCE
                p.validation_notes.append(f"[{model}] Flagged unrecoverable value")
            elif new_val and new_val != p.value_text:
                p.validation_notes.append(f"[{model}] Refined value: '{p.value_text}' -> '{new_val}'")
                p.value_text = new_val

    def _review_english_llm(
        self, model: str, etype: str, normalized_text: str
    ) -> ReviewOutcome:
        prompt = (
            "You are an English OCR post-processor for scanned forms.\n"
            f"Field type: {etype}\n"
            f"OCR text: {normalized_text}\n"
            "Rules:\n"
            "1. Clean obvious OCR character noise or spacing errors.\n"
            "2. Do NOT invent or hallucinate new words or numbers.\n"
            "3. If the text is unrecoverable gibberish, set is_plausible=false.\n"
            'Respond ONLY with JSON: {"cleaned_text": "...", "is_plausible": true}'
        )
        parsed = self._call_ollama_json(model, prompt)
        if not isinstance(parsed, dict):
            return ReviewOutcome(cleaned_text=normalized_text, review_model="rule_fallback")

        is_plausible = bool(parsed.get("is_plausible", True))
        candidate = unicodedata.normalize("NFKC", str(parsed.get("cleaned_text") or normalized_text)).strip()
        notes: List[str] = []
        status_override: Optional[FieldStatus] = None

        if not is_plausible:
            status_override = FieldStatus.LOW_CONFIDENCE
            notes.append(f"[{model}] Flagged implausible English OCR output")
        elif candidate and candidate != normalized_text:
            notes.append(f"[{model}] Cleaned English OCR: '{normalized_text}' -> '{candidate}'")
        else:
            candidate = normalized_text

        return ReviewOutcome(
            cleaned_text=candidate,
            review_model=model,
            status_override=status_override,
            notes=notes,
        )
