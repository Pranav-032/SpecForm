"""
doc_extractor.engines
~~~~~~~~~~~~~~~~~~~~~
English-only multi-engine OCR backend supporting:
  1. PyTorch TrOCR (`microsoft/trocr-base-handwritten`) with beam search & batch inference
  2. Tesseract OCR (`pytesseract`, `lang="eng"`) for fast printed labels & digit whitelists
  3. PaddleOCR (`lang="en"`, optional) for printed/handwritten English fallback
  4. Optional Ollama Vision (`gemma3:4b`) last-resort fallback if no local OCR weights exist
  5. Intelligent EnsembleRouterEngine for handwritten, printed, and strict numeric fields
"""

from __future__ import annotations

import base64
import inspect
import json
import logging
import os
import threading
import unicodedata
import urllib.request
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image

from .config import ExtractorConfig
from .preprocess import is_blank_crop, prepare_english_or_numeric_crop

logger = logging.getLogger("doc_extractor.engines")

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
warnings.filterwarnings("ignore", message=".*ccache.*")

_ENGINE_LOCK = threading.Lock()
_ENGINE_CACHE: Dict[str, Any] = {}


class BaseOCREngine(ABC):
    """Abstract interface for local English OCR recognition engines."""

    @abstractmethod
    def predict(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        """
        Runs inference on a single cropped text-line image.
        Returns:
            Tuple of (recognized_text, calibrated_confidence_probability [0.0 - 1.0]).
        """
        pass


# ---------------------------------------------------------------------------
# 1. PyTorch TrOCR Engine (transformers + torch)
# ---------------------------------------------------------------------------
class PyTorchTrOCREngine(BaseOCREngine):
    """
    English handwriting & text recognizer powered by PyTorch TrOCR
    (`microsoft/trocr-base-handwritten` or `microsoft/trocr-base-printed`).
    Tries local cache first (`local_files_only=True`); if `offline_mode=False`,
    downloads once into `cache_dir` so future runs are completely offline.
    """

    def __init__(
        self,
        model_name: str = "microsoft/trocr-base-handwritten",
        cache_dir: Optional[Path | str] = None,
        num_beams: int = 4,
        max_new_tokens: int = 64,
        use_gpu: bool = True,
        offline_mode: bool = False,
    ):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens
        self.use_gpu = use_gpu
        self.offline_mode = offline_mode

        self.device = "cpu"
        self.processor = None
        self.model = None
        self._torch = None
        self.is_available: bool = False

        self._load_model()

    def _load_model(self) -> None:
        try:
            import torch
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            from transformers import logging as hf_logging
            hf_logging.set_verbosity_error()
        except ImportError as e:
            logger.warning(f"PyTorch/Transformers not installed ({e}). PyTorchTrOCREngine unavailable.")
            self.is_available = False
            return

        self._torch = torch
        self.device = "cuda" if (self.use_gpu and torch.cuda.is_available()) else "cpu"

        cache_kwargs: Dict[str, Any] = {}
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("HF_HOME", str(self.cache_dir))
            cache_kwargs["cache_dir"] = str(self.cache_dir)

        # Always try strictly local cache first; only hit network if offline_mode=False
        for local_only in ([True] if self.offline_mode else [True, False]):
            try:
                self.processor = TrOCRProcessor.from_pretrained(
                    self.model_name,
                    local_files_only=local_only,
                    use_fast=True,
                    **cache_kwargs,
                )
                self.model = VisionEncoderDecoderModel.from_pretrained(
                    self.model_name,
                    local_files_only=local_only,
                    **cache_kwargs,
                ).to(self.device)
                self.model.eval()
                self.is_available = True
                logger.info(
                    f"Loaded PyTorch TrOCR '{self.model_name}' (local_only={local_only}, device={self.device})"
                )
                return
            except Exception as e:
                if local_only and not self.offline_mode:
                    continue
                logger.warning(f"Could not load TrOCR '{self.model_name}': {e}")
                self.is_available = False

    def predict(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        if crop_bgr is None or crop_bgr.size == 0 or is_blank_crop(crop_bgr):
            return "", 1.0

        if not self.is_available or self.model is None or self.processor is None or self._torch is None:
            return "", 0.0

        torch = self._torch
        try:
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            pixel_values = self.processor(images=pil_img, return_tensors="pt").pixel_values.to(self.device)

            beams = self.num_beams if self.device == "cuda" else 1
            max_tokens = self.max_new_tokens if self.device == "cuda" else min(32, self.max_new_tokens)
            with torch.no_grad():
                outputs = self.model.generate(
                    pixel_values,
                    max_new_tokens=max_tokens,
                    num_beams=beams,
                    output_scores=True,
                    return_dict_in_generate=True,
                )

            text = unicodedata.normalize(
                "NFKC", self.processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0]
            ).strip()
            confidence = self._compute_sequence_confidence(outputs, text)
            return text, confidence
        except Exception as e:
            logger.error(f"Inference error in PyTorchTrOCREngine: {e}")
            return "", 0.0

    def predict_batch(self, crops_bgr: List[np.ndarray], batch_size: int = 8) -> List[Tuple[str, float]]:
        """Runs batched TrOCR recognition across multiple cropped regions."""
        if not crops_bgr:
            return []
        out: List[Tuple[str, float]] = [("", 1.0)] * len(crops_bgr)
        if not self.is_available or self.model is None or self.processor is None or self._torch is None:
            return [("", 1.0) if is_blank_crop(c) else ("", 0.0) for c in crops_bgr]

        valid: List[Tuple[int, Image.Image]] = []
        for idx, crop_bgr in enumerate(crops_bgr):
            if crop_bgr is None or crop_bgr.size == 0 or is_blank_crop(crop_bgr):
                continue
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            valid.append((idx, Image.fromarray(rgb)))

        torch = self._torch
        beams = 1 if self.device == "cpu" else self.num_beams
        max_tokens = self.max_new_tokens if self.device == "cuda" else min(32, self.max_new_tokens)
        for start in range(0, len(valid), batch_size):
            chunk = valid[start:start + batch_size]
            pil_imgs = [im for _, im in chunk]
            try:
                pixel_values = self.processor(images=pil_imgs, return_tensors="pt").pixel_values.to(self.device)
                with torch.no_grad():
                    outputs = self.model.generate(
                        pixel_values,
                        max_new_tokens=max_tokens,
                        num_beams=beams,
                        output_scores=True,
                        return_dict_in_generate=True,
                    )
                texts = self.processor.batch_decode(outputs.sequences, skip_special_tokens=True)
                for row_i, (orig_idx, _) in enumerate(chunk):
                    txt = unicodedata.normalize("NFKC", texts[row_i]).strip()
                    conf = self._compute_sequence_confidence(outputs, txt, row_idx=row_i)
                    out[orig_idx] = (txt, conf)
            except Exception as e:
                logger.error(f"Batch inference error in PyTorchTrOCREngine: {e}")
                for orig_idx, _ in chunk:
                    out[orig_idx] = ("", 0.0)
        return out

    def _compute_sequence_confidence(self, outputs: Any, text: str, row_idx: int = 0) -> float:
        """Computes calibrated sequence transition probability from TrOCR generate() outputs."""
        torch = self._torch
        if not text:
            return 0.0

        try:
            beam_indices = getattr(outputs, "beam_indices", None)
            if getattr(outputs, "scores", None):
                kwargs = {"normalize_logits": True}
                if beam_indices is not None:
                    kwargs["beam_indices"] = beam_indices
                transition_scores = self.model.compute_transition_scores(
                    outputs.sequences, outputs.scores, **kwargs
                )
                probs = torch.exp(transition_scores[row_idx]).detach().cpu().numpy()
                valid_probs = probs[np.isfinite(probs) & (probs > 0.0)]
                if valid_probs.size > 0:
                    mean_p = float(np.mean(valid_probs))
                    min_p = float(np.min(valid_probs))
                    return round(max(0.0, min(1.0, 0.70 * mean_p + 0.30 * min_p)), 4)
        except Exception:
            pass

        try:
            seq_scores = getattr(outputs, "sequences_scores", None)
            if seq_scores is not None:
                prob = float(torch.exp(seq_scores[row_idx]).item())
                return round(max(0.0, min(1.0, prob)), 4)
        except Exception:
            pass

        return 0.85


# ---------------------------------------------------------------------------
# 2. PaddleOCR English Engine (optional)
# ---------------------------------------------------------------------------
class PaddleOCREngine(BaseOCREngine):
    """Optional PaddleOCR recognition engine (det=False, rec=True) for English ('en')."""

    def __init__(
        self,
        lang: str = "en",
        cache_dir: Optional[Path | str] = None,
        use_gpu: bool = True,
    ):
        self.lang = "en"
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.use_gpu = use_gpu
        self.ocr = None
        self._is_v3 = False
        self.is_available: bool = False

        self._load_engine()

    def _load_engine(self) -> None:
        os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
        os.environ["GLOG_minloglevel"] = "2"
        warnings.filterwarnings("ignore", message=".*ccache.*")
        for noisy_logger in ("ppocr", "paddlex", "paddle"):
            logging.getLogger(noisy_logger).setLevel(logging.ERROR)

        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            os.environ["PADDLE_PDX_CACHE_HOME"] = str(self.cache_dir)
            os.environ["PADDLEX_HOME"] = str(self.cache_dir)
            os.environ["PADDLEOCR_HOME"] = str(self.cache_dir)

        try:
            import paddle
            from paddleocr import PaddleOCR
        except ImportError:
            self.is_available = False
            return

        gpu_ok = bool(self.use_gpu and paddle.device.is_compiled_with_cuda())
        try:
            sig = inspect.signature(PaddleOCR.__init__)
            params = sig.parameters
            import contextlib
            import io

            if "use_gpu" in params:
                init_kwargs: Dict[str, Any] = {
                    "lang": "en",
                    "use_angle_cls": False,
                    "use_gpu": gpu_ok,
                    "show_log": False,
                }
                if "det" in params:
                    init_kwargs["det"] = False
                if "rec" in params:
                    init_kwargs["rec"] = True
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    self.ocr = PaddleOCR(**init_kwargs)
                self._is_v3 = False
            else:
                from paddleocr import TextRecognition
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    rec_err: Optional[Exception] = None
                    for mname in ("PP-OCRv5_mobile_rec", "en_PP-OCRv4_mobile_rec", None):
                        try:
                            kw: Dict[str, Any] = {"device": "gpu" if gpu_ok else "cpu"}
                            if mname is not None:
                                kw["model_name"] = mname
                            self.ocr = TextRecognition(**kw)
                            rec_err = None
                            break
                        except Exception as e:
                            rec_err = e
                    if rec_err is not None:
                        raise rec_err
                self._is_v3 = True

            self.is_available = True
            logger.info(f"Loaded PaddleOCR(lang='en', v3={self._is_v3}, gpu={gpu_ok})")
        except Exception as e:
            logger.warning(f"Failed to initialize PaddleOCR('en'): {e}")
            self.is_available = False

    def predict(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        if crop_bgr is None or crop_bgr.size == 0 or is_blank_crop(crop_bgr):
            return "", 1.0

        if not self.is_available or self.ocr is None:
            return "", 0.0

        try:
            if not self._is_v3:
                res = self.ocr.ocr(crop_bgr, det=False, rec=True, cls=False)
                return self._parse_v2_result(res)
            res = self.ocr.predict(crop_bgr)
            return self._parse_v3_result(res)
        except Exception as e:
            logger.error(f"Inference error in PaddleOCREngine: {e}")
            return "", 0.0

    def _parse_v2_result(self, res: Any) -> Tuple[str, float]:
        if not res:
            return "", 0.0
        texts: List[str] = []
        scores: List[float] = []
        items = res[0] if isinstance(res[0], list) else res
        for item in items:
            if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[0], str):
                texts.append(item[0].strip())
                scores.append(float(item[1]))
            elif isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], (list, tuple)):
                texts.append(str(item[1][0]).strip())
                scores.append(float(item[1][1]))
        if not texts:
            return "", 0.0
        return " ".join(texts), round(float(np.mean(scores)), 4)

    def _parse_v3_result(self, res: Any) -> Tuple[str, float]:
        if not res:
            return "", 0.0
        texts: List[str] = []
        scores: List[float] = []
        for entry in res:
            if isinstance(entry, dict):
                rec_texts = entry.get("rec_texts") or ([entry["rec_text"]] if "rec_text" in entry else [])
                rec_scores = entry.get("rec_scores") or ([entry["rec_score"]] if "rec_score" in entry else [])
                for t, s in zip(rec_texts, rec_scores):
                    if str(t).strip():
                        texts.append(str(t).strip())
                        scores.append(float(s))
        if not texts:
            return "", 0.0
        return " ".join(texts), round(float(np.mean(scores)), 4)


# ---------------------------------------------------------------------------
# 3. Tesseract OCR Engine (pytesseract + local binary, English-only)
# ---------------------------------------------------------------------------
class TesseractOCREngine(BaseOCREngine):
    """
    Local Tesseract OCR engine (`lang="eng"`) using pytesseract with targeted
    Page Segmentation Modes (`--psm 7` single-line, `--psm 6` multi-line) and char whitelists.
    """

    def __init__(
        self,
        tesseract_cmd: Optional[str] = None,
        tessdata_dir: Optional[str] = None,
        default_lang: str = "eng",
    ):
        self.tesseract_cmd = tesseract_cmd
        self.tessdata_dir = tessdata_dir
        self.default_lang = default_lang
        self._pytesseract = None
        self.is_available: bool = False

        self._load_tesseract()

    def _load_tesseract(self) -> None:
        try:
            import pytesseract
        except ImportError:
            self.is_available = False
            return

        if self.tesseract_cmd and Path(self.tesseract_cmd).exists():
            pytesseract.pytesseract.tesseract_cmd = str(self.tesseract_cmd)
        if self.tessdata_dir and Path(self.tessdata_dir).exists():
            os.environ.setdefault("TESSDATA_PREFIX", str(self.tessdata_dir))

        try:
            ver = pytesseract.get_tesseract_version()
            self._pytesseract = pytesseract
            self.is_available = True
            logger.info(f"Initialized Tesseract OCR v{ver} ({pytesseract.pytesseract.tesseract_cmd})")
        except Exception:
            self.is_available = False

    def predict(
        self,
        crop_bgr: np.ndarray,
        lang: Optional[str] = None,
        psm: int = 7,
        whitelist: Optional[str] = None,
    ) -> Tuple[str, float]:
        if crop_bgr is None or crop_bgr.size == 0 or is_blank_crop(crop_bgr):
            return "", 1.0

        if not self.is_available or self._pytesseract is None:
            return "", 0.0

        pytesseract = self._pytesseract
        use_lang = lang or self.default_lang
        config_parts = [f"--oem 3 --psm {psm}"]
        if whitelist:
            config_parts.append(f"-c tessedit_char_whitelist={whitelist}")
        tess_config = " ".join(config_parts)

        try:
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            data = pytesseract.image_to_data(
                pil_img,
                lang=use_lang,
                config=tess_config,
                output_type=pytesseract.Output.DICT,
            )

            words: List[str] = []
            confs: List[float] = []
            for txt, conf in zip(data.get("text", []), data.get("conf", [])):
                cleaned = str(txt).strip()
                try:
                    conf_val = float(conf)
                except (ValueError, TypeError):
                    conf_val = -1.0
                if cleaned and conf_val >= 0.0:
                    words.append(cleaned)
                    confs.append(conf_val / 100.0)

            if not words:
                raw = pytesseract.image_to_string(pil_img, lang=use_lang, config=tess_config).strip()
                return raw, (0.65 if raw else 0.0)

            text = " ".join(words).strip()
            mean_conf = float(np.mean(confs))
            min_conf = float(np.min(confs))
            calibrated = round(max(0.0, min(1.0, 0.70 * mean_conf + 0.30 * min_conf)), 4)
            return text, calibrated
        except Exception as e:
            logger.error(f"Inference error in TesseractOCREngine: {e}")
            return "", 0.0


# ---------------------------------------------------------------------------
# 4. Optional Local Ollama Vision Fallback (`gemma3:4b`)
# ---------------------------------------------------------------------------
class OllamaVisionEngine(BaseOCREngine):
    """
    Optional local-first vision OCR fallback using Ollama multimodal model (`gemma3:4b`).
    Only activated if local TrOCR/Tesseract/PaddleOCR engines are unavailable and Ollama is running.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "gemma3:4b",
        timeout_seconds: float = 30.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.is_available = self._probe()

    def _probe(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                names = {str(m.get("name") or m.get("model") or "") for m in data.get("models", [])}
                return any(self.model in n or n.startswith(self.model.split(":")[0]) for n in names)
        except Exception:
            return False

    def predict(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        if not self.is_available or crop_bgr is None or crop_bgr.size == 0 or is_blank_crop(crop_bgr):
            return ("", 1.0) if is_blank_crop(crop_bgr) else ("", 0.0)

        ok, buf = cv2.imencode(".png", crop_bgr)
        if not ok:
            return "", 0.0
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        payload = json.dumps(
            {
                "model": self.model,
                "prompt": "Read the exact English text or numbers shown in this cropped form image. Return ONLY JSON: {\"text\": \"...\"}.",
                "images": [b64],
                "format": "json",
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 64},
            }
        ).encode("utf-8")
        try:
            req = urllib.request.Request(
                f"{self.base_url}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                parsed = json.loads((body.get("response") or "{}").strip())
                txt = unicodedata.normalize("NFKC", str(parsed.get("text", ""))).strip()
                return txt, (0.78 if txt else 0.0)
        except Exception:
            return "", 0.0


# ---------------------------------------------------------------------------
# 5. English Ensemble Router Engine
# ---------------------------------------------------------------------------
class EnsembleRouterEngine(BaseOCREngine):
    """
    Routes English form crops across PyTorch TrOCR, Tesseract OCR, PaddleOCR ('en'),
    and optional Ollama Vision according to field type (printed vs handwritten vs digits).
    """

    DIGIT_TYPES = {"phone", "mobile", "aadhaar", "pincode", "date", "digits", "survey_no", "survey_number"}

    def __init__(
        self,
        trocr_engine: PyTorchTrOCREngine,
        paddle_en_engine: PaddleOCREngine,
        tesseract_engine: TesseractOCREngine,
        ollama_vision_engine: Optional[OllamaVisionEngine] = None,
        fallback_threshold: float = 0.70,
        english_retry_threshold: float = 0.65,
        default_lang: str = "english",
    ):
        self.trocr = trocr_engine
        self.paddle_en = paddle_en_engine
        self.tesseract = tesseract_engine
        self.ollama_vision = ollama_vision_engine
        self.fallback_threshold = fallback_threshold
        self.english_retry_threshold = english_retry_threshold
        self.default_lang = default_lang

    def active_engines_summary(self) -> str:
        active: List[str] = []
        if self.trocr.is_available:
            active.append(f"TrOCR ({self.trocr.device})")
        if self.tesseract.is_available:
            active.append("Tesseract (eng)")
        if self.paddle_en.is_available:
            active.append("PaddleOCR (en)")
        if self.ollama_vision is not None and self.ollama_vision.is_available:
            active.append(f"Ollama Vision ({self.ollama_vision.model})")
        return " + ".join(active) if active else "none"

    def predict(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        return self.predict_field(crop_bgr, lang=self.default_lang)

    def predict_field(
        self,
        crop_bgr: np.ndarray,
        lang: str = "english",
        expected_type: str = "english_text",
        is_multiline: bool = False,
        validator: Any = None,
        region_type: str = "handwritten",
    ) -> Tuple[str, float]:
        text, conf, _ = self.predict_field_detailed(
            crop_bgr,
            lang=lang,
            expected_type=expected_type,
            is_multiline=is_multiline,
            validator=validator,
            region_type=region_type,
        )
        return text, conf

    def predict_field_detailed(
        self,
        crop_bgr: np.ndarray,
        lang: str = "english",
        expected_type: str = "english_text",
        is_multiline: bool = False,
        validator: Any = None,
        region_type: str = "handwritten",
    ) -> Tuple[str, float, bool]:
        if crop_bgr is None or crop_bgr.size == 0 or is_blank_crop(crop_bgr):
            return "", 1.0, False

        lang_key = lang.lower().strip()
        etype = expected_type.lower().strip()
        psm = 6 if is_multiline else 7

        if lang_key == "digits" or etype in self.DIGIT_TYPES:
            return self._route_digits_ensemble(crop_bgr, etype, psm, validator)

        if region_type == "printed":
            txt, conf = self._route_printed_english(crop_bgr, psm)
            return txt, conf, False

        txt, conf = self._route_handwritten_english(crop_bgr, psm)
        return txt, conf, False

    def _route_printed_english(self, crop_bgr: np.ndarray, psm: int) -> Tuple[str, float]:
        if self.tesseract.is_available:
            t_text, t_conf = self.tesseract.predict(crop_bgr, lang="eng", psm=psm)
            if t_text and t_conf >= self.fallback_threshold:
                return t_text, t_conf
            if self.paddle_en.is_available:
                p_text, p_conf = self.paddle_en.predict(crop_bgr)
                if p_text and (not t_text or p_conf > t_conf):
                    return p_text, p_conf
            if t_text:
                return t_text, t_conf

        if self.paddle_en.is_available:
            p_text, p_conf = self.paddle_en.predict(crop_bgr)
            if p_text:
                return p_text, p_conf

        if self.trocr.is_available:
            return self.trocr.predict(crop_bgr)

        if self.ollama_vision is not None and self.ollama_vision.is_available:
            return self.ollama_vision.predict(crop_bgr)

        return "", 0.0

    def _route_handwritten_english(self, crop_bgr: np.ndarray, psm: int) -> Tuple[str, float]:
        # On CPU (or when TrOCR isn't cached), PaddleOCR('en') is ~10x faster and accurate
        if self.paddle_en.is_available and (not self.trocr.is_available or self.trocr.device == "cpu"):
            p_text, p_conf = self.paddle_en.predict(crop_bgr)
            if p_text and p_conf >= self.fallback_threshold:
                return p_text, p_conf
            if self.trocr.is_available:
                t_text, t_conf = self.trocr.predict(crop_bgr)
                if t_text and (not p_text or t_conf > p_conf):
                    return t_text, t_conf
            if p_text:
                return p_text, p_conf

        if self.trocr.is_available:
            text, conf = self.trocr.predict(crop_bgr)
            if conf < self.english_retry_threshold:
                h, w = crop_bgr.shape[:2]
                pad_y = max(4, int(round(h * 0.15)))
                pad_x = max(8, int(round(w * 0.15)))
                padded_crop = cv2.copyMakeBorder(
                    crop_bgr, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=[255, 255, 255]
                )
                r_text, r_conf = self.trocr.predict(padded_crop)
                if r_text and (not text or r_conf > conf):
                    text, conf = r_text, r_conf

            if text and conf >= self.fallback_threshold:
                return text, conf
            if self.paddle_en.is_available:
                p_text, p_conf = self.paddle_en.predict(crop_bgr)
                if p_text and (not text or p_conf > conf):
                    return p_text, p_conf
            if self.tesseract.is_available and not text:
                t_text, t_conf = self.tesseract.predict(crop_bgr, lang="eng", psm=psm)
                if t_text:
                    return t_text, t_conf
            return text, conf

        if self.paddle_en.is_available:
            p_text, p_conf = self.paddle_en.predict(crop_bgr)
            if p_text and p_conf >= self.fallback_threshold:
                return p_text, p_conf

        if self.tesseract.is_available:
            t_text, t_conf = self.tesseract.predict(crop_bgr, lang="eng", psm=psm)
            if t_text:
                return t_text, t_conf

        if self.ollama_vision is not None and self.ollama_vision.is_available:
            return self.ollama_vision.predict(crop_bgr)

        return "", 0.0

    def _route_digits_ensemble(
        self,
        crop_bgr: np.ndarray,
        etype: str,
        psm: int,
        validator: Any,
    ) -> Tuple[str, float, bool]:
        candidates: List[Tuple[str, float]] = []

        if self.paddle_en.is_available:
            candidates.append(self.paddle_en.predict(crop_bgr))

        if self.trocr.is_available and (self.trocr.device == "cuda" or not self.paddle_en.is_available):
            candidates.append(self.trocr.predict(crop_bgr))

        if self.tesseract.is_available:
            whitelist = (
                "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz/-*"
                if etype in ("survey_no", "survey_number", "alphanumeric")
                else "0123456789/-"
            )
            tess_img = prepare_english_or_numeric_crop(crop_bgr)
            candidates.append(
                self.tesseract.predict(tess_img, lang="eng", psm=psm, whitelist=whitelist)
            )

        if not candidates and self.trocr.is_available:
            candidates.append(self.trocr.predict(crop_bgr))

        if not candidates and self.ollama_vision is not None and self.ollama_vision.is_available:
            candidates.append(self.ollama_vision.predict(crop_bgr))

        if not candidates:
            return "", 0.0, False

        engines_agreed = False
        if len(candidates) >= 2 and validator is not None:
            norm_vals = []
            for raw_txt, _ in candidates:
                if raw_txt.strip():
                    v = validator.validate(expected_type=etype, raw_text=raw_txt)
                    norm_vals.append(v.normalized_text)
            if len(norm_vals) >= 2 and len(set(norm_vals)) == 1 and norm_vals[0]:
                engines_agreed = True

        if len(candidates) == 1 or validator is None:
            valid_cands = [c for c in candidates if c[0].strip()]
            best = max(valid_cands, key=lambda x: x[1]) if valid_cands else candidates[0]
            return best[0], best[1], engines_agreed

        scored: List[Tuple[bool, float, str, float]] = []
        for raw_txt, raw_conf in candidates:
            if not raw_txt.strip():
                continue
            val = validator.validate(expected_type=etype, raw_text=raw_txt, engines_agreed=engines_agreed)
            scored.append((bool(val.is_valid), float(raw_conf), raw_txt, float(raw_conf)))

        if not scored:
            return "", 0.0, False

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        _, _, best_text, best_conf = scored[0]
        return best_text, best_conf, engines_agreed


# ---------------------------------------------------------------------------
# Thread-Safe Engine Factory
# ---------------------------------------------------------------------------
def get_ocr_engine(
    lang: str = "english",
    model_dir: Optional[Path | str] = None,
    config: Optional[ExtractorConfig] = None,
) -> EnsembleRouterEngine:
    """Thread-safe factory returning a cached English-only EnsembleRouterEngine."""
    cfg = config or ExtractorConfig()
    if model_dir is not None:
        base_dir = Path(model_dir)
        hf_cache = base_dir / "hf_cache"
        paddle_cache = base_dir / "paddle_cache"
    else:
        hf_cache = cfg.hf_cache_dir
        paddle_cache = cfg.paddle_model_dir

    lang_key = "digits" if lang.lower().strip() == "digits" else "english"
    cache_key = f"{lang_key}:{cfg.trocr_model_name}:{hf_cache}:{cfg.use_gpu}:{cfg.offline_mode}"

    with _ENGINE_LOCK:
        if cache_key in _ENGINE_CACHE:
            return _ENGINE_CACHE[cache_key]

        shared_key = f"__shared__:{cfg.trocr_model_name}:{hf_cache}:{cfg.use_gpu}:{cfg.offline_mode}"
        if shared_key not in _ENGINE_CACHE:
            paddle_en_engine = PaddleOCREngine(
                lang="en",
                cache_dir=paddle_cache,
                use_gpu=cfg.use_gpu,
            )
            # If PaddleOCR is ready, only load TrOCR if already cached locally (avoid 1.3 GB HF stall)
            trocr_engine = PyTorchTrOCREngine(
                model_name=cfg.trocr_model_name,
                cache_dir=hf_cache,
                num_beams=cfg.trocr_num_beams,
                max_new_tokens=cfg.trocr_max_new_tokens,
                use_gpu=cfg.use_gpu,
                offline_mode=True if paddle_en_engine.is_available else cfg.offline_mode,
            )
            tesseract_engine = TesseractOCREngine(
                tesseract_cmd=cfg.tesseract_cmd,
                tessdata_dir=cfg.tesseract_tessdata_dir,
                default_lang="eng",
            )
            ollama_vision_engine = None
            if not trocr_engine.is_available and not paddle_en_engine.is_available and not tesseract_engine.is_available:
                ollama_vision_engine = OllamaVisionEngine(
                    base_url=cfg.ollama_base_url,
                    model=cfg.ollama_model,
                )
            _ENGINE_CACHE[shared_key] = (
                trocr_engine,
                paddle_en_engine,
                tesseract_engine,
                ollama_vision_engine,
            )

        trocr_e, pad_en_e, tess_e, ollama_v_e = _ENGINE_CACHE[shared_key]
        router = EnsembleRouterEngine(
            trocr_engine=trocr_e,
            paddle_en_engine=pad_en_e,
            tesseract_engine=tess_e,
            ollama_vision_engine=ollama_v_e,
            fallback_threshold=cfg.fallback_confidence_threshold,
            english_retry_threshold=cfg.english_retry_threshold,
            default_lang=lang_key,
        )
        _ENGINE_CACHE[cache_key] = router
        return router
