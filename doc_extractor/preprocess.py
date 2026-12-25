"""
doc_extractor.preprocess
~~~~~~~~~~~~~~~~~~~~~~~~
Deterministic image preprocessing, coordinate normalization, field padding,
shadow normalization, safe border stripping, combed-grid cleanup, and multi-line splitting
for English printed and handwritten forms.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import List, Tuple, Union
import cv2
import numpy as np

from .config import ExtractorConfig


def is_blank_crop(
    crop_bgr: np.ndarray,
    min_ink_ratio: float = 0.003,
    std_dev_threshold: float = 6.0,
) -> bool:
    """Fast short-circuit check for empty / blank form boxes or white-only crops."""
    if crop_bgr is None or crop_bgr.size == 0:
        return True

    h, w = crop_bgr.shape[:2]
    if h < 4 or w < 4:
        return True

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr

    mean_val, std_dev = cv2.meanStdDev(gray)
    if float(std_dev[0][0]) < std_dev_threshold and float(mean_val[0][0]) > 220:
        return True

    dark_pixels = np.sum(gray < 195)
    ink_ratio = dark_pixels / float(h * w)

    return ink_ratio < min_ink_ratio


def normalize_coordinates(
    bbox: Union[List[float], List[int], Tuple[float, ...]],
    img_width: int,
    img_height: int,
    min_dim: int = 8,
) -> Tuple[int, int, int, int]:
    """
    Normalizes bounding box coordinates to absolute pixel values [x1, y1, x2, y2].
    Handles normalized [0.0 - 1.0], negative coords, inversions, and minimum size guarantees.
    """
    if len(bbox) != 4:
        raise ValueError(f"Expected 4 bbox coordinates [x1, y1, x2, y2], got {bbox}")

    x1, y1, x2, y2 = [float(c) for c in bbox]

    is_normalized = all(0.0 <= c <= 1.0 for c in (x1, y1, x2, y2)) and any(
        c < 1.0 for c in (x1, y1, x2, y2)
    )

    if is_normalized:
        px1 = int(round(x1 * img_width))
        py1 = int(round(y1 * img_height))
        px2 = int(round(x2 * img_width))
        py2 = int(round(y2 * img_height))
    else:
        px1 = int(round(x1))
        py1 = int(round(y1))
        px2 = int(round(x2))
        py2 = int(round(y2))

    left = min(px1, px2)
    right = max(px1, px2)
    top = min(py1, py2)
    bottom = max(py1, py2)

    left = max(0, min(left, img_width - min_dim))
    top = max(0, min(top, img_height - min_dim))
    right = max(left + min_dim, min(right, img_width))
    bottom = max(top + min_dim, min(bottom, img_height))

    return (left, top, right, bottom)


def apply_field_padding(
    bbox: Tuple[int, int, int, int],
    img_width: int,
    img_height: int,
    lang: str = "english",
    config: ExtractorConfig | None = None,
) -> Tuple[int, int, int, int]:
    """Applies uniform padding around English/numeric field boxes to protect ascenders/descenders."""
    cfg = config or ExtractorConfig()
    x1, y1, x2, y2 = bbox
    box_w = x2 - x1
    box_h = y2 - y1

    pad_top = int(round(box_h * cfg.default_padding_top))
    pad_bottom = int(round(box_h * cfg.default_padding_bottom))
    pad_horiz = int(round(box_w * cfg.default_padding_horizontal))

    new_x1 = max(0, x1 - pad_horiz)
    new_y1 = max(0, y1 - pad_top)
    new_x2 = min(img_width, x2 + pad_horiz)
    new_y2 = min(img_height, y2 + pad_bottom)

    return (new_x1, new_y1, new_x2, new_y2)


# Backward-compatible alias
apply_script_padding = apply_field_padding


def normalize_shadow_and_contrast(crop_bgr: np.ndarray) -> np.ndarray:
    """
    Normalizes uneven shadows, lighting gradients, and faint strokes across crops
    using morphological background estimation and division normalization.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return crop_bgr

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    h, w = gray.shape

    if h < 20 or w < 20:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        norm_gray = clahe.apply(gray)
        return cv2.cvtColor(norm_gray, cv2.COLOR_GRAY2BGR)

    k_size = max(15, min(h, w) // 2 * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
    background = cv2.morphologyEx(gray, cv2.MORPH_DILATE, kernel)
    background = cv2.GaussianBlur(background, (k_size, k_size), 0)

    norm_float = (gray.astype(np.float32) / (background.astype(np.float32) + 1e-5)) * 255.0
    norm_gray = np.clip(norm_float, 0, 255).astype(np.uint8)

    return cv2.cvtColor(norm_gray, cv2.COLOR_GRAY2BGR)


def detect_checkbox_state(
    crop_bgr: np.ndarray,
    ink_threshold: int = 175,
    checked_ratio: float = 0.14,
) -> Tuple[str, float]:
    """
    Bypasses OCR for checkbox fields. Computes interior dark-ink pixel ratio inside
    the inner 70% of the checkbox crop and returns ('CHECKED' | 'UNCHECKED', confidence).
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return "UNCHECKED", 0.50

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    h, w = gray.shape[:2]
    if h < 6 or w < 6:
        return "UNCHECKED", 0.50

    y1 = max(1, int(round(h * 0.15)))
    y2 = min(h, int(round(h * 0.85)))
    x1 = max(1, int(round(w * 0.15)))
    x2 = min(w, int(round(w * 0.85)))
    interior = gray[y1:y2, x1:x2]
    if interior.size == 0:
        return "UNCHECKED", 0.50

    ink_ratio = float(np.sum(interior < ink_threshold)) / float(interior.size)
    is_checked = ink_ratio > checked_ratio
    distance = abs(ink_ratio - checked_ratio)
    conf = round(max(0.75, min(0.99, 0.82 + distance * 1.2)), 4)
    return ("CHECKED" if is_checked else "UNCHECKED"), conf


def remove_combed_grid_lines(crop_bgr: np.ndarray) -> np.ndarray:
    """
    Removes printed vertical cell dividers in combed-cell grid fields
    (Names, Mobile, ID numbers, DOB) while preserving handwritten strokes.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return crop_bgr

    h, w = crop_bgr.shape[:2]
    if h < 12 or w < 12:
        return crop_bgr

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr.copy()
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    min_v_len = max(10, int(h * 0.65))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_v_len))
    v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)

    if not np.any(v_lines > 0):
        return crop_bgr

    mask = cv2.dilate(v_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)), iterations=1)
    bgr = crop_bgr if crop_bgr.ndim == 3 else cv2.cvtColor(crop_bgr, cv2.COLOR_GRAY2BGR)
    return cv2.inpaint(bgr, mask, 2, cv2.INPAINT_TELEA)


def prepare_english_or_numeric_crop(crop_bgr: np.ndarray) -> np.ndarray:
    """
    Shadow-resilient adaptive thresholding + border cleanup for
    English, numeric, email, and alphanumeric fields.
    """
    if crop_bgr is None or crop_bgr.size == 0 or is_blank_crop(crop_bgr):
        return crop_bgr

    norm_bgr = normalize_shadow_and_contrast(crop_bgr)
    cleaned_bgr = strip_borders_and_clean(norm_bgr)
    gray = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        25,
        11,
    )
    return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)


def strip_borders_and_clean(crop_bgr: np.ndarray) -> np.ndarray:
    """
    Safely removes pre-printed form cell borders and underlines while preserving
    genuine handwriting and printed text strokes.
    """
    if crop_bgr is None or crop_bgr.size == 0 or is_blank_crop(crop_bgr):
        return crop_bgr

    h, w = crop_bgr.shape[:2]
    if h < 12 or w < 12:
        return crop_bgr

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr.copy()
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    cleaned = crop_bgr.copy()

    min_h_line_len = max(20, int(w * 0.50))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_h_line_len, 1))
    h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)

    min_v_line_len = max(15, int(h * 0.50))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_v_line_len))
    v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)

    margin_y = max(4, int(h * 0.32))
    margin_x = max(4, int(w * 0.20))

    if np.any(h_lines[:margin_y, :] > 0):
        cleaned[:margin_y, :][h_lines[:margin_y, :] > 0] = [255, 255, 255]
    if np.any(h_lines[h - margin_y:, :] > 0):
        cleaned[h - margin_y:, :][h_lines[h - margin_y:, :] > 0] = [255, 255, 255]

    if np.any(v_lines[:, :margin_x] > 0):
        cleaned[:, :margin_x][v_lines[:, :margin_x] > 0] = [255, 255, 255]
    if np.any(v_lines[:, w - margin_x:] > 0):
        cleaned[:, w - margin_x:][v_lines[:, w - margin_x:] > 0] = [255, 255, 255]

    return cleaned


def detect_and_split_lines(
    crop_bgr: np.ndarray,
    min_line_height: int = 6,
    valley_threshold: float = 0.02,
) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
    """
    Splits multi-line text (e.g., Address, Remarks) into individual line crops
    using horizontal ink-projection profile analysis.
    """
    if crop_bgr is None or crop_bgr.size == 0 or is_blank_crop(crop_bgr):
        return []

    h, w = crop_bgr.shape[:2]

    if h < 48 or (w / float(h)) > 6.0:
        return [(crop_bgr, (0, 0, w, h))]

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    proj = np.sum(binary == 255, axis=1) / float(w)

    line_ranges: List[Tuple[int, int]] = []
    in_line = False
    start_y = 0

    margin = min(3, h // 10)
    for y in range(margin, h - margin):
        is_ink = proj[y] > valley_threshold
        if is_ink and not in_line:
            in_line = True
            start_y = y
        elif not is_ink and in_line:
            in_line = False
            if (y - start_y) >= min_line_height:
                line_ranges.append((start_y, y))

    if in_line and (h - start_y) >= min_line_height:
        line_ranges.append((start_y, h - margin))

    valid_ranges: List[Tuple[int, int]] = []
    for y1, y2 in line_ranges:
        line_binary = binary[y1:y2, :]
        line_ink = np.sum(line_binary == 255) / float((y2 - y1) * w)
        if line_ink >= 0.012:
            valid_ranges.append((y1, y2))

    if len(valid_ranges) <= 1:
        return [(crop_bgr, (0, 0, w, h))]

    results: List[Tuple[np.ndarray, Tuple[int, int, int, int]]] = []
    for y1, y2 in valid_ranges:
        buf_y1 = max(0, y1 - 4)
        buf_y2 = min(h, y2 + 4)
        line_crop = crop_bgr[buf_y1:buf_y2, 0:w]
        results.append((line_crop, (0, buf_y1, w, buf_y2)))

    return results


def save_snippet(
    crop_bgr: np.ndarray,
    output_dir: Path | str,
    field_id: str,
    page_idx: int = 1,
    doc_id: str = "doc",
) -> str:
    """Persists a cleaned field image snippet to disk and returns its POSIX file path."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    uid = uuid.uuid4().hex[:8]
    safe_field = "".join(c if c.isalnum() or c in "_-" else "_" for c in field_id)
    filename = f"{doc_id}_p{page_idx}_{safe_field}_{uid}.png"
    file_path = out_path / filename

    if crop_bgr is not None and crop_bgr.size > 0:
        cv2.imwrite(str(file_path), crop_bgr)
    else:
        blank = np.full((16, 16, 3), 255, dtype=np.uint8)
        cv2.imwrite(str(file_path), blank)

    return file_path.as_posix()
