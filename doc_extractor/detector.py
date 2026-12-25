"""
doc_extractor.detector
~~~~~~~~~~~~~~~~~~~~~~
General-purpose offline Computer Vision layout detector and spatial Key-Value
association engine for arbitrary English forms (no fixed template required).

Detects three region classes across any scanned/photographed English form:
  - `printed`     : Printed form labels, headings, and prompts
  - `handwritten` : Handwritten entries (colored/blue pen ink, combed-grid entries,
                    underlined entries, or right-of-label handwritten fills)
  - `checkbox`    : Square form checkboxes with deterministic CHECKED / UNCHECKED state

Then spatially pairs printed labels (keys) with handwritten values / checkboxes
via same-line right-of-label, next-line/cell below-label, and combed-grid rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from .preprocess import detect_checkbox_state


@dataclass
class DetectedRegion:
    """Single detected text or checkbox region on a form image."""
    region_id: str
    bbox: List[int]              # [x1, y1, x2, y2] in pixels
    norm_bbox: List[float]       # [nx1, ny1, nx2, ny2] in [0.0, 1.0]
    region_type: str             # "printed" | "handwritten" | "checkbox"
    is_combed: bool = False
    is_multiline: bool = False
    expected_type: str = "english_text"
    checkbox_state: Optional[str] = None
    checkbox_conf: float = 0.0
    text: str = ""
    raw_text: str = ""
    confidence: float = 0.0
    crop_path: str = ""


@dataclass
class KeyValuePair:
    """Spatially associated printed Key -> handwritten Value (or Checkbox) pair."""
    pair_id: str
    key_region_id: Optional[str]
    value_region_id: str
    key_text: str
    value_text: str
    raw_value_text: str
    key_bbox: Optional[List[int]]
    value_bbox: List[int]
    key_norm_bbox: Optional[List[float]]
    value_norm_bbox: List[float]
    key_confidence: float
    value_confidence: float
    composite_confidence: float
    pairing_method: str          # "right_of_label" | "below_label" | "combed_grid" | "checkbox_option" | "unpaired"
    expected_type: str
    status: str
    key_crop_path: str = ""
    value_crop_path: str = ""
    validation_notes: List[str] = field(default_factory=list)
    review_model: str = "rule_fallback"


def infer_field_type_from_key(key_text: str, is_combed: bool = False) -> Tuple[str, str]:
    """
    Infers (expected_type, lang_route) from a printed label string.
    Returns ('phone'|'email'|'date'|'pincode'|'aadhaar'|'person_name'|'street_address'|'digits'|'english_text', lang).
    """
    k = key_text.lower().strip()
    if any(tok in k for tok in ("mobile", "phone", "tel", "contact no", "cell")):
        return "phone", "digits"
    if "email" in k or "e-mail" in k:
        return "email", "english"
    if any(tok in k for tok in ("dob", "date of birth", "birth date")) or re.search(r"\bdate\b", k):
        return "date", "digits"
    if any(tok in k for tok in ("pin code", "pincode", "postal", "zip")):
        return "pincode", "digits"
    if "aadhaar" in k or "aadhar" in k or "uid" in k:
        return "aadhaar", "digits"
    if any(tok in k for tok in ("epic", "form no", "roll no", "id no")):
        return "alphanumeric", "english"
    if re.search(r"\bno\.?\s*[:\-]?$", k) and not any(w in k for w in ("house", "flat", "door", "building", "survey")):
        return "digits", "digits"
    if any(tok in k for tok in ("house", "street", "address", "road", "locality", "building", "apartment")):
        return "street_address", "english"
    if any(tok in k for tok in ("name", "surname", "father", "mother", "guardian", "spouse")):
        return "person_name", "english"
    if is_combed:
        return "english_text", "english"
    return "english_text", "english"


def _iou_or_overlap(a: List[int], b: List[int]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(min(area_a, area_b))


class FormLayoutDetector:
    """
    Detects printed text boxes, handwritten value boxes, and checkboxes across any English form.
    """

    def __init__(
        self,
        min_box_w: int = 10,
        min_box_h: int = 6,
    ):
        self.min_box_w = min_box_w
        self.min_box_h = min_box_h

    def detect_regions(self, img_bgr: np.ndarray) -> List[DetectedRegion]:
        h, w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr.copy()

        # 1. Binary ink image + structural horizontal/vertical line masks
        binary_inv = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 11
        )
        h_len = max(24, int(w * 0.035))
        v_len = max(16, int(h * 0.015))
        h_lines = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)))
        v_lines = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)))
        struct_mask = cv2.dilate(cv2.bitwise_or(h_lines, v_lines), np.ones((3, 3), np.uint8), iterations=1)

        # Detect combed-grid vertical tick bars (14..55px tall) to recognize boxed-character grids
        tick_lines = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 16)))

        # 2. Detect square checkboxes
        checkbox_regions = self._detect_checkboxes(img_bgr, binary_inv, h, w)
        occupied_mask = np.zeros((h, w), dtype=np.uint8)
        for cb in checkbox_regions:
            x1, y1, x2, y2 = cb.bbox
            cv2.rectangle(occupied_mask, (max(0, x1 - 2), max(0, y1 - 2)), (min(w, x2 + 2), min(h, y2 + 2)), 255, -1)

        # 3. Detect handwritten regions via pen-color ink segmentation (blue/colored ink)
        hw_boxes, hw_is_combed = self._detect_colored_handwriting(img_bgr, struct_mask, occupied_mask, tick_lines, h, w)
        hw_regions: List[DetectedRegion] = []
        for idx, (box, combed) in enumerate(zip(hw_boxes, hw_is_combed), start=1):
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(occupied_mask, (max(0, x1 - 2), max(0, y1 - 2)), (min(w, x2 + 2), min(h, y2 + 2)), 255, -1)
            hw_regions.append(
                DetectedRegion(
                    region_id=f"hw_{idx:03d}",
                    bbox=[x1, y1, x2, y2],
                    norm_bbox=[round(float(x1) / w, 4), round(float(y1) / h, 4), round(float(x2) / w, 4), round(float(y2) / h, 4)],
                    region_type="handwritten",
                    is_combed=bool(combed),
                    is_multiline=bool((y2 - y1) > max(42, int(h * 0.036))),
                )
            )

        # 4. Detect remaining printed text regions (and black-ink values on underlines/right-of-colon)
        text_mask = cv2.bitwise_and(binary_inv, cv2.bitwise_not(struct_mask))
        text_mask = cv2.bitwise_and(text_mask, cv2.bitwise_not(occupied_mask))
        printed_boxes = self._detect_text_lines(text_mask, h, w)

        # Filter out overlaps with checkboxes/handwriting and split/classify black-ink values if on underlines
        printed_regions: List[DetectedRegion] = []
        extra_hw_idx = len(hw_regions) + 1
        pr_idx = 1
        for box in printed_boxes:
            if any(_iou_or_overlap(box, cb.bbox) > 0.45 for cb in checkbox_regions):
                continue
            if any(_iou_or_overlap(box, hw.bbox) > 0.45 for hw in hw_regions):
                continue

            x1, y1, x2, y2 = [int(v) for v in box]
            if self._looks_like_underline_value([x1, y1, x2, y2], h_lines, tick_lines, gray) and not hw_regions:
                # Black-pen fallback: if form uses black ink only, classify underlined/boxed fill as handwritten
                hw_regions.append(
                    DetectedRegion(
                        region_id=f"hw_{extra_hw_idx:03d}",
                        bbox=[x1, y1, x2, y2],
                        norm_bbox=[round(float(x1) / w, 4), round(float(y1) / h, 4), round(float(x2) / w, 4), round(float(y2) / h, 4)],
                        region_type="handwritten",
                        is_combed=False,
                    )
                )
                extra_hw_idx += 1
            else:
                printed_regions.append(
                    DetectedRegion(
                        region_id=f"pr_{pr_idx:03d}",
                        bbox=[x1, y1, x2, y2],
                        norm_bbox=[round(float(x1) / w, 4), round(float(y1) / h, 4), round(float(x2) / w, 4), round(float(y2) / h, 4)],
                        region_type="printed",
                    )
                )
                pr_idx += 1

        all_regions = printed_regions + hw_regions + checkbox_regions
        all_regions.sort(key=lambda r: (r.bbox[1], r.bbox[0]))
        return all_regions

    def _detect_checkboxes(
        self, img_bgr: np.ndarray, binary_inv: np.ndarray, h: int, w: int
    ) -> List[DetectedRegion]:
        contours, _ = cv2.findContours(binary_inv, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        candidates: List[List[int]] = []
        min_side = max(12, int(min(w, h) * 0.012))
        max_side = max(38, int(min(w, h) * 0.045))

        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if not (min_side <= cw <= max_side and min_side <= ch <= max_side):
                continue
            ratio = cw / float(max(1, ch))
            if not (0.72 <= ratio <= 1.38):
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            if len(approx) < 4 or len(approx) > 8:
                continue
            rect_area = cw * ch
            if cv2.contourArea(cnt) < rect_area * 0.55:
                continue

            # Ensure border pixels actually look like a box frame (top/bottom/left/right edge density)
            roi = binary_inv[y:y + ch, x:x + cw]
            top_d = np.mean(roi[0:2, :] > 0)
            bot_d = np.mean(roi[-2:, :] > 0)
            left_d = np.mean(roi[:, 0:2] > 0)
            right_d = np.mean(roi[:, -2:] > 0)
            if min(top_d, bot_d, left_d, right_d) < 0.35:
                continue

            box = [x, y, x + cw, y + ch]
            if not any(_iou_or_overlap(box, c) > 0.5 for c in candidates):
                candidates.append(box)

        regions: List[DetectedRegion] = []
        for idx, box in enumerate(sorted(candidates, key=lambda b: (b[1], b[0])), start=1):
            x1, y1, x2, y2 = box
            crop = img_bgr[y1:y2, x1:x2]
            state, conf = detect_checkbox_state(crop)
            regions.append(
                DetectedRegion(
                    region_id=f"cb_{idx:03d}",
                    bbox=box,
                    norm_bbox=[round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)],
                    region_type="checkbox",
                    expected_type="checkbox",
                    checkbox_state=state,
                    checkbox_conf=conf,
                    text=state,
                    raw_text=state,
                    confidence=conf,
                )
            )
        return regions

    def _detect_colored_handwriting(
        self,
        img_bgr: np.ndarray,
        struct_mask: np.ndarray,
        occupied_mask: np.ndarray,
        tick_lines: np.ndarray,
        h: int,
        w: int,
    ) -> Tuple[List[List[int]], List[bool]]:
        if img_bgr.ndim != 3:
            return [], []

        b, g, r = cv2.split(img_bgr)
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        # Blue/colored pen ink mask (rejects neutral black/gray printed ink)
        blue_diff = b.astype(np.int16) - r.astype(np.int16)
        ink_mask = (((blue_diff > 22) & (r < 205)) | ((sat > 48) & (val < 215))).astype(np.uint8) * 255
        ink_mask = cv2.bitwise_and(ink_mask, cv2.bitwise_not(struct_mask))
        ink_mask = cv2.bitwise_and(ink_mask, cv2.bitwise_not(occupied_mask))

        # Ignore tiny page-border / logo color artifacts
        num_c, labels, stats, _ = cv2.connectedComponentsWithStats(ink_mask)
        clean_mask = np.zeros_like(ink_mask)
        for i in range(1, num_c):
            x, y, cw, ch, area = stats[i]
            if area < 6 or cw > w * 0.45 or ch > h * 0.25:
                continue
            # Skip top-left logo badges if very saturated multi-color non-text shape (e.g. > 35px tall graphic)
            if y < h * 0.10 and x < w * 0.12 and ch > h * 0.035:
                continue
            clean_mask[labels == i] = 255

        # Group characters into words/lines cleanly (moderate horizontal dilation, minimal vertical)
        kw = max(14, int(w * 0.016))
        kh = max(3, int(h * 0.003))
        dil = cv2.dilate(clean_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)), iterations=1)

        num, _, stats, _ = cv2.connectedComponentsWithStats(dil)
        raw_boxes: List[List[int]] = []
        for i in range(1, num):
            x, y, cw, ch, area = stats[i]
            if cw < 8 or ch < 7 or area < 35:
                continue
            # Tighten back to actual ink pixels inside dilated box
            sub = clean_mask[y:y + ch, x:x + cw]
            ys, xs = np.where(sub > 0)
            if ys.size == 0:
                continue
            bx1 = max(0, x + int(xs.min()) - 3)
            by1 = max(0, y + int(ys.min()) - 3)
            bx2 = min(w, x + int(xs.max()) + 4)
            by2 = min(h, y + int(ys.max()) + 4)
            raw_boxes.append([bx1, by1, bx2, by2])

        # Merge horizontally aligned pieces that sit on the same row within combed-grid spacing
        raw_boxes.sort(key=lambda b: (b[1], b[0]))
        merged: List[List[int]] = []
        combed_flags: List[bool] = []

        for box in raw_boxes:
            if not merged:
                merged.append(box)
                continue
            prev = merged[-1]
            yc_prev = 0.5 * (prev[1] + prev[3])
            yc_curr = 0.5 * (box[1] + box[3])
            h_avg = 0.5 * ((prev[3] - prev[1]) + (box[3] - box[1]))
            h_gap = box[0] - prev[2]

            # Check if there are vertical combed tick bars between/across prev and box
            row_y1 = max(0, min(prev[1], box[1]) - 4)
            row_y2 = min(h, max(prev[3], box[3]) + 4)
            span_x1 = max(0, min(prev[0], box[0]))
            span_x2 = min(w, max(prev[2], box[2]))
            tick_slice = tick_lines[row_y1:row_y2, span_x1:span_x2]
            tick_cols = np.sum(np.max(tick_slice > 0, axis=0))

            # Merge if same line and either close word gap OR inside same combed grid (tick_cols >= 2)
            same_row = abs(yc_prev - yc_curr) <= max(10.0, h_avg * 0.75)
            max_merge_gap = max(22, int(w * 0.048)) if tick_cols >= 2 else max(18, int(w * 0.032))
            if same_row and -6 <= h_gap <= max_merge_gap:
                merged[-1] = [
                    min(prev[0], box[0]),
                    min(prev[1], box[1]),
                    max(prev[2], box[2]),
                    max(prev[3], box[3]),
                ]
            else:
                merged.append(box)

        for box in merged:
            bx1, by1, bx2, by2 = box
            tick_slice = tick_lines[max(0, by1 - 5):min(h, by2 + 5), bx1:bx2]
            # Count distinct vertical divider peaks
            col_hits = np.max(tick_slice > 0, axis=0).astype(np.uint8)
            transitions = int(np.sum((col_hits[1:] == 1) & (col_hits[:-1] == 0)))
            combed_flags.append(transitions >= 3)

        return merged, combed_flags

    def _detect_text_lines(self, text_mask: np.ndarray, h: int, w: int) -> List[List[int]]:
        # Moderate horizontal kernel merges letters into word/phrase labels without crossing column gaps
        kw = max(9, int(w * 0.011))
        kh = 2
        closed = cv2.morphologyEx(text_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)))
        dil = cv2.dilate(closed, cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, kw // 2), 1)), iterations=1)

        num, _, stats, _ = cv2.connectedComponentsWithStats(dil)
        boxes: List[List[int]] = []
        for i in range(1, num):
            x, y, cw, ch, area = stats[i]
            if cw < self.min_box_w or ch < self.min_box_h or area < 18:
                continue
            if cw > w * 0.90 and ch > h * 0.20:
                continue
            if ch > max(55, int(h * 0.045)):
                # Split vertically stacked printed lines if accidentally merged
                sub = text_mask[y:y + ch, x:x + cw]
                proj = np.sum(sub > 0, axis=1)
                in_l = False
                sy = 0
                for ry in range(ch):
                    if proj[ry] > 2 and not in_l:
                        in_l = True
                        sy = ry
                    elif proj[ry] <= 2 and in_l:
                        in_l = False
                        if ry - sy >= self.min_box_h:
                            boxes.append([max(0, x - 2), max(0, y + sy - 2), min(w, x + cw + 2), min(h, y + ry + 2)])
                if in_l and ch - sy >= self.min_box_h:
                    boxes.append([max(0, x - 2), max(0, y + sy - 2), min(w, x + cw + 2), min(h, y + ch + 2)])
            else:
                boxes.append([max(0, x - 2), max(0, y - 2), min(w, x + cw + 2), min(h, y + ch + 2)])

        boxes.sort(key=lambda b: (b[1], b[0]))
        return boxes

    @staticmethod
    def _looks_like_underline_value(
        box: List[int], h_lines: np.ndarray, tick_lines: np.ndarray, gray: np.ndarray
    ) -> bool:
        x1, y1, x2, y2 = box
        gh, gw = gray.shape[:2]
        below_y1 = min(gh - 1, y2 - 2)
        below_y2 = min(gh, y2 + 6)
        if below_y2 <= below_y1:
            return False
        underline_density = float(np.mean(h_lines[below_y1:below_y2, x1:x2] > 0))
        tick_hits = int(np.sum(np.max(tick_lines[y1:y2, x1:x2] > 0, axis=0)))
        return underline_density > 0.25 or tick_hits >= 4

    def select_candidate_key_region_ids(
        self,
        regions: List[DetectedRegion],
        img_width: int,
        img_height: int,
    ) -> set[str]:
        """
        Pre-filters printed boxes to ONLY those spatially adjacent to a handwritten
        value or a CHECKED checkbox so OCR does not waste time on legal boilerplate.
        """
        printed = [r for r in regions if r.region_type == "printed"]
        handwritten = [r for r in regions if r.region_type == "handwritten"]
        checkboxes = [r for r in regions if r.region_type == "checkbox" and r.checkbox_state == "CHECKED"]

        keep_ids: set[str] = set()
        for val in handwritten:
            vx1, vy1, vx2, vy2 = val.bbox
            vc_y = 0.5 * (vy1 + vy2)
            vh = max(1, vy2 - vy1)
            for key in printed:
                kx1, ky1, kx2, ky2 = key.bbox
                kc_y = 0.5 * (ky1 + ky2)
                kh = max(1, ky2 - ky1)
                same_row = abs(kc_y - vc_y) <= max(vh, kh) * 0.95 and (-12 <= (vx1 - kx2) <= img_width * 0.45)
                above_cell = (-4 <= (vy1 - ky2) <= max(48, int(kh * 2.8))) and (
                    max(0, min(kx2, vx2) - max(kx1, vx1)) > 0 or abs(kx1 - vx1) <= max(48, int(img_width * 0.06))
                )
                if same_row or above_cell:
                    keep_ids.add(key.region_id)

        for cb in checkboxes:
            cx1, cy1, cx2, cy2 = cb.bbox
            cc_y = 0.5 * (cy1 + cy2)
            ch = max(1, cy2 - cy1)
            for key in printed:
                kx1, ky1, kx2, ky2 = key.bbox
                kc_y = 0.5 * (ky1 + ky2)
                if abs(kc_y - cc_y) <= max(ch, ky2 - ky1) * 0.9 and (-4 <= (kx1 - cx2) <= max(80, int(img_width * 0.14))):
                    keep_ids.add(key.region_id)

        return keep_ids

    def pair_regions(
        self,
        regions: List[DetectedRegion],
        img_width: int,
        img_height: int,
    ) -> List[KeyValuePair]:
        """
        Spatially associates printed labels (keys) with handwritten entries and checked checkboxes (values).
        Supports:
          1. Same-line right-of-label (`Name:  [Pranav]`)
          2. Next-line / same-cell below-label (`PIN Code` above `411038`)
          3. Combed-grid / boxed-character fields
          4. Checked checkboxes -> option text to the right
        """
        printed = [r for r in regions if r.region_type == "printed" and r.text.strip()]
        handwritten = [r for r in regions if r.region_type == "handwritten" and r.text.strip()]
        checkboxes = [r for r in regions if r.region_type == "checkbox" and r.checkbox_state == "CHECKED"]

        pairs: List[KeyValuePair] = []
        pair_idx = 1

        # 1. Pair handwritten values with nearest printed label
        for val in handwritten:
            vx1, vy1, vx2, vy2 = val.bbox
            vc_y = 0.5 * (vy1 + vy2)
            vh = max(1, vy2 - vy1)

            best_key: Optional[DetectedRegion] = None
            best_score = float("inf")
            best_method = "unpaired"

            # Rule A: Same-line left label (printed label to the left of handwritten value)
            for key in printed:
                kx1, ky1, kx2, ky2 = key.bbox
                kc_y = 0.5 * (ky1 + ky2)
                kh = max(1, ky2 - ky1)
                if abs(kc_y - vc_y) > max(vh, kh) * 0.95:
                    continue
                gap = vx1 - kx2
                if -12 <= gap <= img_width * 0.45:
                    # Penalize if another handwritten box sits directly between key and val
                    blocked = any(
                        other is not val
                        and abs(0.5 * (other.bbox[1] + other.bbox[3]) - vc_y) <= max(vh, kh)
                        and kx2 <= other.bbox[0] < vx1
                        for other in handwritten
                    )
                    if blocked:
                        continue
                    score = max(0.0, float(gap))
                    if key.text.rstrip().endswith((":", "-", "no.", "no.:", "is:-")):
                        score *= 0.65
                    if score < best_score:
                        best_score = score
                        best_key = key
                        best_method = "combed_grid" if val.is_combed else "right_of_label"

            # Rule B: Below-label (printed header immediately above value, e.g. table cells or stacked labels)
            if best_key is None:
                for key in printed:
                    kx1, ky1, kx2, ky2 = key.bbox
                    kh = max(1, ky2 - ky1)
                    v_gap = vy1 - ky2
                    if not (-4 <= v_gap <= max(48, int(kh * 2.8))):
                        continue
                    x_overlap = max(0, min(kx2, vx2) - max(kx1, vx1))
                    aligned_left = abs(kx1 - vx1) <= max(48, int(img_width * 0.06))
                    if x_overlap > 0 or aligned_left:
                        dist = float(v_gap) + 0.35 * abs(kx1 - vx1)
                        if dist < best_score:
                            best_score = dist
                            best_key = key
                            best_method = "combed_grid" if val.is_combed else "below_label"

            inferred_type, _ = infer_field_type_from_key(best_key.text if best_key else "", is_combed=val.is_combed)
            key_conf = best_key.confidence if best_key else 0.0
            comp_conf = round(val.confidence if best_key is None else (0.35 * key_conf + 0.65 * val.confidence), 4)
            status = "AUTO_ACCEPT" if comp_conf >= 0.85 else ("REVIEW" if comp_conf >= 0.60 else "LOW_CONFIDENCE")

            pairs.append(
                KeyValuePair(
                    pair_id=f"kv_{pair_idx:03d}",
                    key_region_id=best_key.region_id if best_key else None,
                    value_region_id=val.region_id,
                    key_text=best_key.text if best_key else f"Unlabeled Field {pair_idx}",
                    value_text=val.text,
                    raw_value_text=val.raw_text or val.text,
                    key_bbox=best_key.bbox if best_key else None,
                    value_bbox=val.bbox,
                    key_norm_bbox=best_key.norm_bbox if best_key else None,
                    value_norm_bbox=val.norm_bbox,
                    key_confidence=round(key_conf, 4),
                    value_confidence=round(val.confidence, 4),
                    composite_confidence=comp_conf,
                    pairing_method=best_method,
                    expected_type=inferred_type,
                    status=status,
                    key_crop_path=best_key.crop_path if best_key else "",
                    value_crop_path=val.crop_path,
                )
            )
            pair_idx += 1

        # 2. Pair checked checkboxes with their option label immediately to the right
        for cb in checkboxes:
            cx1, cy1, cx2, cy2 = cb.bbox
            cc_y = 0.5 * (cy1 + cy2)
            ch = max(1, cy2 - cy1)
            opt_key: Optional[DetectedRegion] = None
            best_gap = float("inf")
            for key in printed:
                kx1, ky1, kx2, ky2 = key.bbox
                kc_y = 0.5 * (ky1 + ky2)
                if abs(kc_y - cc_y) <= max(ch, ky2 - ky1) * 0.9:
                    gap = kx1 - cx2
                    if -4 <= gap <= max(80, int(img_width * 0.12)) and gap < best_gap:
                        best_gap = float(gap)
                        opt_key = key

            label_text = opt_key.text if opt_key else f"Checkbox ({cb.region_id})"
            pairs.append(
                KeyValuePair(
                    pair_id=f"kv_{pair_idx:03d}",
                    key_region_id=opt_key.region_id if opt_key else None,
                    value_region_id=cb.region_id,
                    key_text=label_text,
                    value_text="CHECKED",
                    raw_value_text="CHECKED",
                    key_bbox=opt_key.bbox if opt_key else None,
                    value_bbox=cb.bbox,
                    key_norm_bbox=opt_key.norm_bbox if opt_key else None,
                    value_norm_bbox=cb.norm_bbox,
                    key_confidence=round(opt_key.confidence, 4) if opt_key else 1.0,
                    value_confidence=round(cb.checkbox_conf, 4),
                    composite_confidence=round(cb.checkbox_conf, 4),
                    pairing_method="checkbox_option",
                    expected_type="checkbox",
                    status="AUTO_ACCEPT" if cb.checkbox_conf >= 0.85 else "REVIEW",
                    key_crop_path=opt_key.crop_path if opt_key else "",
                    value_crop_path=cb.crop_path,
                )
            )
            pair_idx += 1

        pairs.sort(key=lambda p: (p.value_bbox[1], p.value_bbox[0]))
        return pairs
