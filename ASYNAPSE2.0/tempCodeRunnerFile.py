import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_IMAGE = Path(r"C:\Users\Vaibhav\Desktop\ASYNAPSE2.0\input_forms\form1\page1\Form_6_English-1.png")
FORM_NAME = "eci_form_6"
PAGE_NAME = "page_1"
MAX_WORKING_WIDTH = 1800
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

# Normalized anchor points (x, y in 0..1) on the template representing stable layout landmarks
# across top, upper-middle, lower-middle, and bottom sections of Form-6.
TEMPLATE_ANCHORS_NORM: list[tuple[str, float, float]] = [
    ("top_left_emblem", 0.07, 0.06),
    ("top_center_header", 0.50, 0.07),
    ("top_right_form_no", 0.86, 0.07),
    ("sec1a_left", 0.14, 0.25),
    ("sec1a_right", 0.68, 0.25),
    ("photo_box_top", 0.87, 0.28),
    ("sec1b_left", 0.14, 0.36),
    ("sec2_relative_left", 0.14, 0.48),
    ("sec3_mobile_left", 0.20, 0.58),
    ("sec5_aadhaar_left", 0.20, 0.66),
    ("sec6_gender_left", 0.25, 0.72),
    ("sec8_address_top_left", 0.22, 0.88),
    ("sec8_address_bottom_right", 0.82, 0.95),
]

INDIVIDUAL_CHECKBOX_SUBBOXES: dict[str, list[tuple[str, list[float]]]] = {
    "relative_type_checkboxes": [
        ("father", [0.052, 0.461, 0.088, 0.481]),
        ("mother", [0.212, 0.461, 0.248, 0.481]),
        ("husband", [0.401, 0.461, 0.437, 0.481]),
        ("wife", [0.590, 0.461, 0.626, 0.481]),
        ("legal_guardian", [0.052, 0.483, 0.088, 0.502]),
    ],
    "gender_checkboxes": [
        ("male", [0.210, 0.717, 0.245, 0.735]),
        ("female", [0.368, 0.717, 0.403, 0.735]),
        ("third_gender", [0.525, 0.717, 0.560, 0.735]),
    ],
    "age_proof_checkboxes": [
        ("doc_1_birth_certificate", [0.083, 0.790, 0.116, 0.806]),
        ("doc_2_aadhaar_card", [0.083, 0.808, 0.116, 0.824]),
        ("doc_3_pan_card", [0.369, 0.808, 0.402, 0.824]),
        ("doc_4_driving_license", [0.614, 0.808, 0.647, 0.824]),
        ("doc_5_class_10_12_cert", [0.083, 0.826, 0.116, 0.842]),
        ("doc_6_indian_passport", [0.614, 0.826, 0.647, 0.842]),
    ],
}

MUTUALLY_EXCLUSIVE_GROUPS = {"relative_type_checkboxes", "gender_checkboxes"}
CHECKBOX_CLASSES = {"checkbox_group", "gender_checkbox", "age_proof_checkbox"}


def resolve_project_root(script_path: Path) -> Path:
    if script_path.parent.name.lower() in {
        "form_detection",
        "bounding_boxes",
        "input_forms",
        "ocr",
        "extract",
        "extraction",
    }:
        return script_path.parent.parent
    return script_path.parent


def prompt_user_for_image() -> Path:
    """Asks the user to upload/select an image via file picker, with terminal path fallback."""
    print("Please select/upload a form image when the file dialog opens...", flush=True)
    selected_path: Path | None = None

    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        chosen = filedialog.askopenfilename(
            title="Upload Form Image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),
                ("All files", "*.*"),
            ],
        )
        root.destroy()
        if chosen:
            selected_path = Path(chosen).expanduser().resolve()
    except Exception:
        selected_path = None

    if selected_path is not None and selected_path.exists() and selected_path.is_file():
        return selected_path

    raw_input = input(
        f"Enter image file path (or press Enter to use default [{DEFAULT_IMAGE}]): "
    ).strip().strip('"').strip("'")

    if not raw_input:
        return DEFAULT_IMAGE.resolve()

    candidate = Path(raw_input).expanduser()
    candidate = candidate if candidate.is_absolute() else (Path.cwd() / candidate)
    return candidate.resolve()


def load_grayscale(image_path: Path) -> np.ndarray:
    if not image_path.exists() or not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image format '{image_path.suffix}' for file: {image_path}")
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        raise ValueError(f"Failed to read or decode image: {image_path}")
    return img


def resize_to_working_width(gray: np.ndarray, max_width: int = MAX_WORKING_WIDTH) -> tuple[np.ndarray, float]:
    h, w = gray.shape[:2]
    if w <= max_width:
        return gray.copy(), 1.0
    scale = max_width / float(w)
    new_size = (max_width, max(1, int(round(h * scale))))
    return cv2.resize(gray, new_size, interpolation=cv2.INTER_AREA), scale


def preprocess_gray(gray: np.ndarray) -> np.ndarray:
    denoised = cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    return clahe.apply(denoised)


def compute_anchor_local_offsets(
    proc_gray: np.ndarray,
    tpl_proc_gray: np.ndarray,
    h_mat: np.ndarray,
    patch_radius: int = 45,
    search_radius: int = 16,
) -> list[dict[str, Any]]:
    """
    Projects template anchor points into the input image via h_mat and checks local
    patch alignment around each anchor so we can measure local residual drift.
    """
    th, tw = tpl_proc_gray.shape[:2]
    ih, iw = proc_gray.shape[:2]

    try:
        h_inv = np.linalg.inv(h_mat)
    except np.linalg.LinAlgError:
        return []

    anchor_records: list[dict[str, Any]] = []
    for name, nx, ny in TEMPLATE_ANCHORS_NORM:
        tx = int(round(nx * tw))
        ty = int(round(ny * th))

        tx1, ty1 = max(0, tx - patch_radius), max(0, ty - patch_radius)
        tx2, ty2 = min(tw, tx + patch_radius), min(th, ty + patch_radius)
        if (tx2 - tx1) < 24 or (ty2 - ty1) < 24:
            continue

        tpl_patch = tpl_proc_gray[ty1:ty2, tx1:tx2]

        # Expected position in input image
        pt_tpl = np.array([[[float(tx), float(ty)]]], dtype=np.float32)
        pt_src = cv2.perspectiveTransform(pt_tpl, h_inv)[0, 0]
        sx, sy = int(round(pt_src[0])), int(round(pt_src[1]))

        pw, ph = (tx2 - tx1), (ty2 - ty1)
        wx1 = max(0, sx - pw // 2 - search_radius)
        wy1 = max(0, sy - ph // 2 - search_radius)
        wx2 = min(iw, sx + pw // 2 + search_radius)
        wy2 = min(ih, sy + ph // 2 + search_radius)

        if (wx2 - wx1) < pw or (wy2 - wy1) < ph:
            continue

        search_win = proc_gray[wy1:wy2, wx1:wx2]
        res = cv2.matchTemplate(search_win, tpl_patch, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)

        matched_cx = wx1 + max_loc[0] + pw // 2
        matched_cy = wy1 + max_loc[1] + ph // 2

        # Map matched input point back into template coordinates to see residual drift
        pt_matched_tpl = cv2.perspectiveTransform(
            np.array([[[float(matched_cx), float(matched_cy)]]], dtype=np.float32),
            h_mat,
        )[0, 0]

        drift_x = float(pt_matched_tpl[0] - tx)
        drift_y = float(pt_matched_tpl[1] - ty)

        anchor_records.append(
            {
                "name": name,
                "tpl_xy": [tx, ty],
                "score": round(float(max_val), 4),
                "drift_px": [round(drift_x, 2), round(drift_y, 2)],
            }
        )

    return anchor_records


def align_and_detect(
    proc_gray: np.ndarray,
    tpl_proc_gray: np.ndarray | None,
    nfeatures: int = 3500,
    min_inliers: int = 12,
) -> tuple[np.ndarray, dict[str, Any]]:
    if tpl_proc_gray is None:
        return (
            proc_gray.copy(),
            {
                "form_detected": False,
                "form_name": "unknown",
                "page_name": "unknown",
                "aligned": False,
                "method": "none",
                "inliers": 0,
                "anchors": [],
            },
        )

    th, tw = tpl_proc_gray.shape[:2]
    if proc_gray.shape == tpl_proc_gray.shape and np.array_equal(proc_gray, tpl_proc_gray):
        return (
            proc_gray.copy(),
            {
                "form_detected": True,
                "form_name": FORM_NAME,
                "page_name": PAGE_NAME,
                "aligned": True,
                "method": "exact_match",
                "inliers": -1,
                "anchors": [],
            },
        )

    orb = cv2.ORB_create(nfeatures=nfeatures)
    kp1, des1 = orb.detectAndCompute(proc_gray, None)
    kp2, des2 = orb.detectAndCompute(tpl_proc_gray, None)

    if des1 is None or des2 is None or len(kp1) < min_inliers or len(kp2) < min_inliers:
        return (
            proc_gray.copy(),
            {
                "form_detected": False,
                "form_name": "unknown",
                "page_name": "unknown",
                "aligned": False,
                "method": "orb_ransac_anchored",
                "inliers": 0,
                "reason": "insufficient_keypoints",
                "anchors": [],
            },
        )

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = matcher.knnMatch(des1, des2, k=2)
    good = [pair[0] for pair in knn if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]

    if len(good) < min_inliers:
        return (
            proc_gray.copy(),
            {
                "form_detected": False,
                "form_name": "unknown",
                "page_name": "unknown",
                "aligned": False,
                "method": "orb_ransac_anchored",
                "inliers": 0,
                "reason": "insufficient_good_matches",
                "anchors": [],
            },
        )

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    h_mat, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 4.0)

    if h_mat is None or mask is None:
        return (
            proc_gray.copy(),
            {
                "form_detected": False,
                "form_name": "unknown",
                "page_name": "unknown",
                "aligned": False,
                "method": "orb_ransac_anchored",
                "inliers": 0,
                "reason": "homography_failed",
                "anchors": [],
            },
        )

    inliers = int(mask.sum())
    detected = inliers >= min_inliers
    if not detected:
        return (
            proc_gray.copy(),
            {
                "form_detected": False,
                "form_name": "unknown",
                "page_name": "unknown",
                "aligned": False,
                "method": "orb_ransac_anchored",
                "inliers": inliers,
                "reason": "below_min_inliers",
                "anchors": [],
            },
        )

    anchors = compute_anchor_local_offsets(proc_gray, tpl_proc_gray, h_mat)

    warped = cv2.warpPerspective(
        proc_gray,
        h_mat,
        (tw, th),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return (
        warped,
        {
            "form_detected": True,
            "form_name": FORM_NAME,
            "page_name": PAGE_NAME,
            "aligned": True,
            "method": "orb_ransac_anchored",
            "inliers": inliers,
            "anchors": anchors,
        },
    )


def apply_nearest_anchor_nudge(
    bbox_px: list[int],
    anchors: list[dict[str, Any]],
    img_w: int,
    img_h: int,
    max_nudge_px: float = 10.0,
    min_anchor_score: float = 0.35,
) -> list[int]:
    """
    Gently nudges a box by the distance-weighted drift of nearby high-confidence anchor points.
    """
    valid_anchors = [a for a in anchors if float(a.get("score", 0.0)) >= min_anchor_score]
    if not valid_anchors:
        return bbox_px

    x1, y1, x2, y2 = bbox_px
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    weighted_dx = 0.0
    weighted_dy = 0.0
    total_w = 0.0

    for a in valid_anchors:
        ax, ay = float(a["tpl_xy"][0]), float(a["tpl_xy"][1])
        dist = float(np.hypot(cx - ax, cy - ay))
        w_val = float(a["score"]) / (1.0 + (dist / 250.0) ** 2)
        dx, dy = float(a["drift_px"][0]), float(a["drift_px"][1])
        weighted_dx += w_val * dx
        weighted_dy += w_val * dy
        total_w += w_val

    if total_w <= 1e-6:
        return bbox_px

    nudge_x = float(np.clip(weighted_dx / total_w, -max_nudge_px, max_nudge_px))
    nudge_y = float(np.clip(weighted_dy / total_w, -max_nudge_px, max_nudge_px))

    nx1 = max(0, min(img_w - 2, int(round(x1 + nudge_x))))
    ny1 = max(0, min(img_h - 2, int(round(y1 + nudge_y))))
    nx2 = max(nx1 + 1, min(img_w, int(round(x2 + nudge_x))))
    ny2 = max(ny1 + 1, min(img_h, int(round(y2 + nudge_y))))
    return [nx1, ny1, nx2, ny2]


def interior_ink_mask(crop_gray: np.ndarray, border_trim: float = 0.18) -> np.ndarray:
    h, w = crop_gray.shape[:2]
    if h < 4 or w < 4:
        return np.zeros((max(1, h), max(1, w)), dtype=np.uint8)

    dx = max(1, int(round(w * border_trim)))
    dy = max(1, int(round(h * border_trim)))
    inner = crop_gray[dy : h - dy, dx : w - dx] if (w - 2 * dx >= 3 and h - 2 * dy >= 3) else crop_gray

    blurred = cv2.GaussianBlur(inner, (3, 3), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask


def measure_ink_ratio(crop_gray: np.ndarray) -> float:
    if crop_gray.size == 0:
        return 0.0
    _, thresh = cv2.threshold(crop_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return round(float(np.count_nonzero(thresh)) / float(crop_gray.size), 4)


def score_single_checkbox(
    aligned_gray: np.ndarray,
    tpl_aligned_gray: np.ndarray | None,
    bbox_px: list[int],
    tick_threshold: float,
    min_blob_pixels: int = 8,
) -> dict[str, Any]:
    x1, y1, x2, y2 = bbox_px
    h, w = aligned_gray.shape[:2]
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(x1 + 1, min(w, x2))
    y2 = max(y1 + 1, min(h, y2))

    scan_mask = interior_ink_mask(aligned_gray[y1:y2, x1:x2])

    if tpl_aligned_gray is not None and tpl_aligned_gray.shape == aligned_gray.shape:
        tpl_mask = interior_ink_mask(tpl_aligned_gray[y1:y2, x1:x2])
        tpl_dilated = cv2.dilate(tpl_mask, np.ones((3, 3), np.uint8), iterations=1)
        added_mask = cv2.bitwise_and(scan_mask, cv2.bitwise_not(tpl_dilated))
    else:
        added_mask = scan_mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(added_mask, connectivity=8)
    clean_mask = np.zeros_like(added_mask)
    max_area = 0
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= min_blob_pixels:
            clean_mask[labels == lbl] = 255
            if area > max_area:
                max_area = area

    ink_ratio = round(float(np.count_nonzero(clean_mask)) / float(max(1, clean_mask.size)), 4)
    return {
        "bbox": [x1, y1, x2, y2],
        "ink_ratio": ink_ratio,
        "max_component_area": max_area,
        "checked": ink_ratio >= tick_threshold,
    }


def detect_ticks(
    boxes_data: dict[str, Any],
    aligned_gray: np.ndarray,
    tpl_aligned_gray: np.ndarray | None,
    anchors: list[dict[str, Any]],
    tick_threshold: float = 0.05,
) -> tuple[dict[str, str | None], list[dict[str, Any]]]:
    h, w = aligned_gray.shape[:2]
    targets: list[dict[str, Any]] = []

    for box in boxes_data.get("boxes", []):
        field_id = str(box["field_id"])
        field_class = str(box["field_class"])

        if field_id in INDIVIDUAL_CHECKBOX_SUBBOXES:
            is_excl = field_id in MUTUALLY_EXCLUSIVE_GROUPS
            for opt_name, norm_sub in INDIVIDUAL_CHECKBOX_SUBBOXES[field_id]:
                nx1, ny1, nx2, ny2 = norm_sub
                px_sub = [
                    int(round(nx1 * w)),
                    int(round(ny1 * h)),
                    int(round(nx2 * w)),
                    int(round(ny2 * h)),
                ]
                px_sub = apply_nearest_anchor_nudge(px_sub, anchors, w, h)
                targets.append(
                    {
                        "checkbox_id": f"{field_id}.{opt_name}",
                        "group_id": field_id,
                        "option_name": opt_name,
                        "field_class": field_class,
                        "mutually_exclusive": is_excl,
                        "bbox": px_sub,
                    }
                )
        elif field_id in {"aadhaar_checkbox", "no_aadhaar_checkbox"}:
            if "norm_bbox" in box and len(box["norm_bbox"]) == 4:
                nx1, ny1, nx2, ny2 = [float(v) for v in box["norm_bbox"]]
                px_box = [
                    int(round(nx1 * w)),
                    int(round(ny1 * h)),
                    int(round(nx2 * w)),
                    int(round(ny2 * h)),
                ]
            else:
                px_box = [int(v) for v in box["bbox"]]
            px_box = apply_nearest_anchor_nudge(px_box, anchors, w, h)
            targets.append(
                {
                    "checkbox_id": field_id,
                    "group_id": "aadhaar_selection",
                    "option_name": field_id,
                    "field_class": field_class,
                    "mutually_exclusive": True,
                    "bbox": px_box,
                }
            )

    scored: list[dict[str, Any]] = []
    for t in targets:
        res = score_single_checkbox(
            aligned_gray=aligned_gray,
            tpl_aligned_gray=tpl_aligned_gray,
            bbox_px=t["bbox"],
            tick_threshold=tick_threshold,
        )
        scored.append({**t, **res})

    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in scored:
        grouped.setdefault(item["group_id"], []).append(item)

    selected_exclusive: dict[str, str | None] = {}
    for gid, items in grouped.items():
        if items and items[0]["mutually_exclusive"]:
            winners = [it for it in items if it["checked"]]
            best = max(winners, key=lambda x: x["ink_ratio"]) if winners else None
            for it in items:
                it["selected"] = best is not None and it["checkbox_id"] == best["checkbox_id"]
            selected_exclusive[gid] = best["option_name"] if best else None
        else:
            for it in items:
                it["selected"] = bool(it["checked"])
            selected_exclusive[gid] = None

    return selected_exclusive, scored


def collect_field_regions(
    boxes_data: dict[str, Any],
    aligned_gray: np.ndarray,
    anchors: list[dict[str, Any]],
    crops_dir: Path,
) -> dict[str, Any]:
    h, w = aligned_gray.shape[:2]
    fields_out: dict[str, Any] = {}
    crops_dir.mkdir(parents=True, exist_ok=True)

    for box in boxes_data.get("boxes", []):
        field_id = str(box["field_id"])
        field_class = str(box["field_class"])

        if "norm_bbox" in box and len(box["norm_bbox"]) == 4:
            nx1, ny1, nx2, ny2 = [float(v) for v in box["norm_bbox"]]
            x1 = max(0, min(w - 1, int(round(nx1 * w))))
            y1 = max(0, min(h - 1, int(round(ny1 * h))))
            x2 = max(x1 + 1, min(w, int(round(nx2 * w))))
            y2 = max(y1 + 1, min(h, int(round(ny2 * h))))
        else:
            x1, y1, x2, y2 = [int(v) for v in box["bbox"]]

        x1, y1, x2, y2 = apply_nearest_anchor_nudge([x1, y1, x2, y2], anchors, w, h)

        crop = aligned_gray[y1:y2, x1:x2]
        cpath = crops_dir / f"{field_id}.png"
        crop_path_str: str | None = None
        if crop.size > 0:
            cv2.imwrite(str(cpath), crop)
            crop_path_str = str(cpath)

        kind = (
            "image"
            if field_class == "photo_box"
            else ("checkbox_group" if (field_class in CHECKBOX_CLASSES or "checkbox" in field_id) else "ready_for_ocr")
        )

        fields_out[field_id] = {
            "field_class": field_class,
            "kind": kind,
            "bbox": [x1, y1, x2, y2],
            "ink_ratio": measure_ink_ratio(crop),
            "crop_path": crop_path_str,
        }

    return fields_out


def main() -> None:
    project_root = resolve_project_root(Path(__file__).resolve())
    boxes_path = project_root / "bounding_boxes" / FORM_NAME / PAGE_NAME / "boxes.json"
    if not boxes_path.exists():
        raise FileNotFoundError(f"Missing {boxes_path}. Generate bounding boxes first.")

    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1]).expanduser()
        image_path = image_path if image_path.is_absolute() else (Path.cwd() / image_path)
        image_path = image_path.resolve()
    else:
        image_path = prompt_user_for_image()

    raw_gray = load_grayscale(image_path)
    raw_h, raw_w = raw_gray.shape[:2]

    resized_gray, scale = resize_to_working_width(raw_gray, max_width=MAX_WORKING_WIDTH)
    proc_gray = preprocess_gray(resized_gray)

    tpl_path = project_root / "form_detection" / FORM_NAME / PAGE_NAME / "template.png"
    tpl_proc_gray: np.ndarray | None = None
    if tpl_path.exists() and tpl_path.stat().st_size > 0:
        tpl_raw = load_grayscale(tpl_path)
        tpl_resized, _ = resize_to_working_width(tpl_raw, max_width=MAX_WORKING_WIDTH)
        tpl_proc_gray = preprocess_gray(tpl_resized)

    aligned_gray, detection_meta = align_and_detect(proc_gray, tpl_proc_gray)
    boxes_data = json.loads(boxes_path.read_text(encoding="utf-8"))

    out_dir = project_root / "extract" / "outputs" / image_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    aligned_img_path = out_dir / f"{image_path.stem}_aligned.png"
    cv2.imwrite(str(aligned_img_path), aligned_gray)

    anchors = detection_meta.get("anchors", [])
    selected_exclusive, ticks_detail = detect_ticks(
        boxes_data=boxes_data,
        aligned_gray=aligned_gray,
        tpl_aligned_gray=tpl_proc_gray,
        anchors=anchors,
        tick_threshold=0.05,
    )

    crops_dir = out_dir / "crops"
    fields_data = collect_field_regions(
        boxes_data=boxes_data,
        aligned_gray=aligned_gray,
        anchors=anchors,
        crops_dir=crops_dir,
    )

    vis = cv2.cvtColor(aligned_gray, cv2.COLOR_GRAY2BGR)
    for item in ticks_detail:
        x1, y1, x2, y2 = item["bbox"]
        sel = bool(item["selected"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 180, 0) if sel else (180, 180, 180), 3 if sel else 1)
    for a in anchors:
        if float(a.get("score", 0.0)) >= 0.35:
            ax, ay = int(a["tpl_xy"][0]), int(a["tpl_xy"][1])
            cv2.circle(vis, (ax, ay), 6, (255, 140, 0), 2)

    preview_path = out_dir / f"{image_path.stem}_preview.png"
    cv2.imwrite(str(preview_path), vis)

    output_payload: dict[str, Any] = {
        "source_image": str(image_path),
        "ocr_enabled": False,
        "preprocessing": {
            "original_shape": [raw_h, raw_w],
            "resize_scale": round(scale, 6),
            "working_shape": list(aligned_gray.shape[:2]),
            "aligned_image": str(aligned_img_path),
            "preview_image": str(preview_path),
        },
        "detection": detection_meta,
        "checkboxes": {
            "threshold": 0.05,
            "selected_exclusive": selected_exclusive,
            "all_boxes": ticks_detail,
        },
        "fields": fields_data,
    }

    result_json_path = out_dir / f"{image_path.stem}_pipeline_output.json"
    result_json_path.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")

    print(json.dumps(output_payload, indent=2), flush=True)
    print(f"\nSaved output JSON: {result_json_path}", flush=True)


if __name__ == "__main__":
    main()