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

# Slight outward padding (dx1, dy1, dx2, dy2 in normalized 0..1 coordinates)
# applied to all boxes so edge characters aren't clipped.
DEFAULT_BOX_PAD_NORM: tuple[float, float, float, float] = (-0.004, -0.004, 0.006, 0.005)

FIELD_EXTRA_PAD_NORM: dict[str, tuple[float, float, float, float]] = {
    "assembly_constituency_name": (-0.005, -0.006, 0.025, 0.010),
    "parliamentary_constituency_name": (-0.005, -0.005, 0.022, 0.008),
    "email_id": (-0.004, -0.004, 0.012, 0.006),
    "present_address_full": (-0.005, -0.005, 0.010, 0.008),
}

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


def align_and_detect(
    proc_gray: np.ndarray,
    tpl_proc_gray: np.ndarray | None,
    nfeatures: int = 4000,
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
                "method": "orb_ransac",
                "inliers": 0,
                "reason": "insufficient_keypoints",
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
                "method": "orb_ransac",
                "inliers": 0,
                "reason": "insufficient_good_matches",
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
                "method": "orb_ransac",
                "inliers": 0,
                "reason": "homography_failed",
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
                "method": "orb_ransac",
                "inliers": inliers,
                "reason": "below_min_inliers",
            },
        )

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
            "method": "orb_ransac",
            "inliers": inliers,
        },
    )


def box_to_px(box: dict[str, Any], w: int, h: int, apply_pad: bool = True) -> list[int]:
    field_id = str(box.get("field_id", ""))
    if "norm_bbox" in box and len(box["norm_bbox"]) == 4:
        nx1, ny1, nx2, ny2 = [float(v) for v in box["norm_bbox"]]
        x1 = int(round(nx1 * w))
        y1 = int(round(ny1 * h))
        x2 = int(round(nx2 * w))
        y2 = int(round(ny2 * h))
    else:
        x1, y1, x2, y2 = [int(v) for v in box["bbox"]]

    if apply_pad:
        pdx1, pdy1, pdx2, pdy2 = DEFAULT_BOX_PAD_NORM
        edx1, edy1, edx2, edy2 = FIELD_EXTRA_PAD_NORM.get(field_id, (0.0, 0.0, 0.0, 0.0))
        x1 += int(round((pdx1 + edx1) * w))
        y1 += int(round((pdy1 + edy1) * h))
        x2 += int(round((pdx2 + edx2) * w))
        y2 += int(round((pdy2 + edy2) * h))

    x1 = max(0, min(w - 2, x1))
    y1 = max(0, min(h - 2, y1))
    x2 = max(x1 + 1, min(w, x2))
    y2 = max(y1 + 1, min(h, y2))
    return [x1, y1, x2, y2]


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
                targets.append(
                    {
                        "checkbox_id": f"{field_id}.{opt_name}",
                        "group_id": field_id,
                        "option_name": opt_name,
                        "field_class": field_class,
                        "mutually_exclusive": is_excl,
                        "bbox": [
                            int(round(nx1 * w)),
                            int(round(ny1 * h)),
                            int(round(nx2 * w)),
                            int(round(ny2 * h)),
                        ],
                    }
                )
        elif field_id in {"aadhaar_checkbox", "no_aadhaar_checkbox"}:
            targets.append(
                {
                    "checkbox_id": field_id,
                    "group_id": "aadhaar_selection",
                    "option_name": field_id,
                    "field_class": field_class,
                    "mutually_exclusive": True,
                    "bbox": box_to_px(box, w, h, apply_pad=False),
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


def collect_field_regions_and_draw_jpg(
    boxes_data: dict[str, Any],
    aligned_gray: np.ndarray,
    form_label: str,
    crops_dir: Path,
    out_jpg_path: Path,
) -> dict[str, Any]:
    h, w = aligned_gray.shape[:2]
    fields_out: dict[str, Any] = {}
    crops_dir.mkdir(parents=True, exist_ok=True)
    out_jpg_path.parent.mkdir(parents=True, exist_ok=True)

    vis = cv2.cvtColor(aligned_gray, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(vis, (0, 0), (w, 34), (25, 25, 25), -1)
    cv2.putText(
        vis,
        f"Detected Form: {form_label}",
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 120),
        2,
        cv2.LINE_AA,
    )

    class_colors: dict[str, tuple[int, int, int]] = {
        "photo_box": (220, 50, 180),
        "checkbox_group": (0, 165, 255),
        "gender_checkbox": (0, 165, 255),
        "age_proof_checkbox": (0, 165, 255),
        "address_block": (60, 60, 220),
    }
    default_color = (40, 180, 40)

    for box in boxes_data.get("boxes", []):
        field_id = str(box.get("field_id", "field"))
        field_class = str(box.get("field_class", ""))
        x1, y1, x2, y2 = box_to_px(box, w, h, apply_pad=True)

        color = class_colors.get(field_class, default_color)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label_y = y1 - 5 if y1 > 48 else min(h - 5, y2 + 14)
        cv2.putText(
            vis,
            field_id,
            (x1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            color,
            1,
            cv2.LINE_AA,
        )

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

    ok = cv2.imwrite(str(out_jpg_path), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise IOError(f"Failed to save JPG image to {out_jpg_path}")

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

    form_type_text = (
        f"{FORM_NAME} / {PAGE_NAME} (inliers={detection_meta.get('inliers', 0)}, {detection_meta.get('method', '')})"
        if detection_meta.get("form_detected")
        else f"unknown ({detection_meta.get('reason', 'not_matched')})"
    )

    out_dir = project_root / "extract" / "outputs" / image_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    aligned_img_path = out_dir / f"{image_path.stem}_aligned.png"
    cv2.imwrite(str(aligned_img_path), aligned_gray)

    out_jpg_path = out_dir / f"{image_path.stem}_bounded_boxes.jpg"
    crops_dir = out_dir / "crops"

    fields_data = collect_field_regions_and_draw_jpg(
        boxes_data=boxes_data,
        aligned_gray=aligned_gray,
        form_label=form_type_text,
        crops_dir=crops_dir,
        out_jpg_path=out_jpg_path,
    )

    selected_exclusive, ticks_detail = detect_ticks(
        boxes_data=boxes_data,
        aligned_gray=aligned_gray,
        tpl_aligned_gray=tpl_proc_gray,
        tick_threshold=0.05,
    )

    output_payload: dict[str, Any] = {
        "source_image": str(image_path),
        "ocr_enabled": False,
        "preprocessing": {
            "original_shape": [raw_h, raw_w],
            "resize_scale": round(scale, 6),
            "working_shape": list(aligned_gray.shape[:2]),
            "aligned_image": str(aligned_img_path),
            "bounded_boxes_jpg": str(out_jpg_path),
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
    print(f"\nSaved bounded-boxes JPG : {out_jpg_path}", flush=True)
    print(f"Saved output JSON       : {result_json_path}", flush=True)


if __name__ == "__main__":
    main()