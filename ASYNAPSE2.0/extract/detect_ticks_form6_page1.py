import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_IMAGE = Path(r"C:\Users\Vaibhav\Desktop\ASYNAPSE2.0\input_forms\form1\page1\Form_6_English-1.png")
FORM_NAME = "eci_form_6"
PAGE_NAME = "page_1"

# Sub-boxes [x1, y1, x2, y2] in normalized coordinates (0.0..1.0) for individual checkboxes
# inside the multi-option groups on ECI Form-6 Page 1.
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


def resolve_project_root(script_path: Path) -> Path:
    if script_path.parent.name.lower() in {
        "form_detection",
        "bounding_boxes",
        "input_forms",
        "ocr",
        "extract",
    }:
        return script_path.parent.parent
    return script_path.parent


def align_to_template(
    image_gray: np.ndarray, template_gray: np.ndarray, min_inliers: int = 12
) -> tuple[np.ndarray, bool, int]:
    if image_gray.shape == template_gray.shape and np.array_equal(image_gray, template_gray):
        return image_gray, True, -1

    orb = cv2.ORB_create(nfeatures=3500)
    kp1, des1 = orb.detectAndCompute(image_gray, None)
    kp2, des2 = orb.detectAndCompute(template_gray, None)

    if des1 is None or des2 is None or len(kp1) < min_inliers or len(kp2) < min_inliers:
        return image_gray, False, 0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = matcher.knnMatch(des1, des2, k=2)
    good = [pair[0] for pair in knn if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
    if len(good) < min_inliers:
        return image_gray, False, 0

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    h_mat, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
    if h_mat is None or mask is None:
        return image_gray, False, 0

    inliers = int(mask.sum())
    if inliers < min_inliers:
        return image_gray, False, inliers

    th, tw = template_gray.shape[:2]
    warped = cv2.warpPerspective(
        image_gray,
        h_mat,
        (tw, th),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped, True, inliers


def interior_ink_mask(crop_gray: np.ndarray, border_trim: float = 0.18) -> np.ndarray:
    """Returns binary mask (255 = dark ink) inside the trimmed checkbox interior."""
    h, w = crop_gray.shape[:2]
    if h < 4 or w < 4:
        return np.zeros((max(1, h), max(1, w)), dtype=np.uint8)

    dx = max(1, int(round(w * border_trim)))
    dy = max(1, int(round(h * border_trim)))
    if w - 2 * dx >= 3 and h - 2 * dy >= 3:
        inner = crop_gray[dy : h - dy, dx : w - dx]
    else:
        inner = crop_gray

    blurred = cv2.GaussianBlur(inner, (3, 3), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask


def score_single_checkbox(
    aligned_gray: np.ndarray,
    template_gray: np.ndarray | None,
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

    if template_gray is not None and template_gray.shape == aligned_gray.shape:
        tpl_mask = interior_ink_mask(template_gray[y1:y2, x1:x2])
        tpl_dilated = cv2.dilate(tpl_mask, np.ones((3, 3), np.uint8), iterations=1)
        added_mask = cv2.bitwise_and(scan_mask, cv2.bitwise_not(tpl_dilated))
    else:
        added_mask = scan_mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(added_mask, connectivity=8)
    clean_mask = np.zeros_like(added_mask)
    max_component_area = 0
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= min_blob_pixels:
            clean_mask[labels == lbl] = 255
            if area > max_component_area:
                max_component_area = area

    total_px = max(1, int(clean_mask.size))
    ink_ratio = round(float(np.count_nonzero(clean_mask)) / float(total_px), 4)

    return {
        "bbox": [x1, y1, x2, y2],
        "ink_ratio": ink_ratio,
        "max_component_area": max_component_area,
        "checked": ink_ratio >= tick_threshold,
    }


def collect_checkbox_targets(boxes_data: dict[str, Any], img_w: int, img_h: int) -> list[dict[str, Any]]:
    targets: list[dict[str, Any]] = []
    for box in boxes_data.get("boxes", []):
        field_id = str(box["field_id"])
        field_class = str(box["field_class"])

        if field_id in INDIVIDUAL_CHECKBOX_SUBBOXES:
            group_exclusive = field_id in MUTUALLY_EXCLUSIVE_GROUPS
            for opt_name, norm_sub in INDIVIDUAL_CHECKBOX_SUBBOXES[field_id]:
                nx1, ny1, nx2, ny2 = norm_sub
                px_box = [
                    int(round(nx1 * img_w)),
                    int(round(ny1 * img_h)),
                    int(round(nx2 * img_w)),
                    int(round(ny2 * img_h)),
                ]
                targets.append(
                    {
                        "checkbox_id": f"{field_id}.{opt_name}",
                        "group_id": field_id,
                        "option_name": opt_name,
                        "field_class": field_class,
                        "mutually_exclusive": group_exclusive,
                        "bbox": px_box,
                    }
                )
        elif field_id in {"aadhaar_checkbox", "no_aadhaar_checkbox"}:
            if "norm_bbox" in box and len(box["norm_bbox"]) == 4:
                nx1, ny1, nx2, ny2 = [float(v) for v in box["norm_bbox"]]
                px_box = [
                    int(round(nx1 * img_w)),
                    int(round(ny1 * img_h)),
                    int(round(nx2 * img_w)),
                    int(round(ny2 * img_h)),
                ]
            else:
                px_box = [int(v) for v in box["bbox"]]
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
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect tick marks inside checkboxes on ECI Form-6 Page 1.")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE, help="Path to form page image.")
    parser.add_argument("--template", type=Path, default=None, help="Optional blank template.png for diffing & alignment.")
    parser.add_argument("--threshold", type=float, default=0.05, help="Minimum ink ratio inside box to count as ticked.")
    args = parser.parse_args()

    project_root = resolve_project_root(Path(__file__).resolve())
    bbox_dir = project_root / "bounding_boxes" / FORM_NAME / PAGE_NAME
    boxes_path = bbox_dir / "boxes.json"
    if not boxes_path.exists():
        raise FileNotFoundError(f"Missing {boxes_path}. Generate bounding boxes first.")

    if not args.image.exists():
        raise FileNotFoundError(f"Input image not found: {args.image}")

    img_color = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if img_color is None:
        raise ValueError(f"Could not read image: {args.image}")
    working_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)

    default_tpl = project_root / "form_detection" / FORM_NAME / PAGE_NAME / "template.png"
    tpl_path = args.template if args.template else (default_tpl if default_tpl.exists() else None)
    tpl_gray = cv2.imread(str(tpl_path), cv2.IMREAD_GRAYSCALE) if tpl_path and tpl_path.exists() else None

    aligned_info = {"used_template": False, "aligned": False, "inliers": 0}
    if tpl_gray is not None:
        working_gray, ok, inliers = align_to_template(working_gray, tpl_gray)
        aligned_info = {"used_template": True, "aligned": ok, "inliers": inliers}

    h, w = working_gray.shape[:2]
    boxes_data = json.loads(boxes_path.read_text(encoding="utf-8"))
    targets = collect_checkbox_targets(boxes_data, img_w=w, img_h=h)

    scored: list[dict[str, Any]] = []
    for t in targets:
        res = score_single_checkbox(
            aligned_gray=working_gray,
            template_gray=tpl_gray,
            bbox_px=t["bbox"],
            tick_threshold=args.threshold,
        )
        scored.append({**t, **res})

    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in scored:
        grouped.setdefault(item["group_id"], []).append(item)

    selected_by_group: dict[str, str | None] = {}
    for gid, items in grouped.items():
        if items and items[0]["mutually_exclusive"]:
            candidates = [it for it in items if it["checked"]]
            winner = max(candidates, key=lambda x: x["ink_ratio"]) if candidates else None
            for it in items:
                it["selected"] = winner is not None and it["checkbox_id"] == winner["checkbox_id"]
            selected_by_group[gid] = winner["option_name"] if winner else None
        else:
            for it in items:
                it["selected"] = bool(it["checked"])
            selected_by_group[gid] = None

    vis = cv2.cvtColor(working_gray, cv2.COLOR_GRAY2BGR)
    for it in scored:
        x1, y1, x2, y2 = it["bbox"]
        is_sel = bool(it["selected"])
        color = (0, 180, 0) if is_sel else (180, 180, 180)
        thickness = 3 if is_sel else 1
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
        if is_sel:
            cv2.putText(
                vis,
                it["option_name"],
                (x1, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 150, 0),
                1,
                cv2.LINE_AA,
            )

    out_dir = bbox_dir / "extractions"
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_path = out_dir / f"{args.image.stem}_ticks_preview.png"
    json_path = out_dir / f"{args.image.stem}_ticks.json"
    cv2.imwrite(str(preview_path), vis)

    payload = {
        "form_name": FORM_NAME,
        "page_name": PAGE_NAME,
        "source_image": str(args.image),
        "threshold": args.threshold,
        "alignment": aligned_info,
        "selected_exclusive_options": selected_by_group,
        "checkboxes": scored,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Saved ticks JSON   : {json_path}", flush=True)
    print(f"Saved ticks preview: {preview_path}", flush=True)
    print(f"Exclusive selections: {selected_by_group}", flush=True)
    for it in scored:
        print(
            f"  - {it['checkbox_id']:<42} | ratio={it['ink_ratio']:.4f} | selected={it['selected']}",
            flush=True,
        )


if __name__ == "__main__":
    main()