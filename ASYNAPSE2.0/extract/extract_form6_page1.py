import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_IMAGE = Path(r"C:\Users\Vaibhav\Desktop\ASYNAPSE2.0\input_forms\form1\page1\Form_6_English-1.png")
FORM_NAME = "eci_form_6"
PAGE_NAME = "page_1"

TEXT_AND_GRID_CLASSES = {
    "office_field",
    "constituency_text",
    "name_grid",
    "relative_name_grid",
    "contact_field",
    "aadhaar_field",
    "dob_field",
    "address_block",
}

CHECKBOX_CLASSES = {
    "checkbox_group",
    "gender_checkbox",
    "age_proof_checkbox",
}


def resolve_project_root(script_path: Path) -> Path:
    if script_path.parent.name.lower() in {"form_detection", "bounding_boxes", "input_forms", "ocr"}:
        return script_path.parent.parent
    return script_path.parent


def align_to_template(image_gray: np.ndarray, template_gray: np.ndarray, min_inliers: int = 12) -> tuple[np.ndarray, bool, int]:
    """Aligns image_gray to template_gray using ORB + RANSAC homography. Returns (aligned_img, aligned_ok, inliers)."""
    if image_gray.shape == template_gray.shape and np.array_equal(image_gray, template_gray):
        return image_gray, True, -1

    orb = cv2.ORB_create(nfeatures=3500)
    kp1, des1 = orb.detectAndCompute(image_gray, None)
    kp2, des2 = orb.detectAndCompute(template_gray, None)

    if des1 is None or des2 is None or len(kp1) < min_inliers or len(kp2) < min_inliers:
        return image_gray, False, 0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = matcher.knnMatch(des1, des2, k=2)
    good = [
        pair[0]
        for pair in knn
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
    ]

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


def preprocess_text_crop(crop_gray: np.ndarray, is_grid: bool = False) -> np.ndarray:
    h, w = crop_gray.shape[:2]
    if h < 64:
        scale = 64.0 / max(1, h)
        crop_gray = cv2.resize(
            crop_gray,
            (max(1, int(round(w * scale))), 64),
            interpolation=cv2.INTER_CUBIC,
        )

    denoised = cv2.bilateralFilter(crop_gray, d=5, sigmaColor=45, sigmaSpace=45)
    if is_grid:
        # Lightly suppress long vertical/horizontal grid hairlines while keeping strokes
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
        horiz_lines = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, horiz_kernel)
        vert_lines = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, vert_kernel)
        grid_mask = cv2.min(horiz_lines, vert_lines)
        denoised = np.clip(denoised.astype(np.float32) + 0.25 * (255.0 - grid_mask.astype(np.float32)), 0, 255).astype(np.uint8)

    return denoised


def measure_ink_ratio(crop_gray: np.ndarray) -> float:
    if crop_gray.size == 0:
        return 0.0
    _, thresh = cv2.threshold(crop_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark_pixels = float(np.count_nonzero(thresh))
    return round(dark_pixels / float(crop_gray.size), 4)


def run_ocr(crop_gray: np.ndarray, engine: str, lang: str, psm: int = 6) -> str:
    if engine == "none":
        return ""
    if engine == "tesseract":
        try:
            import pytesseract  # type: ignore

            return pytesseract.image_to_string(crop_gray, lang=lang, config=f"--psm {psm}").strip()
        except Exception as exc:
            return f"[tesseract_error: {exc}]"
    if engine == "easyocr":
        try:
            import easyocr  # type: ignore

            reader = easyocr.Reader([lang], gpu=False, verbose=False)
            lines = reader.readtext(crop_gray, detail=0)
            return " ".join(str(x).strip() for x in lines if str(x).strip())
        except Exception as exc:
            return f"[easyocr_error: {exc}]"
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract fields from ECI Form-6 Page 1 using saved bounding boxes.")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE, help="Path to form page image.")
    parser.add_argument("--template", type=Path, default=None, help="Optional template.png path for homography alignment.")
    parser.add_argument("--ocr", choices=["none", "tesseract", "easyocr"], default="none", help="OCR engine to use.")
    parser.add_argument("--lang", type=str, default="eng", help="OCR language (e.g., 'eng' or 'en').")
    parser.add_argument("--save-crops", action="store_true", help="Save individual cropped field PNGs for inspection.")
    args = parser.parse_args()

    project_root = resolve_project_root(Path(__file__).resolve())
    bbox_dir = project_root / "bounding_boxes" / FORM_NAME / PAGE_NAME
    boxes_json = bbox_dir / "boxes.json"
    if not boxes_json.exists():
        raise FileNotFoundError(f"Missing boxes.json at {boxes_json}. Generate bounding boxes first.")

    if not args.image.exists():
        raise FileNotFoundError(f"Input image not found: {args.image}")

    img_color = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if img_color is None:
        raise ValueError(f"Failed to read image: {args.image}")
    working_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)

    alignment_info: dict[str, Any] = {"used_template": False, "aligned": False, "inliers": 0}
    if args.template and args.template.exists():
        tpl_gray = cv2.imread(str(args.template), cv2.IMREAD_GRAYSCALE)
        if tpl_gray is not None:
            working_gray, ok, inliers = align_to_template(working_gray, tpl_gray)
            alignment_info = {"used_template": True, "aligned": ok, "inliers": inliers}

    h, w = working_gray.shape[:2]
    bbox_data = json.loads(boxes_json.read_text(encoding="utf-8"))
    boxes = bbox_data.get("boxes", [])

    crops_dir = bbox_dir / "crops" / args.image.stem
    if args.save_crops:
        crops_dir.mkdir(parents=True, exist_ok=True)

    extracted_fields: dict[str, Any] = {}
    for box in boxes:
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

        crop_gray = working_gray[y1:y2, x1:x2]
        if args.save_crops and crop_gray.size > 0:
            cv2.imwrite(str(crops_dir / f"{field_id}.png"), crop_gray)

        entry: dict[str, Any] = {
            "field_class": field_class,
            "bbox": [x1, y1, x2, y2],
        }

        if field_class == "photo_box":
            entry["type"] = "image"
            entry["ink_ratio"] = measure_ink_ratio(crop_gray)
        elif field_class in CHECKBOX_CLASSES or field_id in {"aadhaar_checkbox", "no_aadhaar_checkbox"}:
            entry["type"] = "checkbox_region"
            entry["ink_ratio"] = measure_ink_ratio(crop_gray)
        else:
            is_grid = "grid" in field_id or "grid" in field_class
            proc_crop = preprocess_text_crop(crop_gray, is_grid=is_grid)
            entry["type"] = "text"
            entry["ocr_text"] = run_ocr(proc_crop, engine=args.ocr, lang=args.lang, psm=6)

        extracted_fields[field_id] = entry

    out_dir = bbox_dir / "extractions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.image.stem}_extracted.json"

    payload = {
        "form_name": FORM_NAME,
        "page_name": PAGE_NAME,
        "source_image": str(args.image),
        "alignment": alignment_info,
        "ocr_engine": args.ocr,
        "fields": extracted_fields,
    }
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Saved extraction JSON: {out_file}", flush=True)
    for fid, info in extracted_fields.items():
        if info["type"] == "text":
            print(f"  - {fid:<30} | text={repr(info.get('ocr_text', ''))}", flush=True)
        else:
            print(f"  - {fid:<30} | {info['type']} | ink_ratio={info.get('ink_ratio')}", flush=True)


if __name__ == "__main__":
    main()