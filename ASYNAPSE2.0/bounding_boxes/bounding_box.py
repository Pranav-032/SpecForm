import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_IMAGE = Path(r"C:\Users\Vaibhav\Desktop\ASYNAPSE2.0\input_forms\form1\page1\Form_6_English-1.png")
FORM_NAME = "eci_form_6"
PAGE_NAME = "page_1"

# Accurately fitted normalized [x1, y1, x2, y2] boxes (0.0 to 1.0 of width/height)
# measured directly on Form-6 Page 1 layout (age_proof_other_doc removed).
ACCURATE_NORMALIZED_BOXES: list[tuple[str, str, list[float]]] = [
    ("form_no", "office_field", [0.808, 0.066, 0.942, 0.080]),
    ("assembly_constituency_no", "constituency_text", [0.501, 0.151, 0.540, 0.170]),
    ("assembly_constituency_name", "constituency_text", [0.625, 0.151, 0.942, 0.170]),
    ("parliamentary_constituency_no", "constituency_text", [0.501, 0.170, 0.540, 0.188]),
    ("parliamentary_constituency_name", "constituency_text", [0.625, 0.170, 0.942, 0.188]),
    ("name_official_first_middle", "name_grid", [0.045, 0.247, 0.773, 0.283]),
    ("name_official_surname", "name_grid", [0.188, 0.298, 0.773, 0.317]),
    ("passport_photo", "photo_box", [0.799, 0.248, 0.944, 0.365]),
    ("name_english_first_middle", "name_grid", [0.045, 0.363, 0.773, 0.399]),
    ("name_english_surname", "name_grid", [0.188, 0.402, 0.773, 0.421]),
    ("relative_type_checkboxes", "checkbox_group", [0.051, 0.459, 0.720, 0.503]),
    ("relative_name_official", "relative_name_grid", [0.049, 0.509, 0.948, 0.527]),
    ("relative_name_english", "relative_name_grid", [0.049, 0.547, 0.948, 0.565]),
    ("mobile_no_grid", "contact_field", [0.493, 0.580, 0.810, 0.615]),
    ("email_id", "contact_field", [0.405, 0.616, 0.810, 0.633]),
    ("aadhaar_checkbox", "aadhaar_field", [0.083, 0.664, 0.116, 0.681]),
    ("aadhaar_number_grid", "aadhaar_field", [0.336, 0.664, 0.714, 0.681]),
    ("no_aadhaar_checkbox", "aadhaar_field", [0.083, 0.691, 0.116, 0.708]),
    ("gender_checkboxes", "gender_checkbox", [0.210, 0.717, 0.664, 0.735]),
    ("dob_dd_mm_yyyy_grid", "dob_field", [0.274, 0.739, 0.588, 0.757]),
    ("age_proof_checkboxes", "age_proof_checkbox", [0.083, 0.788, 0.779, 0.843]),
    ("present_address_full", "address_block", [0.146, 0.874, 0.947, 0.963]),
]

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "office_field": (180, 105, 255),
    "constituency_text": (255, 140, 0),
    "name_grid": (0, 170, 0),
    "photo_box": (220, 0, 220),
    "checkbox_group": (0, 140, 255),
    "relative_name_grid": (40, 190, 120),
    "contact_field": (210, 110, 30),
    "aadhaar_field": (0, 180, 210),
    "gender_checkbox": (120, 80, 240),
    "dob_field": (20, 130, 220),
    "age_proof_checkbox": (150, 120, 30),
    "address_block": (0, 0, 220),
}


@dataclass
class BoxItem:
    field_id: str
    field_class: str
    norm_bbox: list[float]
    bbox: list[int]


def resolve_project_root(script_path: Path) -> Path:
    if script_path.parent.name.lower() in {"form_detection", "bounding_boxes", "input_forms"}:
        return script_path.parent.parent
    return script_path.parent


def compute_boxes(width: int, height: int) -> list[BoxItem]:
    items: list[BoxItem] = []
    for field_id, field_class, norm in ACCURATE_NORMALIZED_BOXES:
        nx1, ny1, nx2, ny2 = norm
        x1 = max(0, min(width - 1, int(round(nx1 * width))))
        y1 = max(0, min(height - 1, int(round(ny1 * height))))
        x2 = max(x1 + 1, min(width, int(round(nx2 * width))))
        y2 = max(y1 + 1, min(height, int(round(ny2 * height))))
        items.append(
            BoxItem(
                field_id=field_id,
                field_class=field_class,
                norm_bbox=[round(nx1, 4), round(ny1, 4), round(nx2, 4), round(ny2, 4)],
                bbox=[x1, y1, x2, y2],
            )
        )
    return items


def draw_bounded_boxes(image: np.ndarray, items: list[BoxItem]) -> np.ndarray:
    canvas = image.copy()
    if len(canvas.shape) == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(w, h) / 650)))
    font_scale = max(0.36, min(w, h) / 3200.0)

    for item in items:
        x1, y1, x2, y2 = item.bbox
        color = CLASS_COLORS.get(item.field_class, (0, 0, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        tag = f"{item.field_id} [{item.field_class}]"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ty1 = max(0, y1 - th - 6)
        ty2 = ty1 + th + 5
        tx2 = min(w - 1, x1 + tw + 6)
        cv2.rectangle(canvas, (x1, ty1), (tx2, ty2), color, -1)
        cv2.putText(
            canvas,
            tag,
            (x1 + 3, ty2 - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return canvas


def main() -> None:
    if not DEFAULT_IMAGE.exists():
        raise FileNotFoundError(f"Image not found: {DEFAULT_IMAGE}")

    img = cv2.imread(str(DEFAULT_IMAGE), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image: {DEFAULT_IMAGE}")

    h, w = img.shape[:2]
    items = compute_boxes(width=w, height=h)

    project_root = resolve_project_root(Path(__file__).resolve())
    out_dir = project_root / "bounding_boxes" / FORM_NAME / PAGE_NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "boxes.json"
    preview_path = out_dir / "boxes_preview.png"

    payload: dict[str, Any] = {
        "form_name": FORM_NAME,
        "page_name": PAGE_NAME,
        "source_image": str(DEFAULT_IMAGE),
        "image_size": {"width": w, "height": h},
        "total_boxes": len(items),
        "boxes": [asdict(i) for i in items],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    preview = draw_bounded_boxes(img, items)
    cv2.imwrite(str(preview_path), preview)

    print(f"Total boxes  : {len(items)}", flush=True)
    print(f"Saved JSON   : {json_path}", flush=True)
    print(f"Saved preview: {preview_path}", flush=True)


if __name__ == "__main__":
    main()