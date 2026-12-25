import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

INPUT_DIR = Path(r"C:\Users\Vaibhav\Desktop\ASYNAPSE2.0\input_forms\form1\page1")
FORM_NAME = "eci_form_6"
PAGE_NAME = "page_1"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class Page1Template:
    form_name: str
    page_name: str
    template_path: Path
    pts: np.ndarray
    descriptors: np.ndarray


def resolve_project_root(script_path: Path) -> Path:
    if script_path.parent.name.lower() in {"form_detection", "bounding_boxes", "input_forms"}:
        return script_path.parent.parent
    return script_path.parent


def load_gray(image_path: Path) -> np.ndarray:
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    return img


def preprocess(gray: np.ndarray) -> np.ndarray:
    denoised = cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    return clahe.apply(denoised)


def setup_page1_template(project_root: Path, input_dir: Path) -> Path:
    template_path = project_root / "form_detection" / FORM_NAME / PAGE_NAME / "template.png"
    if template_path.exists() and template_path.stat().st_size > 0:
        return template_path

    candidates = [
        input_dir / "Form_6_English-1.png",
        input_dir / "template.png",
        project_root / "Form_6_English-1.png",
    ]
    for src in candidates:
        if src.exists() and src.is_file() and src.stat().st_size > 0:
            template_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(template_path), load_gray(src))
            print(f"Created template at: {template_path} (from {src.name})", flush=True)
            return template_path

    raise FileNotFoundError(
        f"No reference image found to create {template_path}. Place Form_6_English-1.png in {input_dir}."
    )


class Page1Detector:
    def __init__(self, template_path: Path, nfeatures: int = 3000, min_inliers: int = 15) -> None:
        self.min_inliers = min_inliers
        self.orb = cv2.ORB_create(nfeatures=nfeatures)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.template = self._build_template(template_path)

    def _build_template(self, template_path: Path) -> Page1Template:
        gray = load_gray(template_path)
        proc = preprocess(gray)
        kps, des = self.orb.detectAndCompute(proc, None)
        if des is None or len(kps) < self.min_inliers:
            raise RuntimeError(f"Not enough ORB features in template: {template_path}")

        return Page1Template(
            form_name=FORM_NAME,
            page_name=PAGE_NAME,
            template_path=template_path,
            pts=np.float32([kp.pt for kp in kps]),
            descriptors=des,
        )

    def detect(self, image_path: Path) -> dict[str, Any]:
        gray = load_gray(image_path)
        proc = preprocess(gray)
        kps, des = self.orb.detectAndCompute(proc, None)

        if des is None or len(kps) < self.min_inliers:
            return {
                "detected": False,
                "form_name": "unknown",
                "page_name": "unknown",
                "inliers": 0 if kps is None else len(kps),
            }

        q_pts = np.float32([kp.pt for kp in kps])
        knn = self.matcher.knnMatch(des, self.template.descriptors, k=2)
        good = [
            pair[0]
            for pair in knn
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
        ]

        inliers = 0
        if len(good) >= self.min_inliers:
            src = np.float32([q_pts[m.queryIdx] for m in good]).reshape(-1, 1, 2)
            dst = np.float32([self.template.pts[m.trainIdx] for m in good]).reshape(-1, 1, 2)
            homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            if homography is not None and mask is not None:
                inliers = int(mask.sum())

        detected = inliers >= self.min_inliers
        return {
            "detected": detected,
            "form_name": self.template.form_name if detected else "unknown",
            "page_name": self.template.page_name if detected else "unknown",
            "inliers": inliers,
            "template_path": str(self.template.template_path),
        }


def save_result(project_root: Path, image_path: Path, result: dict[str, Any]) -> Path:
    if result["detected"]:
        out_dir = project_root / "bounding_boxes" / result["form_name"] / result["page_name"]
    else:
        out_dir = project_root / "bounding_boxes" / "unrecognized"

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{image_path.stem}_page1_detection.json"
    payload = {
        "source_image": str(image_path),
        "detected": result["detected"],
        "form_name": result["form_name"],
        "page_name": result["page_name"],
        "inliers": result["inliers"],
        "template_path": result.get("template_path"),
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_file


def main() -> None:
    project_root = resolve_project_root(Path(__file__).resolve())
    INPUT_DIR.mkdir(parents=True, exist_ok=True)

    template_path = setup_page1_template(project_root=project_root, input_dir=INPUT_DIR)
    detector = Page1Detector(template_path=template_path)

    images = [
        p.resolve()
        for p in sorted(INPUT_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and p.stat().st_size > 0
    ]

    if not images:
        print(f"No images found in: {INPUT_DIR}", flush=True)
        return

    for img_path in images:
        res = detector.detect(img_path)
        saved_to = save_result(project_root=project_root, image_path=img_path, result=res)
        print(f"File     : {img_path.name}", flush=True)
        print(f"Detected : {res['detected']}", flush=True)
        print(f"Form     : {res['form_name']} ({res['page_name']})", flush=True)
        print(f"Inliers  : {res['inliers']}", flush=True)
        print(f"Saved to : {saved_to}\n", flush=True)


if __name__ == "__main__":
    main()