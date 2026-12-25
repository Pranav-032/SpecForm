"""
tests/test_handwritten_cli.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Interactive & Batch English Form Verification CLI for SpecForm.
Supports:
  1. Auto full-form detection & Key-Value pairing (`--auto <image_path>`)
  2. Interactive Tkinter bounding-box selection + field-type tagging (`<image_path>`)
"""

from __future__ import annotations

import argparse
import sys
import time
import tkinter as tk
from pathlib import Path
from PIL import Image, ImageTk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from doc_extractor import ExtractorConfig, FormExtractionEngine
from doc_extractor.engines import get_ocr_engine
from doc_extractor.reviewer import SemanticReviewer


FIELD_TYPE_MENU = {
    "1": ("english_text", "english"),
    "2": ("person_name", "english"),
    "3": ("phone", "digits"),
    "4": ("aadhaar", "digits"),
    "5": ("date", "digits"),
    "6": ("pincode", "digits"),
    "7": ("email", "english"),
    "8": ("street_address", "english"),
    "9": ("checkbox", "english"),
}


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    """Prints a clean ASCII table with properly padded rows and columns."""
    if not rows:
        print("  (No results)")
        return
    str_rows = [[str(cell).replace("\n", " ") for cell in row] for row in rows]
    col_widths = [
        max(len(headers[i]), *(len(r[i]) for r in str_rows))
        for i in range(len(headers))
    ]
    border = "+" + "+".join("-" * (w + 2) for w in col_widths) + "+"
    fmt_row = lambda r: "|" + "|".join(f" {r[i].ljust(col_widths[i])} " for i in range(len(headers))) + "|"

    print(border)
    print(fmt_row(headers))
    print(border)
    for row in str_rows:
        print(fmt_row(row))
    print(border)


def select_boxes_interactively(image_path: str) -> list[dict]:
    """Opens a Tkinter canvas to capture bounding boxes and tag them with English field types."""
    resolved_path = Path(image_path).resolve()
    if not resolved_path.exists():
        sys.exit(f"[ERROR] Image file not found: {resolved_path}")

    pil_img = Image.open(resolved_path).convert("RGB")
    orig_w, orig_h = pil_img.size

    max_disp_h = 800
    scale = min(1.0, max_disp_h / float(orig_h))
    disp_w, disp_h = int(orig_w * scale), int(orig_h * scale)
    disp_img = pil_img.resize((disp_w, disp_h), Image.Resampling.LANCZOS)

    clicks: list[tuple[int, int]] = []
    boxes: list[list[int]] = []

    root = tk.Tk()
    root.title(f"SpecForm Box Selector - {resolved_path.name} | ENTER=Done | R=Reset | ESC=Cancel")

    tk_img = ImageTk.PhotoImage(disp_img)
    canvas = tk.Canvas(root, width=disp_w, height=disp_h, cursor="cross")
    canvas.pack()
    canvas.create_image(0, 0, anchor="nw", image=tk_img)

    def on_click(event):
        clicks.append((event.x, event.y))
        r = 3
        canvas.create_oval(
            event.x - r, event.y - r, event.x + r, event.y + r,
            fill="#ff2222", outline="#ff2222", tags="overlay"
        )
        if len(clicks) % 2 == 0:
            p1, p2 = clicks[-2], clicks[-1]
            x1, y1 = min(p1[0], p2[0]), min(p1[1], p2[1])
            x2, y2 = max(p1[0], p2[0]), max(p1[1], p2[1])
            canvas.create_rectangle(x1, y1, x2, y2, outline="#00cc44", width=2, tags="overlay")
            orig_box = [
                int(round(x1 / scale)),
                int(round(y1 / scale)),
                int(round(x2 / scale)),
                int(round(y2 / scale)),
            ]
            boxes.append(orig_box)
            canvas.create_text(
                x1, max(12, y1 - 8), text=f"Box {len(boxes)}", anchor="sw",
                fill="#00aa33", font=("Arial", 10, "bold"), tags="overlay",
            )

    def on_key(event):
        if event.keysym in ("Return", "space"):
            root.destroy()
        elif event.keysym in ("r", "R"):
            clicks.clear()
            boxes.clear()
            canvas.delete("overlay")
        elif event.keysym == "Escape":
            root.destroy()
            sys.exit("Cancelled by user.")

    canvas.bind("<Button-1>", on_click)
    root.bind("<Key>", on_key)
    root.lift()
    root.focus_force()
    root.mainloop()

    if not boxes:
        sys.exit("[!] No bounding boxes were selected.")

    print(
        "Options: [1] English Text  [2] Person Name  [3] Phone  [4] Aadhaar  [5] Date\n"
        "         [6] PIN Code      [7] Email        [8] Address [9] Checkbox\n"
    )
    fields = []
    for idx, bbox in enumerate(boxes, start=1):
        choice = input(f"Box {idx} {bbox} -> Enter type [1-9] (default=1): ").strip() or "1"
        expected_type, lang = FIELD_TYPE_MENU.get(choice, ("english_text", "english"))
        is_multi = False
        is_combed = False
        if expected_type != "checkbox":
            is_multi = input(f"  Is Box {idx} multi-line? [y/N]: ").strip().lower() == "y"
            is_combed = input(f"  Is Box {idx} combed-cell? [y/N]: ").strip().lower() == "y"
        fields.append(
            {
                "field_id": f"field_{idx}",
                "label": f"Box {idx} ({expected_type})",
                "bbox": bbox,
                "expected_type": expected_type,
                "lang": lang,
                "is_multiline": is_multi,
                "is_combed": is_combed,
            }
        )
    return fields


def main() -> None:
    parser = argparse.ArgumentParser(description="SpecForm English CLI Tester")
    parser.add_argument("image", nargs="?", default=str(PROJECT_ROOT / "tests" / "images" / "test_image2.jpeg"))
    parser.add_argument("--auto", action="store_true", help="Run full-form auto detection & KV pairing without GUI.")
    args = parser.parse_args()

    cfg = ExtractorConfig()
    router = get_ocr_engine("english", cfg.model_dir, config=cfg)
    reviewer = SemanticReviewer(cfg)
    print(f"Python: {sys.executable}")
    print(
        f"PaddleOCR: {router.paddle_en.is_available} | TrOCR: {router.trocr.is_available} | "
        f"Tesseract: {router.tesseract.is_available} | Ollama: {reviewer.ollama_alive}"
    )
    print(f"Active OCR: {router.active_engines_summary()}")

    engine = FormExtractionEngine(cfg)
    t0 = time.perf_counter()
    if args.auto:
        result = engine.extract_auto(args.image, document_id=f"CLI_{Path(args.image).stem}")
        elapsed = time.perf_counter() - t0
        print(f"\nDetected {result.total_fields} regions and {result.total_kv_pairs} key-value pairs in {elapsed:.2f}s:\n")
        headers = ["Method", "Key (Printed)", "Value (Extracted)", "Conf", "Status"]
        rows = [
            [
                p.pairing_method,
                p.key_text or "",
                p.value_text or "",
                f"{p.composite_confidence:.2f}",
                p.status.value,
            ]
            for p in result.pages[0].kv_pairs
        ]
        print_table(headers, rows)
    else:
        fields = select_boxes_interactively(args.image)
        result = engine.extract({
            "document_id": "CLI_MANUAL",
            "pages": [{"page_number": 1, "image_path": args.image, "fields": fields}],
        })
        elapsed = time.perf_counter() - t0
        data = result.to_dict()
        extracted_fields = data.get("pages", [{}])[0].get("fields", [])

        print(f"\nExtraction complete in {elapsed:.2f}s:\n")
        headers = ["Field ID", "Type", "Extracted Text", "Conf", "Status"]
        rows = [
            [
                f.get("field_id", ""),
                f.get("expected_type", ""),
                f.get("final_text", f.get("value_text", f.get("raw_text", ""))),
                f"{float(f.get('confidence', f.get('composite_confidence', 0.0))):.2f}",
                str(f.get("status", "")),
            ]
            for f in extracted_fields
        ]
        print_table(headers, rows)


if __name__ == "__main__":
    main()
