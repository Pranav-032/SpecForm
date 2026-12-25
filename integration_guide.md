# SpecForm — Stage Pipeline & Integration Contract

**Package:** `doc_extractor` (SpecForm Offline English Document AI Engine)  
**Modes:** Auto Full-Form Detection + Spatial Key-Value Pairing (`extract_auto`) & Explicit Template Extraction (`extract`)

---

## 1. System Pipeline Overview

```mermaid
flowchart LR
    A["Input Form Image\n(Upload / Camera Scan)"] -->|"auto or template"| B["FormLayoutDetector\n(Printed Keys, Handwritten Values, Checkboxes)"]
    B -->|"Preprocessed Crops"| C["English OCR Router\n(PaddleOCR / Tesseract / TrOCR)"]
    C -->|"Raw Text + Conf"| D["Validator & Optional Ollama\n(gemma3:4b Cleanup + KV Pairing)"]
    D -->|"JSON + Crop Snippets"| E["SQLite WAL + Interactive Overlay UI\n(Editable Keys & Values)"]
```

---

## 2. Python Invocation Contract

### Mode A: Auto-Detect Any English Form (`extract_auto`)
```python
from doc_extractor import FormExtractionEngine, ExtractorConfig

engine = FormExtractionEngine(ExtractorConfig())
result = engine.extract_auto("tests/images/test_image2.jpeg", document_id="sample_01")
data = result.to_dict()

for pair in data["pages"][0]["kv_pairs"]:
    print(f"{pair['key_text']} -> {pair['value_text']} (conf={pair['composite_confidence']})")
```

### Mode B: Explicit Bounding Box Template (`extract`)
```python
from doc_extractor import FormExtractionEngine

engine = FormExtractionEngine()
result = engine.extract({
    "document_id": "FORM_001",
    "pages": [
        {
            "page_number": 1,
            "image_path": "path/to/form_page_1.png",
            "fields": [
                {
                    "field_id": "applicant_name",
                    "label": "Applicant Name",
                    "bbox": [250, 160, 850, 220],
                    "expected_type": "person_name",
                    "lang": "english"
                },
                {
                    "field_id": "applicant_mobile",
                    "label": "Mobile Number",
                    "bbox": [250, 260, 700, 320],
                    "expected_type": "phone",
                    "lang": "digits",
                    "is_combed": True
                }
            ]
        }
    ]
})
```

---

## 3. Supported Field Data Types (`expected_type`)

| `expected_type` | Validation & Normalization Guardrails |
| :--- | :--- |
| `phone` | Repairs numeric OCR confusions (`O`->`0`, `S`->`5`, `I`->`1`), strips `+91`/`91`, validates 10-digit numbers. |
| `aadhaar` | Repairs digit confusion, verifies 12-digit **Verhoeff checksum**, formats `XXXX XXXX XXXX`. |
| `date` | Normalizes `DD-MM-YYYY`, `DD.MM.YYYY`, `DDMMYYYY`, and `DD/MM/YYYY` into `DD/MM/YYYY`; filters printed watermarks (`DDMMYYYY`). |
| `pincode` | Validates 5- or 6-digit postal/PIN codes. |
| `email` | Repairs spacing and `(a)` / ` at ` artifacts into standard lowercase email format. |
| `person_name` | Enforces alphabetic characters (strips stray digits) and cleans whitespace. |
| `street_address` / `house_no` | Preserves alphanumeric street numbers, commas, slashes, and `#`. |
| `checkbox` | Bypasses OCR using interior ink density (`CHECKED` / `UNCHECKED`). |
| `english_text` | General English text cleanup and NFKC normalization. |

---

## 4. Output Schema & Status Codes

Each extracted region (`fields`) and Key–Value pair (`kv_pairs`) includes field-level confidence scores and a status gate:

| Status | Threshold | Meaning |
| :--- | :--- | :--- |
| **`AUTO_ACCEPT`** | `>= 0.85` & valid rule | High confidence; pre-accepted in UI. |
| **`REVIEW`** | `0.60 <= conf < 0.85` | Highlighted for quick human verification. |
| **`LOW_CONFIDENCE`** | `< 0.60` or failed rule | Needs manual editing in the UI. |
| **`EMPTY`** | Blank / watermark only | Short-circuited without OCR hallucination. |
