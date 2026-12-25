# SpecForm — Offline English Form OCR & Spatial Key-Value Extractor

**SpecForm** is an offline-first, English-only Document AI pipeline and interactive web application that detects **both printed form labels and handwritten entries** on arbitrary English paper forms, pairs keys with values spatially, preserves field-level confidence scores, and lets users inspect and edit results directly over an interactive bounding-box overlay.

---

## Key Capabilities

1. **General English Form Layout Detection (`doc_extractor/detector.py`)**
   - Automatically detects **printed labels/keys** (sky-blue dashed overlay), **handwritten values** (emerald-green solid overlay, supporting ballpoint ink, underlines, and combed-character grids), and **checkboxes** (amber overlay with `CHECKED` / `UNCHECKED` state).
   - Works out of the box on arbitrary English forms—no fixed template required—while also supporting optional JSON template presets (`ASYNAPSE2.0`).

2. **Spatial Key–Value Association**
   - Associates printed labels with their matching handwritten values or checked options via:
     - **Same-line right-of-label** (`Name:` → `Pranav`)
     - **Next-line / table-cell below-label** (`PIN Code` → `411038`)
     - **Combed-grid boxed characters** (`Mobile No.` → `9823415678`)
     - **Checked checkbox options** (`[✓] Father` → `Father: CHECKED`)

3. **Multi-Engine Local-First English OCR (`doc_extractor/engines.py`)**
   - **PyTorch TrOCR** (`microsoft/trocr-base-handwritten`) for handwritten English text and numbers (auto-caches locally in `doc_extractor/models/hf_cache` for offline reuse).
   - **Tesseract OCR** (`eng`, optional local binary) for fast printed labels and digit-whitelisted ensembles.
   - **PaddleOCR** (`en`, optional) fallback when installed.
   - **Ollama Vision / Reviewer** (`gemma3:4b`, optional at `http://127.0.0.1:11434`) for local LLM OCR cleanup and key-value normalization (gracefully falls back to deterministic rules when Ollama is stopped).

4. **Deterministic Guardrails & Confidence Scoring (`doc_extractor/validator.py`)**
   - Repairs numeric OCR confusions (`O`→`0`, `S`→`5`, `l`→`1`) strictly on numeric fields while protecting alphanumeric IDs.
   - Validates 10-digit phone numbers, dates (`DD/MM/YYYY`), emails, PIN/ZIP codes, and 12-digit Verhoeff checksums.
   - Emits per-field and composite confidence scores gated as `AUTO_ACCEPT`, `REVIEW`, or `LOW_CONFIDENCE`.

5. **Interactive Web UI & Offline SQLite WAL Persistence (`doc_extractor/web_app.py`, `doc_extractor/static/index.html`)**
   - Supports **Upload Image** and **Scan Image (Camera)**.
   - Displays distinct color-coded bounding boxes and Key → Value connector lines on an interactive `<canvas>` overlay.
   - Supports inline editing of both printed keys and handwritten values, JSON export, SQLite WAL persistence (`data/specform_records.db`), and fault-tolerant background queue syncing.

---

## Project Structure

```text
.
├── doc_extractor/
│   ├── __init__.py          # FormExtractionEngine (extract_auto & template extract)
│   ├── config.py            # English-only ExtractorConfig & confidence thresholds
│   ├── detector.py          # OpenCV printed/handwritten/checkbox detector + KV pairing
│   ├── preprocess.py        # Normalization, border stripping, combed-grid cleanup, line split
│   ├── engines.py           # PyTorch TrOCR, Tesseract ('eng'), PaddleOCR ('en'), Ollama fallback
│   ├── onnx_engines.py      # Backward-compatibility engine exports
│   ├── validator.py         # Deterministic regex, digit repair, Verhoeff & confidence guardrails
│   ├── reviewer.py          # Optional local Ollama (gemma3:4b) English KV post-processor
│   ├── storage.py           # SQLite WAL offline persistence store
│   ├── sync_worker.py       # Retry-safe outbox sync worker with idempotency keys
│   ├── api.py               # Optional FastAPI endpoints
│   ├── web_app.py           # Zero-dependency local HTTP server + REST API
│   └── static/
│       └── index.html       # Interactive Upload/Scan + Canvas BBox Overlay + KV Editor UI
├── tests/
│   ├── images/              # Sample English form test images (test_image1.jpeg, test_image2.jpeg)
│   ├── test_comprehensive.py# Unit & layout detection/KV pairing test suite
│   ├── test_form_sync.py    # End-to-end extraction + SQLite WAL + flaky sync tests
│   ├── test_harness.py      # Synthetic multi-page English extraction harness
│   ├── test_handwritten_cli.py # Interactive Tkinter & --auto CLI verifier
│   └── verify_form.py       # Standalone auto-detection verification script
├── ASYNAPSE2.0/             # Optional ECI Form-6 layout templates & ORB alignment scripts
├── requirements.txt
└── .gitignore
```

---

## Local Windows Setup

1. **Create and activate a virtual environment (or use your existing Python 3.10–3.13 environment):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **(Recommended) Install Tesseract OCR for fast printed-label detection:**
   - Install Tesseract for Windows (e.g., `C:\Program Files\Tesseract-OCR\tesseract.exe`) and ensure `tesseract` is on your `PATH`.
   - On first run with `offline_mode=False` (default), `PyTorchTrOCREngine` caches `microsoft/trocr-base-handwritten` into `doc_extractor/models/hf_cache` so subsequent runs operate fully offline.

3. **(Optional) Local Ollama Semantic Reviewer:**
   - If you run Ollama locally (`http://127.0.0.1:11434`) with `gemma3:4b`:
     ```powershell
     ollama pull gemma3:4b
     ```
   - If Ollama is not running, SpecForm automatically degrades to deterministic `rule_fallback`.

---

## Launch the Web UI

```powershell
python -m doc_extractor.web_app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000** in your browser:
1. Choose **Upload Image** or **Scan Image (Camera)**.
2. Keep **Auto-Detect Any English Form (Printed + Handwritten + KV)** selected.
3. Click **Extract Boxes & Key-Value Pairs**.
4. Inspect color-coded boxes on the image canvas, click any box or table row to highlight its Key → Value link, edit keys/values inline, click **Save Edits**, or click **Export JSON**.

---

## Running Tests

```powershell
# Run comprehensive unit, layout detection, KV pairing, and air-gap tests
python -m unittest tests/test_comprehensive.py -v

# Run standalone auto-detection verification
python tests/verify_form.py

# Run synthetic multi-page harness
python tests/test_harness.py

# Run CLI auto-detection on a sample image
python tests/test_handwritten_cli.py tests/images/test_image2.jpeg --auto

# Run end-to-end sample image extraction & SQLite sync verification
python tests/test_form_sync.py
```
