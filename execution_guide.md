# SpecForm — Execution & Verification Guide

This guide details how to install dependencies on the `D:` drive, launch the **SpecForm** web UI, and verify the offline-first English Document AI pipeline (`doc_extractor`) on Windows.

---

## 1. Environment Setup (D: Drive, Zero C: Drive Cache)

All runtime environments and model caches are kept under `D:\specform` to avoid filling the `C:` drive.

### Step 1: Create & Activate Virtual Environment (Python 3.10)
```powershell
cd D:\specform
New-Item -ItemType Directory -Force -Path D:\pip_temp | Out-Null
$env:TEMP = "D:\pip_temp"
$env:TMP = "D:\pip_temp"
$env:PIP_CACHE_DIR = "D:\pip_temp\pip_cache"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

C:\Users\Admin\AppData\Local\Programs\Python\Python310\python.exe -m venv D:\specform\.venv
D:\specform\.venv\Scripts\Activate.ps1
```

### Step 2: Install PaddleOCR & Core Dependencies
```powershell
$env:PADDLE_PDX_CACHE_HOME = "D:\specform\doc_extractor\models\paddle_cache"
$env:PADDLEX_HOME = "D:\specform\doc_extractor\models\paddle_cache"

python -m pip install --upgrade pip
pip install paddlepaddle paddleocr opencv-python-headless pillow numpy pydantic requests fastapi uvicorn rapidfuzz
```
*(Optional: clean temporary pip downloads afterward with `Remove-Item -Recurse -Force D:\pip_temp`.)*

---

## 2. Launching the SpecForm Web UI

```powershell
cd D:\specform
D:\specform\.venv\Scripts\Activate.ps1
python -m doc_extractor.web_app --host 127.0.0.1 --port 8000
```

Startup logs show the active OCR backend (e.g., `PaddleOCR (en)`) and whether local Ollama (`gemma3:4b`) is reachable.  
Open **http://127.0.0.1:8000** in your browser:
1. Choose **Upload Image** or **Scan Image (Camera)**.
2. Keep **Auto-Detect Any English Form (Printed + Handwritten + KV)** selected (or pick a template).
3. Click **Extract Boxes & Key-Value Pairs**.
4. Inspect color-coded boxes on the canvas overlay (blue dashed = Printed Keys, green solid = Handwritten Values, amber = Checkboxes), edit any Key or Value inline, click **Save Edits**, or click **Export JSON**.

---

## 3. Running Automated & Sample Image Tests

All test images and test scripts live under `D:\specform\tests\`:

```powershell
# 1. Comprehensive 11-scenario unit, KV-pairing, air-gap, and layout detection suite
python -m unittest tests/test_comprehensive.py -v

# 2. Standalone English auto-detection + KV pairing verification
python tests/verify_form.py

# 3. Multi-page synthetic form extraction harness
python tests/test_harness.py

# 4. Non-interactive auto-detection CLI on sample English forms
python tests/test_handwritten_cli.py tests/images/test_image1.jpeg --auto
python tests/test_handwritten_cli.py tests/images/test_image2.jpeg --auto

# 5. End-to-end sample extraction, SQLite WAL persistence, and flaky sync recovery
python tests/test_form_sync.py
```

---

## 4. Offline & Air-Gap Behavior

* **Zero required cloud APIs:** Detection, preprocessing, OCR (`PaddleOCR` / `Tesseract` / cached `TrOCR`), validation, and SQLite WAL storage (`data/specform_records.db`) run locally.
* **Local LLM Reviewer (`gemma3:4b` via Ollama):** Completely optional—if Ollama is not running at `http://127.0.0.1:11434`, SpecForm automatically falls back to deterministic `rule_fallback`.
* **Air-Gap Verification:** `test_10_offline_airgap_guarantee` in `tests/test_comprehensive.py` hooks `socket.socket.connect` to prove extraction performs zero outbound network calls.
