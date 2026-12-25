# `doc_extractor` Package

Offline-first English Document AI package powering **SpecForm**.

## Modules

- `config.py`: `ExtractorConfig` thresholds, padding ratios, and English OCR/Ollama settings.
- `detector.py`: `FormLayoutDetector` for detecting printed labels, handwritten entries, checkboxes, and spatial Key-Value pairs on any English form.
- `preprocess.py`: Image cleanup, coordinate normalization, combed-grid divider removal, checkbox ink ratios, and multi-line splitting.
- `engines.py`: PyTorch TrOCR (`microsoft/trocr-base-handwritten`), Tesseract OCR (`eng`), PaddleOCR (`en`), and optional Ollama Vision fallback.
- `validator.py`: Digit repair, Verhoeff checksums, phone/date/email/PIN validation, and confidence scoring.
- `reviewer.py`: Optional local Ollama (`gemma3:4b`) post-OCR cleanup.
- `storage.py` & `sync_worker.py`: Crash-safe SQLite WAL persistence and retry-safe queue syncing.
- `web_app.py` & `static/index.html`: Local web server and interactive bounding-box overlay UI.
