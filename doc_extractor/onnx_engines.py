"""
doc_extractor.onnx_engines
~~~~~~~~~~~~~~~~~~~~~~~~~~
Backward-compatibility shim re-exporting English-only OCR engines from doc_extractor.engines.
"""

from .engines import (
    BaseOCREngine,
    EnsembleRouterEngine,
    OllamaVisionEngine,
    PaddleOCREngine,
    PyTorchTrOCREngine,
    TesseractOCREngine,
    get_ocr_engine,
)

__all__ = [
    "BaseOCREngine",
    "PyTorchTrOCREngine",
    "PaddleOCREngine",
    "TesseractOCREngine",
    "OllamaVisionEngine",
    "EnsembleRouterEngine",
    "get_ocr_engine",
]
