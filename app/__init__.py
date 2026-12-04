"""
TOS (Thức - Offline - Sleep) Self-Evolving Wake-Sleep Agent Package.
"""

import os

# Preload onnxruntime before scipy/sklearn/PyMuPDF on Windows to prevent C++ DLL access violations
# when RapidOCR loads lazily later inside FastAPI workers.
if os.getenv("TOS_DISABLE_OCR", "0") != "1":
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        pass

__title__ = "TOS_Agent"
__version__ = "1.0.0"
__description__ = "Self-Evolving Wake-Sleep AI Agent with AST Security Gatekeeper"

__all__ = ["__title__", "__version__", "__description__"]
