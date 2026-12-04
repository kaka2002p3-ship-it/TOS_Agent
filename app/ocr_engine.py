"""
CPU-Only Dual-Engine OCR Module for TOS_Agent (`app.ocr_engine`):
  - Text Detection + Fast English/Code OCR: `RapidOCR` (ONNX Runtime, CPU-only, 0 MB GPU VRAM).
  - High-Accuracy Vietnamese Diacritic Recognition: `VietOCR` (`vgg_seq2seq`, CPU-only) on
    each detected bounding box when `mode="vi"`, with clean fallback to `RapidOCR` if
    local weights are absent or `TOS_DISABLE_VIETOCR=1`.
"""

from __future__ import annotations

import io
import logging
import os
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageOps

from app.logging_utils import get_logger, log_event

_LOGGER = get_logger("ocr_engine")
BASE_DIR = Path(__file__).resolve().parent.parent
SUPPORTED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})

_ENGINE_LOCK = threading.Lock()
_RAPID_OCR_ENGINE: Any = None
_RAPID_OCR_FAILED = False
_VIET_OCR_PREDICTOR: Any = None
_VIET_OCR_FAILED = False


def _get_data_dir() -> Path:
    return Path(os.getenv("TOS_DATA_DIR", str(BASE_DIR / "data")))


def _resolve_vietocr_weights_path() -> Optional[Path]:
    explicit = os.getenv("TOS_VIETOCR_WEIGHTS_PATH", "").strip()
    candidates = [
        Path(explicit) if explicit else None,
        _get_data_dir() / "models" / "vietocr" / "vgg_seq2seq.pth",
        BASE_DIR / "data" / "models" / "vietocr" / "vgg_seq2seq.pth",
    ]
    for path in candidates:
        if path is not None and path.is_file() and path.stat().st_size > 1_000_000:
            return path
    return None


def get_rapidocr_engine() -> Optional[Any]:
    """Lazily initialize CPU-only RapidOCR singleton."""
    global _RAPID_OCR_ENGINE, _RAPID_OCR_FAILED
    if _RAPID_OCR_FAILED or os.getenv("TOS_DISABLE_OCR", "0") == "1":
        return None
    if _RAPID_OCR_ENGINE is not None:
        return _RAPID_OCR_ENGINE
    with _ENGINE_LOCK:
        if _RAPID_OCR_ENGINE is not None:
            return _RAPID_OCR_ENGINE
        if _RAPID_OCR_FAILED:
            return None
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            _RAPID_OCR_ENGINE = RapidOCR()
            return _RAPID_OCR_ENGINE
        except Exception as exc:
            _RAPID_OCR_FAILED = True
            log_event(_LOGGER, logging.WARNING, "rapidocr_init_failed", error=exc)
            return None


def get_vietocr_predictor() -> Optional[Any]:
    """Lazily initialize CPU-only VietOCR (`vgg_seq2seq`) predictor from local weights."""
    global _VIET_OCR_PREDICTOR, _VIET_OCR_FAILED
    if _VIET_OCR_FAILED or os.getenv("TOS_DISABLE_OCR", "0") == "1" or os.getenv("TOS_DISABLE_VIETOCR", "0") == "1":
        return None
    if os.getenv("PYTEST_CURRENT_TEST") and os.getenv("TOS_ENABLE_VIETOCR_IN_TEST", "0") != "1":
        return None
    if _VIET_OCR_PREDICTOR is not None:
        return _VIET_OCR_PREDICTOR
    weights_path = _resolve_vietocr_weights_path()
    if weights_path is None:
        return None

    with _ENGINE_LOCK:
        if _VIET_OCR_PREDICTOR is not None:
            return _VIET_OCR_PREDICTOR
        if _VIET_OCR_FAILED:
            return None
        try:
            # Shim for Pillow >= 10 compatibility expected by vietocr 0.3.x
            if not hasattr(Image, "ANTIALIAS"):
                Image.ANTIALIAS = Image.Resampling.LANCZOS  # type: ignore[attr-defined]
            from vietocr.tool.config import Cfg  # type: ignore
            from vietocr.tool.predictor import Predictor  # type: ignore

            cfg = Cfg.load_config_from_name("vgg_seq2seq")
            cfg["weights"] = str(weights_path)
            cfg["cnn"]["pretrained"] = False
            cfg["device"] = "cpu"
            cfg["predictor"]["beamsearch"] = False
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                _VIET_OCR_PREDICTOR = Predictor(cfg)
            return _VIET_OCR_PREDICTOR
        except Exception as exc:
            _VIET_OCR_FAILED = True
            log_event(_LOGGER, logging.WARNING, "vietocr_init_failed", error=exc)
            return None


def _load_and_prepare_image(image_bytes: bytes) -> Image.Image:
    """Decode raw image bytes safely with EXIF orientation fix and legible DPI scaling."""
    if not image_bytes:
        raise ValueError("Empty image payload.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            img = ImageOps.exif_transpose(opened).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Invalid or unsupported image file: {exc}") from exc

    w, h = img.size
    if w < 1 or h < 1:
        raise ValueError("Image has zero dimensions.")
    max_dim = max(w, h)
    min_dim = min(w, h)
    if max_dim < 700 or min_dim < 120:
        scale = min(2.0, 900.0 / max(1, max_dim))
        if scale > 1.05:
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    elif max_dim > 2200:
        scale = 2200.0 / max_dim
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    return img


def _normalize_box_bounds(box: Any) -> Optional[Tuple[int, int, int, int]]:
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return None
    try:
        xs = [float(pt[0]) for pt in box]
        ys = [float(pt[1]) for pt in box]
    except (TypeError, ValueError, IndexError):
        return None
    return (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))


def _sort_and_group_ocr_boxes(raw_items: List[Any]) -> List[List[Dict[str, Any]]]:
    """
    Order detected OCR boxes from top-to-bottom and group spans sharing the same horizontal
    baseline left-to-right so lines stay coherent.
    """
    parsed: List[Dict[str, Any]] = []
    unboxed: List[Dict[str, Any]] = []

    for item in raw_items or []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        text = str(item[1] or "").strip()
        if not text:
            continue
        bounds = _normalize_box_bounds(item[0])
        if bounds is None:
            unboxed.append({"bounds": None, "text": text, "cy": 0.0, "h": 1.0, "x0": 0.0})
            continue
        x0, y0, x1, y1 = bounds
        parsed.append(
            {
                "bounds": bounds,
                "text": text,
                "x0": float(x0),
                "cy": (y0 + y1) / 2.0,
                "h": max(8.0, float(y1 - y0)),
            }
        )

    lines: List[List[Dict[str, Any]]] = []
    if parsed:
        parsed.sort(key=lambda b: (b["cy"], b["x0"]))
        current_line: List[Dict[str, Any]] = [parsed[0]]
        line_cy = parsed[0]["cy"]
        line_h = parsed[0]["h"]
        for item in parsed[1:]:
            tol = 0.55 * max(line_h, item["h"])
            if abs(item["cy"] - line_cy) <= tol:
                current_line.append(item)
                line_cy = sum(x["cy"] for x in current_line) / len(current_line)
                line_h = max(x["h"] for x in current_line)
            else:
                current_line.sort(key=lambda x: x["x0"])
                lines.append(current_line)
                current_line = [item]
                line_cy = item["cy"]
                line_h = item["h"]
        current_line.sort(key=lambda x: x["x0"])
        lines.append(current_line)

    for ub in unboxed:
        lines.append([ub])
    return lines


def extract_text_from_image_bytes(
    image_bytes: bytes,
    mode: str = "vi",
    rapid_engine: Any = None,
    viet_predictor: Any = None,
) -> Dict[str, Any]:
    """
    Run offline CPU OCR on `image_bytes`.
      - `mode="vi"`: RapidOCR layout/box detector + VietOCR per-line Vietnamese diacritic recognizer.
      - `mode="fast"`: RapidOCR only (faster for code snippets, English, numbers).
    """
    t0 = time.perf_counter()
    clean_mode = "fast" if str(mode or "").strip().lower() == "fast" else "vi"
    img = _load_and_prepare_image(image_bytes)
    img_w, img_h = img.size

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    prepared_bytes = buf.getvalue()

    rapid = rapid_engine if rapid_engine is not None else get_rapidocr_engine()
    if rapid is None:
        return {
            "ok": False,
            "text": "",
            "lines": [],
            "engine": "unavailable",
            "mode": clean_mode,
            "box_count": 0,
            "char_count": 0,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    raw_res, _ = rapid(prepared_bytes)
    grouped_lines = _sort_and_group_ocr_boxes(raw_res or [])
    if not grouped_lines:
        return {
            "ok": True,
            "text": "",
            "lines": [],
            "engine": "rapidocr",
            "mode": clean_mode,
            "box_count": 0,
            "char_count": 0,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    predictor = None
    if clean_mode == "vi":
        predictor = viet_predictor if viet_predictor is not None else get_vietocr_predictor()

    used_vietocr = False
    line_texts: List[str] = []
    box_count = 0

    for line_items in grouped_lines:
        parts: List[str] = []
        for entry in line_items:
            box_count += 1
            text_val = entry["text"]
            bounds = entry["bounds"]
            if predictor is not None and bounds is not None:
                x0, y0, x1, y1 = bounds
                if (x1 - x0) >= 12 and (y1 - y0) >= 8:
                    cx0 = max(0, x0 - 4)
                    cy0 = max(0, y0 - 2)
                    cx1 = min(img_w, x1 + 4)
                    cy1 = min(img_h, y1 + 2)
                    try:
                        crop = img.crop((cx0, cy0, cx1, cy1))
                        vi_text = str(predictor.predict(crop) or "").strip()
                        if vi_text:
                            text_val = vi_text
                            used_vietocr = True
                    except Exception as exc:
                        log_event(_LOGGER, logging.DEBUG, "vietocr_box_fallback", error=exc)
            parts.append(text_val)
        joined = " ".join(p for p in parts if p).strip()
        if joined:
            line_texts.append(joined)

    full_text = "\n".join(line_texts).strip()
    engine_label = "rapidocr+vietocr" if used_vietocr else "rapidocr"
    return {
        "ok": True,
        "text": full_text,
        "lines": line_texts,
        "engine": engine_label,
        "mode": clean_mode,
        "box_count": box_count,
        "char_count": len(full_text),
        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
