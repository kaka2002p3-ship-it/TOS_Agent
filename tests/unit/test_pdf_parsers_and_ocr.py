"""Unit tests for upgraded PyMuPDF + Markdown Table + RapidOCR PDF parser and pypdf fallback."""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf as fitz
import pytest
from PIL import Image, ImageDraw

from app.rag import parsers


def test_pymupdf_extracts_text_and_markdown_table(tmp_path: Path) -> None:
    pdf_path = tmp_path / "table_sample.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Chapter 2: Model Evaluation Metrics", fontsize=14)

    # Draw a bordered 3x3 table so PyMuPDF find_tables() detects rows and columns cleanly
    x0, y0 = 50, 90
    col_w = [120, 120, 120]
    row_h = 30
    rows = [
        ["Model", "Accuracy", "Latency"],
        ["Base", "66.7%", "15238ms"],
        ["TOS-v3", "100.0%", "5.4ms"],
    ]
    for r_idx, row in enumerate(rows):
        y = y0 + r_idx * row_h
        for c_idx, cell in enumerate(row):
            x = x0 + sum(col_w[:c_idx])
            rect = fitz.Rect(x, y, x + col_w[c_idx], y + row_h)
            page.draw_rect(rect, width=1.0)
            page.insert_text((x + 6, y + 19), cell, fontsize=10)
    doc.save(str(pdf_path))
    doc.close()

    sections = parsers._parse_pdf(pdf_path)
    assert len(sections) == 1
    _page_lbl, _sec_title, body = sections[0]
    assert "Model Evaluation Metrics" in body
    assert "| Model | Accuracy | Latency |" in body
    assert "| TOS-v3 | 100.0% | 5.4ms |" in body


def test_scanned_image_pdf_triggers_ocr_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf_path = tmp_path / "scanned_only.pdf"
    img = Image.new("RGB", (600, 180), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 60), "Supervised Learning Scan Page", fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(fitz.Rect(40, 40, 540, 190), stream=buf.getvalue())
    doc.save(str(pdf_path))
    doc.close()

    monkeypatch.setenv("TOS_DISABLE_OCR", "0")
    monkeypatch.setattr(
        parsers,
        "_get_ocr_engine",
        lambda: (lambda _img_bytes: ([[None, "Supervised Learning Scan Page", 0.99]], 0.01)),
    )
    sections = parsers._parse_pdf(pdf_path)
    assert len(sections) == 1
    assert "Supervised Learning Scan Page" in sections[0][2]


def test_pypdf_fallback_when_fitz_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf_path = tmp_path / "fallback.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 72), "Chapter 1: Fallback Check\nGradient Descent reduces loss.", fontsize=12)
    doc.save(str(pdf_path))
    doc.close()

    monkeypatch.setattr(parsers, "fitz", None)
    sections = parsers._parse_pdf(pdf_path)
    assert len(sections) == 1
    assert "Gradient Descent" in sections[0][2]


def test_dual_cpu_ocr_grouping_vietocr_and_fast_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CPU OCR line sorting/grouping, VietOCR per-box refinement, and fast RapidOCR fallback."""
    from app.ocr_engine import _sort_and_group_ocr_boxes, extract_text_from_image_bytes

    # Box ordering: top line has two horizontally separated spans; second line comes below
    raw_boxes = [
        [[[10, 80], [220, 80], [220, 105], [10, 105]], "Dong hai", 0.98],
        [[[180, 20], [340, 20], [340, 45], [180, 45]], "Quyet dinh", 0.96],
        [[[10, 19], [165, 19], [165, 44], [10, 44]], "Cay", 0.97],
    ]
    grouped = _sort_and_group_ocr_boxes(raw_boxes)
    assert len(grouped) == 2
    assert [x["text"] for x in grouped[0]] == ["Cay", "Quyet dinh"]
    assert [x["text"] for x in grouped[1]] == ["Dong hai"]

    img = Image.new("RGB", (400, 120), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    class _FakeVietPredictor:
        def predict(self, _crop: Image.Image) -> str:
            return "Cây quyết định"

    def _fake_rapid(_b: bytes):
        return ([[[[10, 15], [300, 15], [300, 50], [10, 50]], "Cay quyet dinh", 0.97]], 0.01)

    res_vi = extract_text_from_image_bytes(
        img_bytes,
        mode="vi",
        rapid_engine=_fake_rapid,
        viet_predictor=_FakeVietPredictor(),
    )
    assert res_vi["ok"] is True
    assert res_vi["engine"] == "rapidocr+vietocr"
    assert res_vi["text"] == "Cây quyết định"

    res_fast = extract_text_from_image_bytes(
        img_bytes,
        mode="fast",
        rapid_engine=_fake_rapid,
        viet_predictor=_FakeVietPredictor(),
    )
    assert res_fast["ok"] is True
    assert res_fast["engine"] == "rapidocr"
    assert res_fast["text"] == "Cay quyet dinh"

    # Graceful unavailable case
    monkeypatch.setenv("TOS_DISABLE_OCR", "1")
    res_off = extract_text_from_image_bytes(img_bytes, mode="vi")
    assert res_off["ok"] is False and res_off["engine"] == "unavailable"
