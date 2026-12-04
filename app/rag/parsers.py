"""
Document Parsers, PDF Boilerplate/OCR Cleaners & Section Heading Detectors for TOS Book RAG.
Supports .pdf, .docx, .txt, .md, and .epub.
"""

from __future__ import annotations

import logging
import os
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, List, Optional, Tuple

from pypdf import PdfReader

from app.logging_utils import get_logger, log_event

try:
    import pymupdf as fitz  # type: ignore  # PyMuPDF for layout-aware extraction & table detection
except Exception:
    try:
        import fitz  # type: ignore
    except Exception:
        fitz = None  # type: ignore

try:
    from docx import Document as DocxDocument  # type: ignore
except Exception:
    DocxDocument = None

_LOGGER = get_logger("rag.parsers")
_OCR_ENGINE_SENTINEL: Any = None
_OCR_INIT_FAILED = False

SUPPORTED_BOOK_EXTENSIONS = frozenset({".pdf", ".docx", ".txt", ".md", ".epub"})
IGNORED_BOOK_FILES = frozenset({"readme_books.txt"})

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100

_BOOK_QUERY_STOPWORDS = frozenset(
    {
        "trong", "sach", "quyen", "cuon", "tai", "lieu", "giao", "trinh", "khai", "niem",
        "giai", "thich", "tom", "tat", "hoi", "tra", "cuu", "theo", "noi", "ve", "gi",
        "la", "cua", "cho", "co", "khong", "nhu", "the", "nao", "duoc", "voi", "hay",
        "mot", "cac", "nhung", "va", "hoac", "o", "dau", "khi", "ma", "de", "tu",
        "doc", "xem", "tim", "giup", "toi", "minh", "ban", "nay", "kia", "do",
        "book", "books", "document", "textbook", "section", "page", "explain", "what",
        "is", "are", "how", "about", "does", "say", "the", "a", "an", "of", "in", "on",
        "for", "to", "and", "or",
    }
)

_VI_DIACRITICS = frozenset(
    "àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    "ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ"
)


def _strip_accents(text: str) -> str:
    replaced = str(text or "").replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFKD", replaced)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch)).lower()


def _has_vi_accents(text: str) -> bool:
    return any(ch in _VI_DIACRITICS for ch in str(text or ""))


def _unicode_content_tokens(text: str) -> set[str]:
    tokens = set()
    for tok in re.findall(r"[^\W_]+", str(text or "").lower(), flags=re.UNICODE):
        if len(tok) >= 2 and _strip_accents(tok) not in _BOOK_QUERY_STOPWORDS:
            tokens.add(tok)
    return tokens


def _detect_language(text: str) -> str:
    vi_chars = sum(1 for ch in text if ch in _VI_DIACRITICS)
    if vi_chars >= 3 and vi_chars / max(1, len(text)) > 0.005:
        return "vi"
    return "en"


def _chunk_text(text: str, max_chars: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text cleanly into overlapping ~550-character passages."""
    cleaned = re.sub(r"[ \t]+", " ", str(text or "")).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    total = len(cleaned)
    while start < total:
        end = min(total, start + max_chars)
        if end < total:
            window_start = start + int(max_chars * 0.55)
            split_at = -1
            for sep in (". ", "\n", "; ", ", ", " "):
                pos = cleaned.rfind(sep, window_start, end)
                if pos > split_at:
                    split_at = pos + (1 if sep != " " else 0)
            if split_at > window_start:
                end = split_at
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= total:
            break
        next_start = max(start + 1, end - overlap)
        if 0 < next_start < total and not cleaned[next_start - 1].isspace():
            ws_pos = cleaned.find(" ", next_start, min(total, next_start + 40))
            if ws_pos != -1 and ws_pos + 1 < end:
                next_start = ws_pos + 1
        start = next_start
    return chunks


class _HtmlTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._parts: List[str] = []

    def handle_data(self, data: str) -> None:
        if data:
            self._parts.append(data)

    def get_text(self) -> str:
        return re.sub(r"\s+", " ", " ".join(self._parts)).strip()


def clean_pdf_text(text: str) -> str:
    """
    Clean raw PDF-extracted text:
      - Strip control/null/zero-width OCR garbage characters.
      - Normalize broken LaTeX/PDF Vietnamese diacritics (e.g. Na¨ive -> Naive, d^2 -> để, \\hat{y} -> ý).
      - Collapse excessive intra-line whitespace while preserving paragraph/heading line breaks.
    """
    if not text:
        return ""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\xad\u200b-\u200f\ufeff]", "", text)
    cleaned = unicodedata.normalize("NFC", cleaned)
    cleaned = re.sub(r"Na\s*¨\s*ive", "Naive", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"¨\s*([a-zA-Z])", r"\1", cleaned)
    cleaned = cleaned.replace("\\hat{y}", "ý")
    cleaned = re.sub(r"\bd\^2\b", "để", cleaned)
    cleaned = re.sub(r"\btexttt(https?://)", r"\1", cleaned)
    cleaned = re.sub(r"(\w)\s+([\u0300-\u036f])", r"\1\2", cleaned)
    cleaned = unicodedata.normalize("NFC", cleaned)

    normalized_lines: List[str] = []
    for raw_line in cleaned.splitlines():
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        line = re.sub(r"\s+([,;:])", r"\1", line)
        line = re.sub(r"(?<!\.)\s+\.(?!\.)", ".", line)
        if line:
            normalized_lines.append(line)
        elif normalized_lines and normalized_lines[-1] != "":
            normalized_lines.append("")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(normalized_lines)).strip()


def _is_boilerplate_or_toc_page(text: str, page_num: int) -> bool:
    """Detect Table of Contents, copyright, dedication, and front-matter boilerplate pages."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return True

    dotted_lines = sum(1 for ln in lines if re.search(r"\.{4,}", ln))
    if dotted_lines >= 3:
        return True

    first_norm = _strip_accents(lines[0])
    if first_norm.startswith(("muc luc", "table of contents")):
        return True

    if page_num <= 25:
        page_num_lines = sum(
            1
            for ln in lines
            if re.search(r"\s\d{1,4}\s*$", ln) and not re.search(r"\(\d+(?:\.\d+)?\)\s*$", ln)
        )
        if page_num_lines >= 5 and (page_num_lines / len(lines)) >= 0.35:
            return True

    if page_num <= 20:
        head_norm = _strip_accents(" ".join(lines[:4]))
        has_chapter_body = bool(re.search(r"\b(?:chuong|chapter)\s+\d+\b", head_norm)) and len(text) > 500
        if not has_chapter_body and any(
            kw in head_norm
            for kw in ("copyright ©", "all rights reserved", "about the author", "about the reviewers", "contributors", "loi cam on", "ma so:")
        ):
            return True
    return False


_SUBHEADING_EXCLUDE_PREFIXES = (
    "figure", "table", "listing", "hình", "bảng", "ví dụ", "example",
    "note", "output", "input", "copyright", "page", "http", "www", "step ",
)


def _is_english_subheading(line: str, prev_line: str, next_line: str) -> bool:
    """Detect concise Packt/O'Reilly English subheadings (e.g. 'KNN', 'Technical requirements')."""
    if not line or not line.isascii() or len(line) < 3 or len(line) > 65:
        return False
    if line.endswith((".", ",", ";", ":", "?", "!")):
        return False
    if any(ch in line for ch in ("=", "(", ")", "[", "]", "•", "→", "/")):
        return False
    low = line.lower()
    if low.startswith(_SUBHEADING_EXCLUDE_PREFIXES):
        return False
    if not line[0].isupper():
        return False
    words = line.split()
    if not (1 <= len(words) <= 8):
        return False
    prev_ok = (not prev_line) or prev_line.endswith((".", ":", "?", "!")) or bool(
        re.match(r"^\d{1,4}\s+[A-Z]|^[A-Z].*\s+\d{1,4}$", prev_line)
    )
    next_ok = bool(next_line) and (next_line[0].isupper() or next_line[0] in ("•", "-", "1", "2", "3"))
    return prev_ok and next_ok


def _detect_section_heading(lines: List[str], current_chapter: str, current_section: str) -> Tuple[str, str]:
    """Identify the nearest Chapter / Section heading from page lines (Vietnamese & Packt/O'Reilly English)."""
    chapter = current_chapter
    section = current_section
    idx = 0
    while idx < len(lines):
        ln = lines[idx].strip()
        if not ln or len(ln) > 120 or re.search(r"\.{4,}", ln):
            idx += 1
            continue

        if re.fullmatch(r"(?:Tài liệu tham khảo|References|Bibliography)", ln, flags=re.IGNORECASE):
            chapter = ln
            section = ln
            idx += 1
            continue

        m_chap = re.match(r"^((?:Chương|Chapter)\s+\d+(?:\s*[:.\-]\s*.+)?)$", ln, flags=re.IGNORECASE)
        if m_chap and not re.search(r"\b(?:introduces|presents|discusses|covers|shows|explains)\b", ln, flags=re.IGNORECASE):
            chap_text = m_chap.group(1).strip()
            if re.fullmatch(r"(?:Chương|Chapter)\s+\d+", chap_text, flags=re.IGNORECASE) and idx + 1 < len(lines):
                nxt = lines[idx + 1].strip()
                if nxt and len(nxt) <= 95 and not nxt.endswith("."):
                    chap_text = f"{chap_text}: {nxt}"
                    idx += 1
            chapter = chap_text
            section = chap_text
            idx += 1
            continue

        if idx <= 1 and re.fullmatch(r"\d{1,2}", ln) and 1 <= int(ln) <= 30 and idx + 1 < len(lines):
            title_parts: List[str] = []
            look = idx + 1
            while look < len(lines) and len(title_parts) < 4:
                cand = lines[look].strip()
                if not cand or len(cand) > 55 or cand.endswith((".", ",")) or len(cand.split()) > 7:
                    break
                if cand[0].isupper() or cand[0].isdigit():
                    title_parts.append(cand)
                    look += 1
                else:
                    break
            if title_parts:
                chap_text = f"Chapter {int(ln)}: {' '.join(title_parts)}"
                chapter = chap_text
                section = chap_text
                idx = look
                continue

        if idx <= 1:
            m_even = re.match(r"^(\d{1,4})\s+([A-Z][A-Za-z0-9\s,\-–—:&']{4,80})$", ln)
            if m_even and not ln.endswith(".") and not ln.lower().startswith(("figure ", "table ")):
                hdr = m_even.group(2).strip()
                if not chapter or hdr.lower() not in chapter.lower():
                    chapter = hdr
                section = chapter
                idx += 1
                continue

            m_odd = re.match(r"^([A-Z][A-Za-z0-9\s,\-–—:&']{4,75})\s+(\d{1,4})$", ln)
            if m_odd and not ln.endswith(".") and not ln.lower().startswith(("figure ", "table ")):
                sub_hdr = m_odd.group(1).strip()
                section = f"{chapter} - {sub_hdr}" if chapter and sub_hdr.lower() not in chapter.lower() else sub_hdr
                idx += 1
                continue

        m_sub = re.match(
            r"^(\d+\.\d+(?:\.\d+)?\.?\s+[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠ-Ỹ][^\n]{2,95})$",
            ln,
        )
        if m_sub and not ln.endswith((",", ";", ".")):
            sub_text = m_sub.group(1).strip()
            section = f"{chapter} - {sub_text}" if chapter and not sub_text.startswith(chapter) else sub_text
            idx += 1
            continue

        prev_ln = lines[idx - 1].strip() if idx > 0 else ""
        next_ln = lines[idx + 1].strip() if idx + 1 < len(lines) else ""
        if _is_english_subheading(ln, prev_ln, next_ln):
            section = f"{chapter} - {ln}" if chapter and ln.lower() not in chapter.lower() else ln

        idx += 1
    return chapter, section


def _parse_txt_or_md(file_path: Path) -> List[Tuple[str, str, str]]:
    text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []
    sections: List[Tuple[str, str, str]] = []
    current_label = "Phần mở đầu"
    buf: List[str] = []
    for line in text.splitlines():
        heading_match = re.match(r"^\s{0,3}(#{1,4})\s+(.+?)\s*$", line)
        if heading_match:
            body = "\n".join(buf).strip()
            if body:
                sections.append((current_label, current_label, body))
            current_label = heading_match.group(2).strip()
            buf = [current_label]
        else:
            buf.append(line)
    tail = "\n".join(buf).strip()
    if tail:
        sections.append((current_label, current_label, tail))
    return sections or [("Nội dung chính", "Nội dung chính", text)]


def _get_ocr_engine() -> Optional[Any]:
    """Lazily initialize RapidOCR once when scanned image-only PDF pages are encountered."""
    global _OCR_ENGINE_SENTINEL, _OCR_INIT_FAILED
    if _OCR_INIT_FAILED:
        return None
    if _OCR_ENGINE_SENTINEL is not None:
        return _OCR_ENGINE_SENTINEL
    from app.ocr_engine import get_rapidocr_engine

    engine = get_rapidocr_engine()
    if engine is None:
        _OCR_INIT_FAILED = True
        return None
    _OCR_ENGINE_SENTINEL = engine
    return _OCR_ENGINE_SENTINEL


def _extract_markdown_tables_fitz(page: Any) -> List[str]:
    """Extract multi-row/multi-column tables on a PyMuPDF page as compact Markdown pipe tables."""
    tables_md: List[str] = []
    if not hasattr(page, "find_tables"):
        return tables_md
    try:
        try:
            # Skip PyMuPDF ONNX document-layout engine (avoids Windows C++ access violations)
            finder = page.find_tables(use_layout=False, union=False)
        except TypeError:
            finder = page.find_tables()
        for tbl in getattr(finder, "tables", []) or []:
            rows = tbl.extract() or []
            cleaned_rows = [
                [re.sub(r"\s+", " ", str(cell or "")).strip() for cell in row]
                for row in rows
                if isinstance(row, (list, tuple)) and any(str(cell or "").strip() for cell in row)
            ]
            if len(cleaned_rows) < 2 or max((len(r) for r in cleaned_rows), default=0) < 2:
                continue
            width = max(len(r) for r in cleaned_rows)
            norm_rows = [r + [""] * (width - len(r)) for r in cleaned_rows]
            header = "| " + " | ".join(norm_rows[0]) + " |"
            sep = "| " + " | ".join(["---"] * width) + " |"
            body = ["| " + " | ".join(r) + " |" for r in norm_rows[1:]]
            tables_md.append("\n".join([header, sep, *body]))
    except Exception as exc:
        log_event(_LOGGER, logging.DEBUG, "pdf_table_extract_skipped", error=exc)
    return tables_md


def _ocr_pdf_page_fitz(page: Any) -> str:
    """Run CPU RapidOCR + VietOCR on a rendered 200-DPI bitmap of an image-only PDF page."""
    if os.getenv("TOS_DISABLE_OCR", "0") == "1":
        return ""
    engine = _get_ocr_engine()
    if engine is None:
        return ""
    try:
        from app.ocr_engine import extract_text_from_image_bytes

        pix = page.get_pixmap(dpi=200, alpha=False)
        img_bytes = pix.tobytes("png")
        ocr_res = extract_text_from_image_bytes(img_bytes, mode="vi", rapid_engine=engine)
        return str(ocr_res.get("text") or "").strip()
    except Exception as exc:
        log_event(_LOGGER, logging.WARNING, "pdf_ocr_page_failed", error=exc)
        return ""


def _parse_pdf(file_path: Path) -> List[Tuple[str, str, str]]:
    """
    Layout-aware PDF extraction using PyMuPDF (text + Markdown tables + RapidOCR fallback for
    scanned pages), cleanly falling back to pypdf.PdfReader when PyMuPDF is unavailable.
    """
    sections: List[Tuple[str, str, str]] = []
    current_chapter = ""
    current_section = ""

    if fitz is not None:
        try:
            with fitz.open(str(file_path)) as doc:
                for idx, page in enumerate(doc, start=1):
                    raw_txt = page.get_text("text", sort=True) or ""
                    tables_md = _extract_markdown_tables_fitz(page)
                    if len(raw_txt.strip()) < 20 and page.get_images(full=False):
                        ocr_txt = _ocr_pdf_page_fitz(page)
                        if ocr_txt:
                            raw_txt = f"{raw_txt}\n{ocr_txt}".strip()
                    if tables_md:
                        table_block = "\n\n".join(tables_md)
                        raw_txt = f"{raw_txt}\n\n{table_block}".strip() if raw_txt.strip() else table_block
                    cleaned_txt = clean_pdf_text(raw_txt)
                    if not cleaned_txt:
                        continue
                    if _is_boilerplate_or_toc_page(cleaned_txt, idx):
                        continue
                    lines = cleaned_txt.splitlines()
                    current_chapter, current_section = _detect_section_heading(lines, current_chapter, current_section)
                    sec_title = current_section or current_chapter or f"Trang {idx}"
                    sections.append((f"Trang {idx}", sec_title, cleaned_txt))
            return sections
        except Exception as exc:
            log_event(_LOGGER, logging.WARNING, "pymupdf_parse_fallback_to_pypdf", file=file_path.name, error=exc)
            sections.clear()
            current_chapter = ""
            current_section = ""

    reader = PdfReader(str(file_path))
    for idx, page in enumerate(reader.pages, start=1):
        raw_txt = page.extract_text() or ""
        cleaned_txt = clean_pdf_text(raw_txt)
        if not cleaned_txt:
            continue
        if _is_boilerplate_or_toc_page(cleaned_txt, idx):
            continue
        lines = cleaned_txt.splitlines()
        current_chapter, current_section = _detect_section_heading(lines, current_chapter, current_section)
        sec_title = current_section or current_chapter or f"Trang {idx}"
        sections.append((f"Trang {idx}", sec_title, cleaned_txt))
    return sections


def _parse_docx(file_path: Path) -> List[Tuple[str, str, str]]:
    sections: List[Tuple[str, str, str]] = []
    if DocxDocument is not None:
        doc = DocxDocument(str(file_path))
        current_label = "Mục 1"
        buf: List[str] = []
        for para in doc.paragraphs:
            txt = para.text.strip()
            if not txt:
                continue
            style_name = (para.style.name if para.style else "") or ""
            if style_name.lower().startswith("heading"):
                if buf:
                    sections.append((current_label, current_label, "\n".join(buf)))
                    buf = []
                current_label = txt
                buf.append(txt)
            else:
                buf.append(txt)
        for tbl in doc.tables:
            for row in tbl.rows:
                row_txt = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_txt:
                    buf.append(row_txt)
        if buf:
            sections.append((current_label, current_label, "\n".join(buf)))
        return sections

    with zipfile.ZipFile(file_path, "r") as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    texts = [el.text.strip() for el in root.iter() if el.tag.endswith("}t") and el.text and el.text.strip()]
    joined = " ".join(texts)
    return [("Toàn văn DOCX", "Toàn văn DOCX", joined)] if joined else []


def _parse_epub(file_path: Path) -> List[Tuple[str, str, str]]:
    sections: List[Tuple[str, str, str]] = []
    with zipfile.ZipFile(file_path, "r") as zf:
        html_names = sorted(
            n for n in zf.namelist()
            if n.lower().endswith((".xhtml", ".html", ".htm")) and "toc" not in n.lower()
        )
        for idx, name in enumerate(html_names, start=1):
            raw_html = zf.read(name).decode("utf-8", errors="ignore")
            parser = _HtmlTextExtractor()
            parser.feed(raw_html)
            txt = parser.get_text()
            if len(txt) > 30:
                title_match = re.search(r"<title[^>]*>(.*?)</title>|<h1[^>]*>(.*?)</h1>", raw_html, flags=re.IGNORECASE | re.DOTALL)
                raw_title = (title_match.group(1) or title_match.group(2)) if title_match else ""
                clean_title = re.sub(r"<[^>]+>", "", raw_title).strip() if raw_title else f"Chương {idx}"
                sec_name = clean_title or f"Chương {idx}"
                sections.append((sec_name, sec_name, txt))
    return sections


def _extract_document_sections(file_path: Path) -> List[Tuple[str, str, str]]:
    ext = file_path.suffix.lower()
    if ext in {".txt", ".md"}:
        return _parse_txt_or_md(file_path)
    if ext == ".pdf":
        return _parse_pdf(file_path)
    if ext == ".docx":
        return _parse_docx(file_path)
    if ext == ".epub":
        return _parse_epub(file_path)
    return []
