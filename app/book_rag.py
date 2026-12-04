"""
Local Cross-Lingual Book RAG Module (Pure Python + SQLite FTS5):
  - Scans data/books/ for .pdf, .docx, .txt, .md, and .epub files incrementally.
  - Chunks text into ~550-character passages with ~80-character overlap and metadata
    (book_title, file_name, page_or_section, language).
  - Persists chunks and full-text index into data/books_index.db (SQLite FTS5) with
    zero external C++/.pyd binaries blocked by Windows App Control.
  - Supports cross-lingual Vietnamese <-> English query expansion, top-k retrieval,
    grounded answer formatting with citations [book_title - page_or_section], and
    strict anti-hallucination guardrails.
"""

import json
import logging
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.book_hybrid import (
    _ensure_hybrid_index,
    ensure_embeddings_table,
    get_hybrid_cache_path,
    reciprocal_rank_fusion,
    search_hybrid_chunk_ids,
    sync_chunk_embeddings,
)
from app.logging_utils import get_logger, log_event
from app.rag.book_resolver import (
    _GENERIC_ENGLISH_WORDS,
    _extract_anchor_entities,
    detect_book_filter_from_query as _resolve_detect_book_filter,
    extract_mandatory_code_tokens,
    resolve_target_book,
)
from app.rag.glossary import (
    DEFAULT_VI_EN_GLOSSARY,
    VI_EN_GLOSSARY,
    invalidate_glossary_cache,
    load_vi_en_glossary,
)
from app.rag.parsers import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    IGNORED_BOOK_FILES,
    SUPPORTED_BOOK_EXTENSIONS,
    _BOOK_QUERY_STOPWORDS,
    _HtmlTextExtractor,
    _VI_DIACRITICS,
    _chunk_text,
    _detect_language,
    _detect_section_heading,
    _extract_document_sections,
    _has_vi_accents,
    _is_boilerplate_or_toc_page,
    _is_english_subheading,
    _parse_docx,
    _parse_epub,
    _parse_pdf,
    _parse_txt_or_md,
    _strip_accents,
    _unicode_content_tokens,
    clean_pdf_text,
)
from app.security import safe_resolve_path

BASE_DIR = Path(__file__).resolve().parent.parent
_LOGGER = get_logger("book_rag")


def get_data_dir() -> Path:
    """Return active TOS data directory (supports TOS_DATA_DIR override in tests)."""
    return Path(os.getenv("TOS_DATA_DIR", str(BASE_DIR / "data")))


def get_books_dir() -> Path:
    path = get_data_dir() / "books"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_books_db_path() -> Path:
    data_dir = get_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir / "books_index.db"


def _get_connection() -> sqlite3.Connection:
    db_path = get_books_db_path()
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS books (
            file_name TEXT PRIMARY KEY,
            book_title TEXT NOT NULL,
            mtime_ns INTEGER NOT NULL,
            file_size INTEGER NOT NULL,
            language TEXT NOT NULL,
            total_sections INTEGER NOT NULL,
            total_chunks INTEGER NOT NULL,
            indexed_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS book_chunks (
            chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_name TEXT NOT NULL,
            book_title TEXT NOT NULL,
            section_title TEXT NOT NULL DEFAULT '',
            page_or_section TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            language TEXT NOT NULL,
            content TEXT NOT NULL,
            norm_content TEXT NOT NULL
        )
        """
    )
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(book_chunks)").fetchall()}
    if "section_title" not in cols:
        conn.execute("DROP TABLE IF EXISTS book_chunks_fts")
        conn.execute("DROP TABLE IF EXISTS book_chunks")
        conn.execute("DELETE FROM books")
        conn.execute(
            """
            CREATE TABLE book_chunks (
                chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_name TEXT NOT NULL,
                book_title TEXT NOT NULL,
                section_title TEXT NOT NULL DEFAULT '',
                page_or_section TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                language TEXT NOT NULL,
                content TEXT NOT NULL,
                norm_content TEXT NOT NULL
            )
            """
        )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS book_chunks_fts USING fts5(
            chunk_id UNINDEXED,
            file_name UNINDEXED,
            book_title,
            section_title,
            page_or_section,
            content,
            norm_content
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS deleted_books (
            file_name TEXT PRIMARY KEY,
            mtime_ns INTEGER NOT NULL,
            file_size INTEGER NOT NULL
        )
        """
    )
    ensure_embeddings_table(conn)
    return conn


def _remove_file_records(conn: sqlite3.Connection, file_name: str) -> None:
    conn.execute(
        "DELETE FROM chunk_embeddings WHERE chunk_id IN (SELECT chunk_id FROM book_chunks WHERE file_name = ?)",
        (file_name,),
    )
    conn.execute("DELETE FROM book_chunks_fts WHERE file_name = ?", (file_name,))
    conn.execute("DELETE FROM book_chunks WHERE file_name = ?", (file_name,))
    conn.execute("DELETE FROM books WHERE file_name = ?", (file_name,))


def reindex_books(force: bool = False) -> Dict[str, Any]:
    """
    Scan data/books/ incrementally and update data/books_index.db.
    Re-indexes only new files or files whose mtime_ns/size changed (unless force=True),
    and deletes index entries for files no longer present in data/books/.
    """
    books_dir = get_books_dir()
    disk_files: Dict[str, Path] = {}
    for p in sorted(books_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name.lower() in IGNORED_BOOK_FILES:
            continue
        if p.suffix.lower() in SUPPORTED_BOOK_EXTENSIONS:
            disk_files[p.name] = p

    indexed_files: List[str] = []
    skipped_files: List[str] = []
    removed_files: List[str] = []
    errors: List[Dict[str, str]] = []

    with _get_connection() as conn:
        existing_rows = {
            row["file_name"]: (int(row["mtime_ns"]), int(row["file_size"]))
            for row in conn.execute("SELECT file_name, mtime_ns, file_size FROM books").fetchall()
        }
        tombstones = (
            {}
            if force
            else {
                row["file_name"]: (int(row["mtime_ns"]), int(row["file_size"]))
                for row in conn.execute("SELECT file_name, mtime_ns, file_size FROM deleted_books").fetchall()
            }
        )
        if force:
            conn.execute("DELETE FROM deleted_books")

        for old_name in existing_rows:
            if old_name not in disk_files:
                _remove_file_records(conn, old_name)
                removed_files.append(old_name)

        for file_name, file_path in disk_files.items():
            st = file_path.stat()
            sig = (st.st_mtime_ns, st.st_size)
            if not force and tombstones.get(file_name) == sig:
                skipped_files.append(file_name)
                continue
            prev = existing_rows.get(file_name)
            if not force and prev == sig:
                skipped_files.append(file_name)
                continue

            try:
                sections = _extract_document_sections(file_path)
            except Exception as exc:
                errors.append({"file_name": file_name, "error": str(exc)})
                continue

            _remove_file_records(conn, file_name)
            book_title = file_path.stem.replace("_", " ").replace("-", " ").strip() or file_name
            # Prefer cleaner stem preserving original case if meaningful
            book_title = re.sub(r"\s+", " ", file_path.stem.replace("_", " ")).strip() or file_name

            all_chunks: List[Tuple[str, str, int, str, str]] = []
            sample_text_parts: List[str] = []
            chunk_counter = 0
            for sec_label, sec_title, sec_text in sections:
                sample_text_parts.append(sec_text[:400])
                for piece in _chunk_text(sec_text, max_chars=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
                    lang = _detect_language(piece)
                    all_chunks.append((sec_label, sec_title, chunk_counter, lang, piece))
                    chunk_counter += 1

            doc_lang = _detect_language(" ".join(sample_text_parts))
            now_iso = datetime.now(timezone.utc).isoformat()
            conn.execute(
                """
                INSERT INTO books (file_name, book_title, mtime_ns, file_size, language, total_sections, total_chunks, indexed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (file_name, book_title, st.st_mtime_ns, st.st_size, doc_lang, len(sections), len(all_chunks), now_iso),
            )

            for sec_label, sec_title, c_idx, c_lang, piece in all_chunks:
                norm_piece = _strip_accents(f"{book_title} {sec_title} {piece}")
                cur = conn.execute(
                    """
                    INSERT INTO book_chunks (file_name, book_title, section_title, page_or_section, chunk_index, language, content, norm_content)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (file_name, book_title, sec_title, sec_label, c_idx, c_lang, piece, norm_piece),
                )
                chunk_id = cur.lastrowid
                conn.execute(
                    """
                    INSERT INTO book_chunks_fts (chunk_id, file_name, book_title, section_title, page_or_section, content, norm_content)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (chunk_id, file_name, book_title, sec_title, sec_label, piece, norm_piece),
                )

            indexed_files.append(file_name)

        total_books = conn.execute("SELECT COUNT(*) FROM books").fetchone()[0]
        total_chunks = conn.execute("SELECT COUNT(*) FROM book_chunks").fetchone()[0]
        conn.commit()

        embed_stats = sync_chunk_embeddings(conn)
        db_key = str(get_books_db_path())
        if int(total_chunks) > 0 and (
            indexed_files
            or removed_files
            or embed_stats.get("newly_embedded", 0) > 0
            or not get_hybrid_cache_path(db_key).exists()
        ):
            _ensure_hybrid_index(conn, db_key)

    return {
        "books_dir": str(books_dir),
        "db_path": str(get_books_db_path()),
        "total_books": int(total_books),
        "total_chunks": int(total_chunks),
        "newly_indexed": indexed_files,
        "unchanged_skipped": skipped_files,
        "removed": removed_files,
        "embeddings": embed_stats,
        "errors": errors,
    }


def list_indexed_books() -> List[Dict[str, Any]]:
    """Return all currently indexed books and section/chunk statistics."""
    with _get_connection() as conn:
        rows = conn.execute(
            """
            SELECT file_name, book_title, file_size, language, total_sections, total_chunks, indexed_at
            FROM books
            ORDER BY book_title COLLATE NOCASE ASC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def delete_book_from_index(file_name: str, delete_source_file: bool = False) -> Dict[str, Any]:
    """Safely remove a book from books_index.db (and prevent auto re-index unless modified or forced)."""
    books_dir = get_books_dir()
    safe_path = safe_resolve_path(books_dir, file_name)
    safe_name = safe_path.name

    with _get_connection() as conn:
        row = conn.execute(
            "SELECT file_name, mtime_ns, file_size, total_chunks FROM books WHERE file_name = ?",
            (safe_name,),
        ).fetchone()
        if row is None:
            return {"deleted": False, "file_name": safe_name, "chunks_removed": 0}
        chunks_removed = int(row["total_chunks"])
        mtime_ns = int(row["mtime_ns"])
        file_size = int(row["file_size"])
        _remove_file_records(conn, safe_name)
        if not delete_source_file:
            conn.execute(
                "INSERT OR REPLACE INTO deleted_books (file_name, mtime_ns, file_size) VALUES (?, ?, ?)",
                (safe_name, mtime_ns, file_size),
            )
        conn.commit()

    if delete_source_file and safe_path.exists():
        safe_path.unlink()

    return {"deleted": True, "file_name": safe_name, "chunks_removed": chunks_removed}


def expand_cross_lingual_query(query: str) -> Dict[str, Any]:
    """
    Extract normalized query content terms and perform bidirectional VI <-> EN
    technical term expansion so Vietnamese questions hit English textbooks and vice versa.
    """
    norm_q = _strip_accents(query)
    raw_tokens = re.findall(r"[a-z0-9]+", norm_q)
    content_tokens = [t for t in raw_tokens if len(t) >= 2 and t not in _BOOK_QUERY_STOPWORDS]

    matched_pairs: List[Tuple[str, str]] = []
    expanded_phrases: List[str] = []
    expanded_tokens: List[str] = list(content_tokens)

    for vi_term, en_term in load_vi_en_glossary():
        vi_norm = _strip_accents(vi_term)
        en_norm = _strip_accents(en_term)
        if re.search(rf"\b{re.escape(vi_norm)}\b", norm_q) or re.search(rf"\b{re.escape(en_norm)}\b", norm_q):
            matched_pairs.append((vi_term, en_term))
            expanded_phrases.append(en_norm)
            expanded_phrases.append(vi_norm)
            for tok in re.findall(r"[a-z0-9]+", f"{en_norm} {vi_norm}"):
                if len(tok) >= 2 and tok not in expanded_tokens:
                    expanded_tokens.append(tok)

    return {
        "content_tokens": content_tokens,
        "expanded_tokens": expanded_tokens,
        "expanded_phrases": expanded_phrases,
        "matched_pairs": matched_pairs,
    }


def _beautify_math_notation(text: str) -> str:
    """Repair broken PDF LaTeX math glyphs (summations, hats, matrices, subscripts/superscripts)."""
    s = str(text or "")
    s = re.sub(r"[\uf8ee\uf8ef\uf8f0⎡⎢⎣]+", "[", s)
    s = re.sub(r"[\uf8f9\uf8fa\uf8fb⎤⎥⎦]+", "]", s)
    s = re.sub(r"\b([nNKCdM])\s*X\s+([iIjJkKmM]\s*=\s*\d+)", r"∑(\2..\1)", s)
    s = re.sub(
        r"\bP\s+([kKiIjJ]\s*∈\s*[A-Za-z0-9_()\s]+?)(?=\s+[A-Za-zˆ])",
        lambda m: f"∑({m.group(1).strip()})",
        s,
    )
    s = re.sub(r"\bP\s+(?=w2\b|\|)", "∑ ", s)
    s = re.sub(r"ˆ([a-zA-Z])", r"\1̂", s)
    s = re.sub(r"\)2(?=\s|$|[+,;.])", ")²", s)
    s = re.sub(r"∈\s*Rd\b", "∈ ℝ^d", s)
    s = re.sub(r"\blog2\b", "log₂", s)
    s = re.sub(r"\blog10\b", "log₁₀", s)
    s = re.sub(r"([θw])\s*∗", r"\1*", s)
    s = re.sub(r"\bw2\s+j\b", "w_j²", s)
    s = re.sub(r"\bσ2\b", "σ²", s)
    return s


def _format_clean_excerpt(text: str, max_len: int = 220) -> str:
    """Clean chunk boundary artifacts, math notation, and running footers on clean boundaries."""
    excerpt = _beautify_math_notation(text)
    excerpt = re.sub(r"\s+", " ", excerpt).strip()
    if not excerpt:
        return ""
    excerpt = re.sub(r"\b(?:Giáo trình học máy\s+\d+|\d+\s+Giáo trình học máy)\b", " ", excerpt)
    excerpt = re.sub(r"\s+", " ", excerpt).strip()
    excerpt = re.sub(r"^[,.;:)\]\-–—]+\s*", "", excerpt).strip()
    if excerpt and excerpt[0].islower():
        sent_match = re.search(r"[.?!]\s+([A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠ-Ỹ])", excerpt[:55])
        if sent_match:
            excerpt = excerpt[sent_match.start(1) :].strip()
        else:
            first_space = excerpt.find(" ")
            if 0 < first_space <= 4:
                excerpt = "... " + excerpt[first_space + 1 :].strip()
            else:
                excerpt = "... " + excerpt
    if len(excerpt) > max_len and excerpt[-1] not in ".?!:\")]”":
        cutoff_floor = int(len(excerpt) * 0.62)
        last_sent = -1
        for m in re.finditer(r"[.?!](?=\s|$)", excerpt):
            if m.end() >= cutoff_floor:
                last_sent = m.end()
        if last_sent != -1:
            excerpt = excerpt[:last_sent].strip()
        else:
            last_space = excerpt.rfind(" ")
            if last_space > cutoff_floor:
                excerpt = excerpt[:last_space].rstrip(",;:-–— ") + "..."
    if len(excerpt) > int(max_len * 1.45):
        target_cap = max_len
        sent_end = -1
        for m in re.finditer(r"[.?!](?=\s|$)", excerpt):
            if m.end() <= target_cap + 60:
                sent_end = m.end()
            elif sent_end != -1:
                break
        if sent_end >= int(target_cap * 0.5):
            excerpt = excerpt[:sent_end].strip()
        else:
            cut_sp = excerpt.rfind(" ", int(target_cap * 0.65), target_cap + 25)
            if cut_sp != -1:
                excerpt = excerpt[:cut_sp].rstrip(",;:-–— ") + "..."
            else:
                excerpt = excerpt[:target_cap].rstrip() + "..."
    return excerpt


def _format_citation(book_title: str, section_title: str, page_or_section: str) -> str:
    """Format grounded source citation as [Tên sách - Chương/Mục - Trang] when distinct."""
    sec = str(section_title or "").strip()
    pos = str(page_or_section or "").strip()
    if sec and pos and sec != pos:
        return f"[{book_title} - {sec} - {pos}]"
    return f"[{book_title} - {sec or pos}]"


def _synthesize_grounded_vietnamese_via_llm(
    query: str,
    chunks: List[Dict[str, Any]],
    matched_pairs: List[Tuple[str, str]],
) -> Optional[str]:
    """Optional strict grounded synthesis via local Ollama (returns None when offline/disabled)."""
    if os.getenv("TOS_DISABLE_OLLAMA", "0") == "1":
        return None
    if not chunks:
        return None

    base_url = (
        os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
        .strip()
        .replace("://localhost", "://127.0.0.1", 1)
        .rstrip("/")
    )
    model_name = os.getenv("MODEL_NAME", "qwen2.5:7b")

    glossary_hint = ", ".join(f"{vi} ({en})" for vi, en in matched_pairs)
    passages_block = "\n\n".join(
        f"{_format_citation(c['book_title'], c.get('section_title', ''), c['page_or_section'])}\n{c['content']}"
        for c in chunks
    )
    sys_msg = (
        "Ban la tro ly RAG nghien cuu sach cua he thong TOS. "
        "CHI DUOC DUA VAO cac doan trich ben duoi de tra loi ngan gon, mach lac bang tieng Viet, "
        "giu nguyen thuat ngu chuyen nganh tieng Anh trong ngoac don (vi du: lan truyen nguoc (Backpropagation)).\n"
        "Yeu cau trinh bay bat buoc:\n"
        "1) Neu doan trich co code Python/Pandas bi loi chinh ta hoac OCR nho tu PDF (vi du: 1st_nums -> lst_nums, MutiplyBy2 -> MultiplyBy2, xuong dong gay cu phap), hay tu dong hieu dinh nhe de doan code chay duoc ngay trong block ```python ... ```.\n"
        "2) Trinh bay cong thuc toan hoc ro rang, de doc tren man hinh dien thoai (tach dong rieng, ky hieu gon gang, khong de rac LaTeX vo font).\n"
        "3) Kem day du trich dan nguon theo dung dinh dang [Ten sach - Chuong/Muc - Trang]. TUYET DOI KHONG tu bia thong tin ngoai nguon.\n"
        'Chi tra ve DUY NHAT JSON hop le: {"vietnamese_answer": "..."}.'
    )
    user_msg = (
        f"Cau hoi: {query}\n"
        + (f"Thuat ngu lien quan: {glossary_hint}\n" if glossary_hint else "")
        + f"Cac doan trich nguon:\n{passages_block}"
    )
    try:
        from app.core.scheduler import PRIORITY_USER_CHAT, get_ollama_scheduler

        with get_ollama_scheduler().acquire_sync(priority=PRIORITY_USER_CHAT, label=f"book_rag:{model_name}"):
            with httpx.Client(timeout=12.0) as client:
                resp = client.post(
                    f"{base_url}/chat/completions",
                    json={
                        "model": model_name,
                        "messages": [
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": user_msg},
                        ],
                        "temperature": 0.0,
                    },
                )
        if resp.status_code != 200:
            return None
        raw = resp.json()["choices"][0]["message"]["content"]
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            return None
        parsed = json.loads(match.group(0))
        ans = str(parsed.get("vietnamese_answer") or "").strip()
        return ans if len(ans) >= 20 else None
    except Exception as exc:
        log_event(_LOGGER, logging.WARNING, "book_rag_llm_synthesis_failed", error=exc)
        return None


def detect_book_filter_from_query(query: str) -> str:
    """Return exact indexed book_title/file_name matched by `query`, or strict missing name, or ''."""
    return _resolve_detect_book_filter(query, books_db_path=get_books_db_path())


def query_books(
    query: str,
    book_filter: str = "",
    top_k: int = 4,
    use_llm: Optional[bool] = None,
    _allow_compare: bool = True,
) -> Dict[str, Any]:
    """
    Execute Cross-Lingual Local RAG search across data/books_index.db:
      1. Run incremental reindex if new/modified books exist in data/books/.
      2. Dynamically lock to a specific PDF/book whenever named (including partial titles & typos).
      3. Expand VI <-> EN technical terms cleanly.
      4. Rank passages via SQLite FTS5 BM25 + bilingual token/phrase overlap + Hybrid Vector Search.
      5. Support Multi-Entity Comparison, Full-Book TOC overview, Chapter Lock, and Subsection Lookup.
    """
    reindex_books(force=False)
    norm_q_full = _strip_accents(query)

    # Multi-chapter disambiguation: prefer the chapter attached to the core request phrase
    # (e.g. "ở chương 1 ... chi tiết về chương 11" -> 11) or the last explicitly mentioned chapter.
    target_chap_m = re.search(
        r"\b(?:chi tiet|noi dung|tom tat|giai thich|phan tich|ve|hoi|xem|doc|co muc nao|nhung muc nao|gom nhung muc nao)\s+"
        r"(?:ve\s+|cua\s+|trong\s+)?(?:chuong|chapter)\s+(\d{1,2})\b",
        norm_q_full,
    )
    all_chaps = re.findall(r"\b(?:chuong|chapter)\s+(\d{1,2})\b", norm_q_full)
    chapter_num = (
        int(target_chap_m.group(1))
        if target_chap_m
        else (int(all_chaps[-1]) if all_chaps else None)
    )

    # Subsection pattern X.Y or X.Y.Z (e.g. "chi tiết mục 1.4.1", "mục 4.2.2 nói gì")
    subsec_m = (
        re.search(r"\b(?:muc|phan|section)\s*(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\b", norm_q_full)
        or re.search(
            r"\b(?:chi tiet|noi dung|giai thich|tom tat|doc|xem|hoi|ve)\s+(?:ve\s+)?(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\b",
            norm_q_full,
        )
        or re.search(r"^\s*(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\b", norm_q_full)
    )
    subsec_num = subsec_m.group(1) if subsec_m else None

    asks_overview = bool(
        re.search(
            r"\b(?:noi ve gi|noi dung|tom tat|gioi thieu|gom nhung gi|co gi|chinh xac ve chuong|chinh xac ve chapter|"
            r"co muc nao|nhung muc nao|gom nhung muc nao|cac muc nao|co nhung muc|muc luc|danh sach muc|gom cac muc|"
            r"co chuong nao|nhung chuong nao|cac chuong nao|toan bo quyen sach|toan bo sach|cac chuong|trinh bay noi dung chinh|gioi thieu sach|tong quan sach)\b",
            norm_q_full,
        )
    )
    asks_key_points = bool(
        re.search(
            r"\b(?:quan trong|trong tam|cot loi|dang chu y|can nho|dinh nghia|khai niem|cau nao|y nao|diem nao|phan nao quan trong)\b",
            norm_q_full,
        )
    )

    with _get_connection() as _resolve_conn:
        target_book = resolve_target_book(_resolve_conn, query, explicit_book_filter=book_filter)
        total_books = int(_resolve_conn.execute("SELECT COUNT(*) FROM books").fetchone()[0])

    if target_book["status"] == "missing":
        avail = ", ".join(target_book["available_titles"][:6])
        return {
            "found": False,
            "query": query,
            "total_books": total_books,
            "locked_book_title": target_book["requested_name"],
            "expanded_terms": [],
            "citations": [],
            "chunks": [],
            "summary": (
                f"Không tìm thấy cuốn sách '{target_book['requested_name']}' trong kho tài liệu cục bộ"
                + (f" (hiện có: {avail})." if avail else ".")
            ),
        }

    locked_file = target_book["file_name"] if target_book["status"] == "locked" else ""
    locked_title = target_book["book_title"] if target_book["status"] == "locked" else ""
    effective_book_filter = locked_file

    # Multi-Entity Comparison Retrieval ("So sánh A và B" / "Phân biệt A với B")
    if _allow_compare and chapter_num is None and subsec_num is None:
        cmp_m = re.search(
            r"\b(?:so sanh|phan biet|khac nhau giua|su khac biet giua|giong va khac giua)\s+(.+?)\s+(?:va|voi|hay|so voi)\s+(.+?)$",
            norm_q_full,
        )
        if cmp_m:
            raw_a = cmp_m.group(1).strip(" ?.!,:;")
            raw_b = re.sub(
                r"\s+(?:trong|o|theo|cua)\s+(?:sach|giao trinh|tai lieu|quyen|cuon).*$",
                "",
                cmp_m.group(2).strip(),
            ).strip(" ?.!,:;")
            if len(raw_a) >= 2 and len(raw_b) >= 2:
                res_a = query_books(
                    f"khái niệm {raw_a}",
                    book_filter=effective_book_filter,
                    top_k=2,
                    use_llm=False,
                    _allow_compare=False,
                )
                res_b = query_books(
                    f"khái niệm {raw_b}",
                    book_filter=effective_book_filter,
                    top_k=2,
                    use_llm=False,
                    _allow_compare=False,
                )
                chunks_a = res_a.get("chunks") or []
                chunks_b = res_b.get("chunks") or []
                if chunks_a and chunks_b:
                    seen_ids = {c["chunk_id"] for c in chunks_a}
                    merged_chunks = list(chunks_a) + [c for c in chunks_b if c["chunk_id"] not in seen_ids]
                    merged_cits: List[str] = []
                    for ch in merged_chunks:
                        cit = _format_citation(ch["book_title"], ch.get("section_title", ""), ch["page_or_section"])
                        if cit not in merged_cits:
                            merged_cits.append(cit)
                    lines_a = [
                        f"  • {_format_citation(ch['book_title'], ch.get('section_title', ''), ch['page_or_section'])} {_format_clean_excerpt(ch['content'], max_len=340)}"
                        for ch in chunks_a[:2]
                    ]
                    lines_b = [
                        f"  • {_format_citation(ch['book_title'], ch.get('section_title', ''), ch['page_or_section'])} {_format_clean_excerpt(ch['content'], max_len=340)}"
                        for ch in chunks_b[:2]
                    ]
                    merged_summary = (
                        f"Thông tin đối chiếu trong sách về **{raw_a}** và **{raw_b}**:\n"
                        f"▸ Về **{raw_a}**:\n" + "\n".join(lines_a) + "\n"
                        f"▸ Về **{raw_b}**:\n" + "\n".join(lines_b)
                    )
                    out_cmp: Dict[str, Any] = {
                        "found": True,
                        "query": query,
                        "total_books": int(res_a.get("total_books") or res_b.get("total_books") or 0),
                        "expanded_terms": list(dict.fromkeys((res_a.get("expanded_terms") or []) + (res_b.get("expanded_terms") or []))),
                        "citations": merged_cits,
                        "chunks": merged_chunks,
                        "summary": merged_summary,
                    }
                    if locked_title:
                        out_cmp["locked_book_title"] = locked_title
                    return out_cmp

    expansion = expand_cross_lingual_query(query)
    expanded_tokens = expansion["expanded_tokens"]
    content_tokens = expansion["content_tokens"]
    matched_pairs = expansion["matched_pairs"]
    expanded_phrases = expansion["expanded_phrases"]

    # Distinguish "Chi tiết Chương X" (whole-chapter deep-dive) from topic queries inside Chapter X
    _chapter_meta_tokens = {
        "chuong", "chapter", "sach", "quyen", "cuon", "giao", "trinh", "gt",
        "hoc", "may", "pandas", "data", "preprocessing", "chi", "tiet",
        "noi", "dung", "giai", "thich", "phan", "tich", "toan", "bo", "day", "du",
        "cho", "toi", "hay", "ve", "cua", "trong", "o", "muc", "nao", "gom",
        "nhung", "cac", "co", "tom", "tat", "tong", "quan", "tat", "ca", "xem", "doc",
    }
    if chapter_num is not None:
        _chapter_meta_tokens.add(str(chapter_num))
    for _ch in all_chaps:
        _chapter_meta_tokens.add(str(_ch))
    remaining_topic_tokens = [t for t in content_tokens if t not in _chapter_meta_tokens]
    asks_chapter_detail = bool(
        chapter_num is not None
        and not subsec_num
        and not asks_key_points
        and re.search(
            r"\b(?:chi tiet|noi dung chi tiet|giai thich chi tiet|phan tich chi tiet|toan bo noi dung|day du)\b",
            norm_q_full,
        )
        and len(remaining_topic_tokens) <= 1
    )

    chap_patterns: List[str] = []
    chap_cond = ""
    if chapter_num is not None:
        chap_patterns = [
            f"Chương {chapter_num}:%",
            f"Chương {chapter_num} -%",
            f"Chương {chapter_num}.%",
            f"Chương {chapter_num} %",
            f"Chương {chapter_num}",
            f"Chuong {chapter_num}:%",
            f"Chuong {chapter_num} -%",
            f"Chuong {chapter_num}.%",
            f"Chuong {chapter_num} %",
            f"Chuong {chapter_num}",
            f"Chapter {chapter_num}:%",
            f"Chapter {chapter_num} -%",
            f"Chapter {chapter_num}.%",
            f"Chapter {chapter_num} %",
            f"Chapter {chapter_num}",
        ]
        chap_cond = " OR ".join("c.section_title LIKE ?" for _ in chap_patterns)

    chap_rows: List[Any] = []
    with _get_connection() as conn:
        total_books = int(conn.execute("SELECT COUNT(*) FROM books").fetchone()[0])
        if total_books == 0:
            return {
                "found": False,
                "query": query,
                "total_books": total_books,
                "expanded_terms": [en for _, en in matched_pairs],
                "citations": [],
                "chunks": [],
                "summary": "Không tìm thấy thông tin này trong kho sách đã nạp.",
            }

        # Direct Subsection Lookup ("chi tiết mục 1.4.1", "mục 4.2.2 nói gì")
        if subsec_num is not None:
            sub_sql = (
                "SELECT c.chunk_id, c.file_name, c.book_title, c.section_title, c.page_or_section, "
                "c.chunk_index, c.language, c.content, c.norm_content "
                "FROM book_chunks c WHERE (c.section_title LIKE ? OR c.content LIKE ?)"
            )
            sub_params: List[Any] = [f"%{subsec_num}%", f"%{subsec_num}%"]
            if chapter_num is not None and chap_cond:
                sub_sql += f" AND ({chap_cond})"
                sub_params.extend(chap_patterns)
            if locked_file:
                sub_sql += " AND c.file_name = ?"
                sub_params.append(locked_file)
            sub_sql += " ORDER BY c.file_name ASC, c.chunk_index ASC LIMIT 40"
            sub_rows = conn.execute(sub_sql, sub_params).fetchall()

            exact_sec_pat = re.compile(rf"(?<![\d.]){re.escape(subsec_num)}(?!\.?\d)")
            sec_title_hits = [r for r in sub_rows if exact_sec_pat.search(str(r["section_title"] or ""))]
            chosen_rows: List[Any] = []
            if sec_title_hits:
                first_file = sec_title_hits[0]["file_name"]
                first_sec = sec_title_hits[0]["section_title"]
                chosen_rows = [
                    r
                    for r in sec_title_hits
                    if r["file_name"] == first_file and r["section_title"] == first_sec
                ][:4]
            else:
                content_hits = [r for r in sub_rows if exact_sec_pat.search(str(r["content"] or ""))]
                chosen_rows = content_hits[:4]

            if chosen_rows:
                # Stitch consecutive chunks from the same subsection cleanly in page order
                stitched_content = str(chosen_rows[0]["content"] or "").strip()
                for nxt_r in chosen_rows[1:]:
                    nxt_txt = str(nxt_r["content"] or "").strip()
                    if not nxt_txt:
                        continue
                    tail = stitched_content[-120:].strip()
                    overlap_idx = -1
                    for probe_len in (90, 60, 35, 20):
                        if len(tail) >= probe_len:
                            probe = tail[-probe_len:]
                            pos = nxt_txt.find(probe)
                            if 0 <= pos <= 180:
                                overlap_idx = pos + len(probe)
                                break
                    cont = nxt_txt[overlap_idx:].strip() if overlap_idx != -1 else nxt_txt
                    if cont:
                        stitched_content = f"{stitched_content.rstrip()} {cont}"

                first_r = chosen_rows[0]
                last_r = chosen_rows[-1]
                page_span = str(first_r["page_or_section"] or "").strip()
                last_page = str(last_r["page_or_section"] or "").strip()
                if last_page and page_span and last_page != page_span:
                    page_span = f"{page_span} - {last_page}"

                top_chunks = [
                    {
                        "chunk_id": int(r["chunk_id"]),
                        "chunk_index": int(r["chunk_index"]),
                        "file_name": r["file_name"],
                        "book_title": r["book_title"],
                        "section_title": r["section_title"],
                        "page_or_section": r["page_or_section"],
                        "language": r["language"],
                        "content": str(r["content"]),
                        "score": 110.0,
                    }
                    for r in chosen_rows
                ]
                cit = _format_citation(str(first_r["book_title"]), str(first_r["section_title"] or ""), page_span)
                cleaned_body = _format_clean_excerpt(stitched_content, max_len=1400)
                return {
                    "found": True,
                    "query": query,
                    "total_books": total_books,
                    "expanded_terms": [en for _, en in matched_pairs],
                    "citations": [cit],
                    "chunks": top_chunks,
                    "summary": f"Nội dung chi tiết Mục {subsec_num}:\n1) {cit} {cleaned_body}",
                }

        # Direct Chapter Overview / Chapter Deep-Dive / Chapter Key-Points lookup
        if chapter_num is not None:
            chap_sql = (
                "SELECT c.chunk_id, c.file_name, c.book_title, c.section_title, c.page_or_section, "
                "c.chunk_index, c.language, c.content, c.norm_content, -10.0 AS bm25_score "
                f"FROM book_chunks c WHERE ({chap_cond})"
            )
            chap_params: List[Any] = list(chap_patterns)
            if locked_file:
                chap_sql += " AND c.file_name = ?"
                chap_params.append(locked_file)
            chap_sql += " ORDER BY c.file_name ASC, c.chunk_index ASC LIMIT ?"
            chap_params.append(250)
            chap_rows = conn.execute(chap_sql, chap_params).fetchall()
            if chap_rows and (asks_chapter_detail or asks_overview or asks_key_points or len(remaining_topic_tokens) == 0):
                sec_outline: List[str] = []
                seen_secs = set()
                for r in chap_rows:
                    st = str(r["section_title"] or "").strip()
                    pg = str(r["page_or_section"] or "").strip()
                    if st and st not in seen_secs:
                        seen_secs.add(st)
                        short_sec = st.split(" - ", 1)[1].strip() if " - " in st else st
                        sec_outline.append(f"• {short_sec} ({pg})" if pg and pg != st else f"• {short_sec}")

                def _kp_score(row: Any) -> float:
                    txt = str(row["content"] or "")
                    nt = str(row["norm_content"] or "")
                    sc = 0.0
                    if re.search(
                        r"Khái niệm\s*\d|Định nghĩa|Công thức|cần ghi nhớ|Nói một cách tổng quát|Về mặt bản chất|Ý tưởng cốt lõi|Tóm lại",
                        txt,
                        flags=re.IGNORECASE,
                    ):
                        sc += 35.0
                    if "•" in txt or "=" in txt:
                        sc += 10.0
                    for tok in content_tokens:
                        if tok not in {"cau", "nao", "quan", "trong", "chuong", "do", "nay", "co", "cac", "nhung", "y", "diem"} and tok in nt:
                            sc += 12.0
                    return sc

                if asks_key_points:
                    ranked_kp = sorted(chap_rows, key=_kp_score, reverse=True)
                    selected_rows = []
                    seen_sec_kp = set()
                    for r in ranked_kp:
                        sec_k = str(r["section_title"] or "")
                        if len(selected_rows) < top_k and (sec_k not in seen_sec_kp or len(selected_rows) < 2):
                            selected_rows.append(r)
                            seen_sec_kp.add(sec_k)
                    if not selected_rows:
                        selected_rows = list(chap_rows[:top_k])
                    intro = f"Các nội dung & khái niệm quan trọng trong Chương {chapter_num}:"
                    excerpt_len = 260
                elif asks_chapter_detail:
                    major_groups: Dict[str, List[Any]] = {}
                    major_order: List[str] = []
                    for r in chap_rows:
                        st = str(r["section_title"] or "").strip()
                        short_sec = st.split(" - ", 1)[1].strip() if " - " in st else st
                        m_maj = re.search(rf"\b({chapter_num}\.\d+)\b", short_sec)
                        key = m_maj.group(1) if m_maj else st
                        if key not in major_groups:
                            major_groups[key] = []
                            major_order.append(key)
                        major_groups[key].append(r)

                    selected_rows = []
                    for key in major_order[:10]:
                        group = major_groups[key]
                        best_row = max(
                            group,
                            key=lambda r: (
                                _kp_score(r)
                                + (25.0 if re.search(rf"\b{re.escape(key)}\.(?!\d)", str(r["section_title"] or "")) else 0.0)
                                + (8.0 if len(str(r["content"] or "")) >= 100 else 0.0),
                                -int(r["chunk_index"]),
                            ),
                        )
                        selected_rows.append(best_row)
                    intro = (
                        f"Chi tiết Chương {chapter_num} ({len(sec_outline)} mục):\n"
                        + "\n".join(sec_outline[:25])
                        + "\n\nNội dung trọng tâm theo từng mục lớn:"
                        if sec_outline
                        else f"Chi tiết Chương {chapter_num}:"
                    )
                    excerpt_len = 340
                else:
                    selected_rows = [chap_rows[0]]
                    seen_sec_ov = {str(chap_rows[0]["section_title"] or "")}
                    for r in chap_rows[1:]:
                        if len(selected_rows) >= top_k:
                            break
                        sec_k = str(r["section_title"] or "")
                        if sec_k not in seen_sec_ov:
                            selected_rows.append(r)
                            seen_sec_ov.add(sec_k)
                    if len(selected_rows) < top_k:
                        for r in chap_rows[1:]:
                            if len(selected_rows) >= top_k:
                                break
                            if r not in selected_rows:
                                selected_rows.append(r)
                    intro = (
                        f"Cấu trúc Chương {chapter_num} gồm {len(sec_outline)} mục chính:\n"
                        + "\n".join(sec_outline[:25])
                        + "\n\nNội dung chi tiết tiêu biểu:"
                        if sec_outline
                        else f"Thông tin tra cứu trong sách về Chương {chapter_num}:"
                    )
                    excerpt_len = 220

                top_chunks = [
                    {
                        "chunk_id": int(r["chunk_id"]),
                        "file_name": r["file_name"],
                        "book_title": r["book_title"],
                        "section_title": r["section_title"],
                        "page_or_section": r["page_or_section"],
                        "language": r["language"],
                        "content": str(r["content"]),
                        "score": 100.0,
                    }
                    for r in selected_rows
                ]
                citations = []
                for ch in top_chunks:
                    cit = _format_citation(ch["book_title"], ch.get("section_title", ""), ch["page_or_section"])
                    if cit not in citations:
                        citations.append(cit)
                snippet_lines = [
                    f"{i}) {_format_citation(ch['book_title'], ch.get('section_title', ''), ch['page_or_section'])} {_format_clean_excerpt(ch['content'], max_len=excerpt_len)}"
                    for i, ch in enumerate(top_chunks, start=1)
                ]
                summary = f"{intro}\n" + "\n".join(snippet_lines)
                out_chap: Dict[str, Any] = {
                    "found": True,
                    "query": query,
                    "total_books": total_books,
                    "expanded_terms": [en for _, en in matched_pairs],
                    "citations": citations,
                    "chunks": top_chunks,
                    "summary": summary,
                }
                if locked_title:
                    out_chap["locked_book_title"] = locked_title
                return out_chap
            if not chap_rows and (asks_chapter_detail or asks_overview or asks_key_points or len(remaining_topic_tokens) == 0):
                out_chap_miss: Dict[str, Any] = {
                    "found": False,
                    "query": query,
                    "total_books": total_books,
                    "expanded_terms": [en for _, en in matched_pairs],
                    "citations": [],
                    "chunks": [],
                    "summary": (
                        f"Không tìm thấy Chương {chapter_num} trong sách '{locked_title}'."
                        if locked_title
                        else f"Không tìm thấy Chương {chapter_num} trong tài liệu đã chọn."
                    ),
                }
                if locked_title:
                    out_chap_miss["locked_book_title"] = locked_title
                return out_chap_miss

        if asks_overview and locked_file and chapter_num is None and subsec_num is None:
            all_book_rows = conn.execute(
                "SELECT chunk_id, file_name, book_title, section_title, page_or_section, language, content "
                "FROM book_chunks WHERE file_name = ? "
                "ORDER BY chunk_index ASC",
                (locked_file,),
            ).fetchall()
            chap_entries: List[Dict[str, Any]] = []
            seen_chaps: set[int] = set()
            for r in all_book_rows:
                st = str(r["section_title"] or "").strip()
                head_sec = st.split(" - ", 1)[0].strip()
                m_ch = re.match(r"^(?:Chương|Chapter)\s+(\d{1,2})\b", head_sec, flags=re.IGNORECASE)
                if not m_ch:
                    continue
                c_num = int(m_ch.group(1))
                if c_num not in seen_chaps:
                    seen_chaps.add(c_num)
                    chap_entries.append({"chap_num": c_num, "head_sec": head_sec, "row": r})

            if len(chap_entries) >= 2:
                chap_entries.sort(key=lambda x: x["chap_num"])
                first_row = chap_entries[0]["row"]
                book_title = str(first_row["book_title"] or effective_book_filter)
                outline_lines = []
                for entry in chap_entries[:30]:
                    pg = str(entry["row"]["page_or_section"] or "").strip()
                    outline_lines.append(
                        f"• {entry['head_sec']} ({pg})" if pg and pg != entry["head_sec"] else f"• {entry['head_sec']}"
                    )
                selected_entries = chap_entries[: max(top_k, 5)]
                top_chunks = [
                    {
                        "chunk_id": int(e["row"]["chunk_id"]),
                        "file_name": e["row"]["file_name"],
                        "book_title": e["row"]["book_title"],
                        "section_title": e["row"]["section_title"],
                        "page_or_section": e["row"]["page_or_section"],
                        "language": e["row"]["language"],
                        "content": str(e["row"]["content"]),
                        "score": 85.0,
                    }
                    for e in selected_entries
                ]
                citations: List[str] = []
                for ch in top_chunks:
                    cit = _format_citation(ch["book_title"], ch.get("section_title", ""), ch["page_or_section"])
                    if cit not in citations:
                        citations.append(cit)
                snippet_lines = [
                    f"{i}) {_format_citation(ch['book_title'], ch.get('section_title', ''), ch['page_or_section'])} {_format_clean_excerpt(ch['content'], max_len=240)}"
                    for i, ch in enumerate(top_chunks, start=1)
                ]
                out_toc: Dict[str, Any] = {
                    "found": True,
                    "query": query,
                    "total_books": total_books,
                    "expanded_terms": [en for _, en in matched_pairs],
                    "citations": citations,
                    "chunks": top_chunks,
                    "summary": (
                        f"Mục lục tổng quan {len(chap_entries)} chương của sách **{book_title}**:\n"
                        + "\n".join(outline_lines)
                        + "\n\nNội dung mở đầu các chương tiêu biểu:\n"
                        + "\n".join(snippet_lines)
                    ),
                }
                if locked_title:
                    out_toc["locked_book_title"] = locked_title
                return out_toc

            ov_rows = conn.execute(
                "SELECT chunk_id, file_name, book_title, section_title, page_or_section, language, content "
                "FROM book_chunks WHERE file_name = ? "
                "AND (section_title LIKE 'Chương 1%' OR section_title LIKE 'Chapter 1%' OR chunk_index < 6) "
                "ORDER BY chunk_index ASC LIMIT ?",
                (locked_file, top_k),
            ).fetchall()
            if ov_rows:
                top_chunks = [
                    {
                        "chunk_id": int(r["chunk_id"]),
                        "file_name": r["file_name"],
                        "book_title": r["book_title"],
                        "section_title": r["section_title"],
                        "page_or_section": r["page_or_section"],
                        "language": r["language"],
                        "content": str(r["content"]),
                        "score": 80.0,
                    }
                    for r in ov_rows
                ]
                citations = []
                for ch in top_chunks:
                    cit = _format_citation(ch["book_title"], ch.get("section_title", ""), ch["page_or_section"])
                    if cit not in citations:
                        citations.append(cit)
                snippet_lines = [
                    f"{i}) {_format_citation(ch['book_title'], ch.get('section_title', ''), ch['page_or_section'])} {_format_clean_excerpt(ch['content'])}"
                    for i, ch in enumerate(top_chunks, start=1)
                ]
                out_ov: Dict[str, Any] = {
                    "found": True,
                    "query": query,
                    "total_books": total_books,
                    "expanded_terms": [en for _, en in matched_pairs],
                    "citations": citations,
                    "chunks": top_chunks,
                    "summary": "Thông tin tổng quan phần mở đầu trong sách:\n" + "\n".join(snippet_lines),
                }
                if locked_title:
                    out_ov["locked_book_title"] = locked_title
                return out_ov

        if not expanded_tokens:
            return {
                "found": False,
                "query": query,
                "total_books": total_books,
                "expanded_terms": [en for _, en in matched_pairs],
                "citations": [],
                "chunks": [],
                "summary": "Không tìm thấy thông tin này trong kho sách đã nạp.",
            }

        fts_parts = list(expanded_tokens)
        for ph in expanded_phrases:
            if " " in ph:
                fts_parts.append(f'"{ph}"')
        fts_terms = " OR ".join(fts_parts)
        sql = (
            "SELECT c.chunk_id, c.file_name, c.book_title, c.section_title, c.page_or_section, "
            "c.chunk_index, c.language, c.content, c.norm_content, bm25(book_chunks_fts) AS bm25_score "
            "FROM book_chunks_fts "
            "JOIN book_chunks c ON c.chunk_id = book_chunks_fts.chunk_id "
            "WHERE book_chunks_fts MATCH ?"
        )
        params: List[Any] = [fts_terms]
        # Strict Chapter Lock: restrict every FTS5 query to the explicitly named chapter
        if chapter_num is not None and chap_cond:
            sql += f" AND ({chap_cond})"
            params.extend(chap_patterns)
        if locked_file:
            sql += " AND c.file_name = ?"
            params.append(locked_file)
        sql += " ORDER BY bm25_score ASC LIMIT ?"
        params.append(max(120, top_k * 20))

        rows = list(conn.execute(sql, params).fetchall())
        bm25_ids = [int(r["chunk_id"]) for r in rows]

        # Hybrid Semantic Vector + RRF Augmentation (< 15ms offline or Ollama embeddings if enabled)
        dense_query = f"{query} {' '.join(en for _, en in matched_pairs)}".strip()
        hybrid_hits = search_hybrid_chunk_ids(
            conn=conn,
            db_key=str(get_books_db_path()),
            query_expanded=dense_query,
            book_filter=locked_file,
            chapter_num=chapter_num,
            top_k=40,
        )
        dense_sim_map: Dict[int, float] = {cid: sim for cid, sim in hybrid_hits if sim >= 0.16}
        dense_ids = [cid for cid, sim in hybrid_hits if sim >= 0.16]
        rrf_scores = reciprocal_rank_fusion(bm25_ids, dense_ids)

        existing_cids = set(bm25_ids)
        extra_cids = [cid for cid in dense_ids[:20] if cid not in existing_cids]
        if extra_cids:
            placeholders = ",".join("?" for _ in extra_cids)
            extra_rows = conn.execute(
                f"SELECT chunk_id, file_name, book_title, section_title, page_or_section, "
                f"chunk_index, language, content, norm_content, -0.5 AS bm25_score "
                f"FROM book_chunks WHERE chunk_id IN ({placeholders})",
                extra_cids,
            ).fetchall()
            if locked_file:
                extra_rows = [r for r in extra_rows if str(r["file_name"]) == locked_file]
            rows.extend(extra_rows)

    if not rows:
        if chapter_num is not None and chap_rows:
            rows = chap_rows[:top_k]
        else:
            empty_msg = (
                f"Không tìm thấy thông tin khớp trong Chương {chapter_num} của sách '{locked_title or 'đã chọn'}'."
                if chapter_num is not None
                else (
                    f"Không tìm thấy thông tin này trong sách '{locked_title}'."
                    if locked_title
                    else "Không tìm thấy thông tin này trong kho sách đã nạp."
                )
            )
            out_empty: Dict[str, Any] = {
                "found": False,
                "query": query,
                "total_books": total_books,
                "expanded_terms": [en for _, en in matched_pairs],
                "citations": [],
                "chunks": [],
                "summary": empty_msg,
            }
            if locked_title:
                out_empty["locked_book_title"] = locked_title
            return out_empty

    # Re-rank candidates using combined BM25 + Anchor Guardrail + Title Boost x2.0 + Formula/Definition Reranker
    scored_chunks: List[Tuple[float, Dict[str, Any]]] = []
    q_token_set = set(expanded_tokens)
    orig_token_set = set(content_tokens)
    query_has_vi_accents = _has_vi_accents(query)
    q_unicode_tokens = _unicode_content_tokens(query) if query_has_vi_accents else set()
    title_exclude_tokens = set(
        re.findall(r"[a-z0-9_]+", _strip_accents(f"{locked_file} {locked_title} {book_filter}"))
    )
    code_method_tokens = set(extract_mandatory_code_tokens(query, exclude_tokens=title_exclude_tokens))
    anchor_entities = _extract_anchor_entities(query, matched_pairs, exclude_tokens=title_exclude_tokens)

    norm_query = _strip_accents(query)
    asks_formula = bool(
        re.search(r"\b(?:cong thuc|tinh|phuong trinh|bieu thuc|formula|equation|calculate)\b", norm_query)
    )
    asks_theory_or_formula = asks_formula or bool(
        re.search(r"\b(?:la gi|dinh nghia|khai niem|giai thich|nguyen ly|hoat dong|what is|explain)\b", norm_query)
    )
    asks_summary_or_exercise = bool(
        re.search(r"\b(?:ket luan|tom tat|summary|bai tap|exercises|on tap)\b", norm_query)
    )
    asks_detailed = asks_formula or bool(
        re.search(
            r"\b(?:chi tiet|tung buoc|cac buoc|buoc thuc hien|hoat dong the nao|giai trinh|phan tich|vi sao|tai sao|dao ham|chung minh|quy trinh)\b",
            norm_query,
        )
    )

    for r in rows:
        norm_text = str(r["norm_content"])
        chunk_tokens = set(re.findall(r"[a-z0-9]+", norm_text))
        overlap_all = q_token_set & chunk_tokens
        overlap_orig = orig_token_set & chunk_tokens
        phrase_hits = sum(1 for ph in expanded_phrases if ph in norm_text)
        raw_lower = str(r["content"]).lower()
        code_hits = sum(
            1
            for ct in code_method_tokens
            if ct in chunk_tokens or re.search(rf"(?<![a-z0-9_]){re.escape(ct)}(?![a-z0-9_])", raw_lower)
        )
        if code_method_tokens and code_hits == 0:
            continue

        # Anchor Entity Guardrail: if query specifies hard entities (e.g. MultiplyBy2, Transformer, .melt()),
        # require them to be present in the candidate chunk so generic words ("hàm", "hướng dẫn") never leak across books.
        if anchor_entities:
            anchor_hits = sum(
                1 for anc in anchor_entities if anc in chunk_tokens or anc in norm_text
            )
            if anchor_hits == 0:
                continue

        # When both query and chunk use Vietnamese diacritics, verify exact accented word overlap
        # so accent-stripped homographs (e.g. "phở" vs "phổ", "thức" vs "thực") cannot trigger false hits.
        strict_vi_match = query_has_vi_accents and r["language"] == "vi"
        effective_orig_overlap = (
            (q_unicode_tokens & _unicode_content_tokens(str(r["content"])))
            if strict_vi_match
            else overlap_orig
        )

        # Require meaningful keyword evidence: >=1 expanded technical phrase hit, code method hit,
        # enough distinct non-stopword query tokens, or high dense semantic match without anchor violation.
        min_needed = 1 if len(orig_token_set) <= 1 else min(3, max(2, len(orig_token_set) // 2))
        cid = int(r["chunk_id"])
        dense_sim = dense_sim_map.get(cid, 0.0) if "dense_sim_map" in locals() else 0.0
        rrf_val = rrf_scores.get(cid, 0.0) if "rrf_scores" in locals() else 0.0
        has_evidence = (
            phrase_hits >= 1
            or code_hits >= 1
            or len(effective_orig_overlap) >= min_needed
            or (not strict_vi_match and len(overlap_all) >= min_needed)
            or (dense_sim >= 0.36 and (not strict_vi_match or len(effective_orig_overlap) >= min(2, min_needed)))
        )
        if not has_evidence:
            continue

        sec_norm = _strip_accents(str(r["section_title"]))
        sec_tokens = set(re.findall(r"[a-z0-9]+", sec_norm))
        sec_token_hits = len(q_token_set & sec_tokens)
        sec_phrase_hits = sum(1 for ph in expanded_phrases if ph in sec_norm)
        title_norm = _strip_accents(f"{r['book_title']} {r['section_title']}")
        title_tokens = set(re.findall(r"[a-z0-9]+", title_norm))
        title_token_hits = len(q_token_set & title_tokens)
        title_phrase_hits = sum(1 for ph in expanded_phrases if ph in title_norm)
        if sec_token_hits > 0 or sec_phrase_hits > 0:
            title_boost = 2.6
        elif title_token_hits > 0 or title_phrase_hits > 0:
            title_boost = 1.5
        else:
            title_boost = 1.0

        # Formula & Definition Reranker: penalize review/summary/exercise sections by default
        # unless the user explicitly asks for exercises, review questions, or summary.
        section_penalty = 1.0
        if not asks_summary_or_exercise:
            if any(
                bp in sec_norm
                for bp in (
                    "cau hoi on tap",
                    "bai tap thuc hanh",
                    "bai tap",
                    "ket luan",
                    "summary",
                    "exercises",
                    "tai lieu tham khao",
                    "references",
                )
            ):
                section_penalty = 0.5

        raw_content = str(r["content"])
        has_math_symbols = bool(
            re.search(r"[=∑∇≈]|(?:\blog(?:2|10)?\b|\bargmin\b|\bargmax\b)", raw_content)
        )
        formula_boost = 1.8 if (asks_formula and has_math_symbols) else 1.0

        definition_boost = 1.0
        if asks_theory_or_formula and not asks_formula:
            if re.search(r"\b(?:khai niem|dinh nghia|gioi thieu)\b", sec_norm) and (sec_token_hits > 0 or sec_phrase_hits > 0):
                definition_boost *= 2.2
            if re.search(
                r"Khái niệm\s*\d|Định nghĩa|là một lĩnh vực|là quá trình|là một phương pháp|là một thuật toán",
                raw_content,
                flags=re.IGNORECASE,
            ):
                definition_boost *= 1.6
            asks_code_explicit = bool(code_method_tokens) or bool(
                re.search(r"\b(?:code|python|sklearn|pandas|import|ham|vi du code)\b", norm_query)
            )
            if not asks_code_explicit and re.search(
                r"\b(?:from\s+\w+\s+import|import\s+\w+|pd\.read_csv)\b",
                raw_content,
            ):
                definition_boost *= 0.4
        if re.search(r"\b(?:tung buoc|cac buoc|quy trinh|thuat toan)\b", norm_query) and re.search(
            r"\b(?:buoc\s*\d|quy trinh|thuat toan|xay dung)\b", sec_norm
        ):
            definition_boost *= 1.45
        if asks_formula and re.search(r"\b(?:cong thuc|ham mat mat)\b", sec_norm):
            definition_boost *= 1.35

        bm25_pos = abs(float(r["bm25_score"]))
        base_score = (
            bm25_pos
            + 20.0 * phrase_hits
            + 2.5 * code_hits
            + 1.5 * len(overlap_all)
            + 1.0 * len(effective_orig_overlap)
            + 14.0 * rrf_val
        )
        score = base_score * title_boost * section_penalty * formula_boost * definition_boost
        item = {
            "chunk_id": int(r["chunk_id"]),
            "chunk_index": int(r["chunk_index"]),
            "file_name": r["file_name"],
            "book_title": r["book_title"],
            "section_title": r["section_title"],
            "page_or_section": r["page_or_section"],
            "language": r["language"],
            "content": raw_content,
            "score": round(score, 3),
        }
        scored_chunks.append((score, item))

    if not scored_chunks:
        out_unscored: Dict[str, Any] = {
            "found": False,
            "query": query,
            "total_books": total_books,
            "expanded_terms": [en for _, en in matched_pairs],
            "citations": [],
            "chunks": [],
            "summary": (
                f"Không tìm thấy thông tin này trong sách '{locked_title}'."
                if locked_title
                else "Không tìm thấy thông tin này trong kho sách đã nạp."
            ),
        }
        if locked_title:
            out_unscored["locked_book_title"] = locked_title
        return out_unscored

    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    top_chunks = [item for _, item in scored_chunks[:top_k]]
    if locked_file:
        top_chunks = [ch for ch in top_chunks if ch.get("file_name") == locked_file]
    if asks_detailed and top_chunks:
        with _get_connection() as conn:
            for ch in top_chunks:
                nxt_row = conn.execute(
                    "SELECT content FROM book_chunks WHERE file_name = ? AND chunk_index = ?",
                    (ch["file_name"], ch["chunk_index"] + 1),
                ).fetchone()
                if nxt_row:
                    cur_txt = str(ch["content"] or "")
                    nxt_txt = str(nxt_row["content"] or "")
                    tail = cur_txt[-120:].strip()
                    overlap_idx = -1
                    for probe_len in (90, 60, 35, 20):
                        if len(tail) >= probe_len:
                            probe = tail[-probe_len:]
                            pos = nxt_txt.find(probe)
                            if 0 <= pos <= 180:
                                overlap_idx = pos + len(probe)
                                break
                    cont = nxt_txt[overlap_idx:].strip() if overlap_idx != -1 else nxt_txt.strip()
                    if cont:
                        ch["content"] = f"{cur_txt.rstrip()} {cont[:450]}"

    citations = []
    seen_cit = set()
    for ch in top_chunks:
        cit = _format_citation(ch["book_title"], ch.get("section_title", ""), ch["page_or_section"])
        if cit not in seen_cit:
            seen_cit.add(cit)
            citations.append(cit)

    # Bilingual terminology banner preserving English terms in parentheses
    if matched_pairs:
        term_str = ", ".join(f"{vi} ({en})" for vi, en in matched_pairs)
        intro = f"Thông tin tra cứu trong sách về {term_str}:"
    else:
        intro = "Thông tin tra cứu tìm thấy trong kho sách:"

    should_use_llm = all(c["language"] == "en" for c in top_chunks) if use_llm is None else bool(use_llm)
    llm_summary = _synthesize_grounded_vietnamese_via_llm(query, top_chunks, matched_pairs) if should_use_llm else None
    if llm_summary and citations and not any(c in llm_summary for c in citations):
        llm_summary = f"{llm_summary}\nNguồn: {', '.join(citations[:2])}"
    snippet_lines = []
    excerpt_max_len = 760 if asks_detailed else 220
    for idx, ch in enumerate(top_chunks, start=1):
        cit = _format_citation(ch["book_title"], ch.get("section_title", ""), ch["page_or_section"])
        excerpt = _format_clean_excerpt(ch["content"], max_len=excerpt_max_len)
        snippet_lines.append(f"{idx}) {cit} {excerpt}")

    if llm_summary:
        summary = f"{intro}\n{llm_summary}\n\nTrích dẫn nguồn:\n" + "\n".join(snippet_lines)
    else:
        summary = f"{intro}\n" + "\n".join(snippet_lines)

    out_final: Dict[str, Any] = {
        "found": True,
        "query": query,
        "total_books": total_books,
        "retrieval_mode": "hybrid_bm25_rrf",
        "expanded_terms": [en for _, en in matched_pairs],
        "citations": citations,
        "chunks": top_chunks,
        "summary": summary,
    }
    if locked_title:
        out_final["locked_book_title"] = locked_title
    return out_final
