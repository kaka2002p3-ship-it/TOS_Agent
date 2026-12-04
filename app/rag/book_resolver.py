"""
Dynamic Fuzzy PDF/Book Resolver for TOS Book RAG (`app.rag.book_resolver`).
Resolves user book references (exact filenames, partial titles, typos, bilingual hints)
against all indexed documents in `books` table so queries lock strictly to `c.file_name = ?`.
"""

import difflib
import logging
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from app.logging_utils import get_logger, log_event
from app.rag.parsers import _BOOK_QUERY_STOPWORDS, _strip_accents

_LOGGER = get_logger("rag.book_resolver")

_GENERIC_ENGLISH_WORDS = frozenset(
    {
        "python", "code", "api", "ai", "ml", "json", "pdf", "data", "index",
        "model", "book", "test", "web", "file", "list", "dict", "string",
        "z-score", "zscore", "iqr", "outlier", "outliers", "boxplot", "kmeans",
        "k-means", "knn", "svm", "naive", "bayes", "ridge", "lasso", "perceptron",
        "sigmoid", "softmax", "relu", "entropy", "gini", "pca", "elbow",
        "silhouette", "centroid", "centroids", "epoch", "batch", "stochastic",
        "min-max", "minmax", "scaler", "standardization", "normalization",
    }
)

_GENERIC_SINGLE_TOKEN_GUARD = frozenset(
    {
        "python", "data", "hoc", "may", "ai", "ml", "code", "lap", "trinh",
        "co", "ban", "nang", "cao", "book", "sach", "guide", "intro",
        "introduction", "rust", "java", "cpp", "csharp",
    }
)


def _normalize_tech_symbols(text: str) -> str:
    """Preserve C++ / C# tokens as distinct alphanumeric identifiers before regex tokenization."""
    normalized = re.sub(r"(?<![a-z0-9])c\+\+(?![a-z0-9+])", "cpp", str(text or ""), flags=re.IGNORECASE)
    return re.sub(r"(?<![a-z0-9])c#(?![a-z0-9#])", "csharp", normalized, flags=re.IGNORECASE)


def extract_mandatory_code_tokens(
    query: str,
    exclude_tokens: Optional[Set[str]] = None,
) -> List[str]:
    """
    Extract explicit code symbols/methods (`.melt()`, `.quantum_warp()`, `SuperQuantumSort()`,
    `quantum_warp()`) that MUST appear verbatim in retrieved chunks.
    """
    excluded = {t.lower() for t in (exclude_tokens or set())}
    tokens: List[str] = []
    seen: Set[str] = set()
    for pat in (
        r"(?<![a-zA-Z0-9_])\.([a-zA-Z_][a-zA-Z0-9_]{2,})\s*\(",
        r"\b([A-Z][a-z]+[A-Z][A-Za-z0-9_]*)\b",
        r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\s*\(",
    ):
        for match in re.findall(pat, str(query or "")):
            low = match.lower()
            if low in excluded or low in _BOOK_QUERY_STOPWORDS or low in seen:
                continue
            seen.add(low)
            tokens.append(low)
    return tokens


def _extract_anchor_entities(
    query: str,
    matched_pairs: List[Tuple[str, str]],
    exclude_tokens: Optional[Set[str]] = None,
) -> List[str]:
    """
    Extract hard anchor entities from a query (e.g. mixed-case identifiers like 'MultiplyBy2',
    dot-methods like '.melt()', or specific technical English terms), stripping book-title tokens.
    """
    excluded = {t.lower() for t in (exclude_tokens or set())}
    anchors: List[str] = []
    seen = set()

    for m in re.findall(r"\.([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", query):
        low = m.lower()
        if low not in excluded and low not in seen:
            seen.add(low)
            anchors.append(low)

    for tok in re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", query):
        low = tok.lower()
        if low in excluded or low in _BOOK_QUERY_STOPWORDS or low in _GENERIC_ENGLISH_WORDS:
            continue
        is_mixed_case = bool(re.search(r"[a-z][A-Z]|[A-Z][a-z]+[A-Z]", tok))
        has_underscore_or_digit = "_" in tok or bool(re.search(r"[a-zA-Z]\d|\d[a-zA-Z]", tok))
        if (is_mixed_case or has_underscore_or_digit) and low not in seen:
            seen.add(low)
            anchors.append(low)

    glossary_en_words = {
        w for _, en in matched_pairs for w in re.findall(r"[a-z0-9]+", _strip_accents(en))
    }
    words = query.split()
    for idx, raw_w in enumerate(words):
        clean_w = re.sub(r"^[^\w]+|[^\w]+$", "", raw_w)
        has_foreign_latin = bool(re.search(r"[äöüßñçøåæœïîëÿÄÖÜÑÇØÅÆŒÏÎËŸ]", clean_w))
        if not clean_w or not re.fullmatch(
            r"[A-Za-zäöüßñçøåæœïîëÿÄÖÜÑÇØÅÆŒÏÎËŸ][A-Za-z0-9\-äöüßñçøåæœïîëÿÄÖÜÑÇØÅÆŒÏÎËŸ]{2,}",
            clean_w,
        ):
            continue
        low = _strip_accents(clean_w).lower()
        if low in excluded or low in _BOOK_QUERY_STOPWORDS or low in _GENERIC_ENGLISH_WORDS or low in glossary_en_words:
            continue
        if has_foreign_latin or (idx > 0 and clean_w[0].isupper()) or len(low) >= 6:
            if low not in seen:
                seen.add(low)
                anchors.append(low)

    norm_q = _strip_accents(query)
    for genre_tok in ("tieu thuyet", "truyen tranh", "truyen cuoi", "tieu su"):
        if re.search(rf"\b{re.escape(genre_tok)}\b", norm_q) and genre_tok not in seen:
            seen.add(genre_tok)
            anchors.append(genre_tok)
    if re.search(r"\btruyện\b", query.lower()) and "truyen" not in seen:
        seen.add("truyen")
        anchors.append("truyen")

    return anchors

_GENERIC_BOOK_REF_NAMES = frozenset(
    {
        "nay", "do", "kia", "ay", "da nap", "cuc bo", "hoc", "doc",
        "tieu thuyet", "truyen tranh", "truyen cuoi", "moi", "cu", "nao", "gi",
        "cua ban", "cua toi", "tren", "duoi", "nay khong", "do khong",
    }
)

_BOOK_TITLE_TOKEN_STOPWORDS = frozenset(
    {
        "sach", "giao", "trinh", "quyen", "cuon", "tai", "lieu", "file", "pdf", "docx",
        "txt", "md", "epub", "chuong", "chapter", "muc", "phan", "section", "trang",
        "page", "trong", "theo", "cua", "ve", "cho", "toi", "hoi", "noi", "viet",
        "gi", "sao", "co", "khong", "nao", "nhung", "cac", "tom", "tat", "chi",
        "tiet", "toan", "bo", "day", "du", "in", "for", "and", "the", "to", "of",
        "on", "with", "how", "learn", "effectively", "publishing", "packt",
    }
)

_BOOK_NOUN_PREFIX_RE = (
    r"(?:file|(?:cuon|quyen|bo)\s+(?:sach|giao trinh|tai lieu)|sach|giao trinh|gt|tai lieu|quyen|cuon)"
)


def _trim_book_candidate(raw_cand: str) -> str:
    cand = re.sub(
        r"\s*\b(?:noi ve|noi gi|noi sao|viet gi|co gi|co nhung|co bao nhieu|co chuong|co muc|"
        r"la gi|la sao|bao nhieu|phan nao|muc nao|chuong \d+|chapter \d+|trang \d+|section \d+|"
        r"tom tat|giai thich|chi tiet|hay cho|hay giup|cho toi|giup toi|de |khong\b)\b.*$",
        "",
        raw_cand.strip(),
    ).strip(" ?.!,:;-_")
    cand = re.sub(
        r"^(?:noi ve|noi gi|noi sao|viet gi|co gi|giai thich|tom tat|chi tiet|ve|cua)\b.*$",
        "",
        cand,
    ).strip(" ?.!,:;-_")
    if not cand or cand in _GENERIC_BOOK_REF_NAMES or len(cand) < 2:
        return ""
    if re.fullmatch(r"(?:chuong|chapter|muc|phan|trang)\s*\d*", cand):
        return ""
    return cand


def _extract_book_candidate_and_strictness(query: str) -> Tuple[str, bool]:
    """
    Extract a book title/filename candidate from `query` plus `strict_missing` flag.
    `strict_missing=True` ONLY when syntax unambiguously specifies a book title
    (extension `.pdf`, quoted title after book noun, or `"chuong/muc ... sach <Title>"` / `"sach <Title> noi gi/co gi/trang N"`),
    preventing generic `"Trong sách giải thích hàm X"` topic queries from triggering missing-book errors.
    """
    raw = str(query or "").strip()
    norm = _normalize_tech_symbols(_strip_accents(raw))
    had_cpp = bool(re.search(r"(?<![a-z0-9])c\+\+(?![a-z0-9+])", raw, flags=re.IGNORECASE))
    had_csharp = bool(re.search(r"(?<![a-z0-9])c#(?![a-z0-9#])", raw, flags=re.IGNORECASE))

    def _restore_tech(cand_str: str) -> str:
        out = cand_str
        if had_cpp:
            out = re.sub(r"\bcpp\b", "C++", out)
        if had_csharp:
            out = re.sub(r"\bcsharp\b", "C#", out)
        return out

    ext_m = re.search(r"([a-z0-9_\-\s]{2,90}\.(?:pdf|docx|md|txt|epub))\b", norm)
    if ext_m:
        return ext_m.group(1).strip(" ._-"), True

    q_m = re.search(rf"\b{_BOOK_NOUN_PREFIX_RE}\s+[\"']([^\"']{{2,140}})[\"']", raw, flags=re.IGNORECASE)
    if q_m:
        return q_m.group(1).strip(), True

    # Unambiguous explicit book naming patterns (e.g. "Chương 1 sách Lập trình Rust nói gì?", "giáo trình Triết học trang 250")
    strict_pat = (
        re.search(rf"\b(?:chuong|chapter|muc|phan|section)\s+[0-9.]+\s+(?:trong\s+|cua\s+|o\s+)?{_BOOK_NOUN_PREFIX_RE}\s+([a-z0-9][a-z0-9\s\-_]{{1,75}})", norm)
        or re.search(rf"\b{_BOOK_NOUN_PREFIX_RE}\s+([a-z0-9][a-z0-9\s\-_]{{1,75}}?)\s+(?:noi ve|noi gi|noi sao|viet gi|co gi|co chuong|co muc|chuong\s+\d+|chapter\s+\d+|muc\s+\d+(?:\.\d+)*|section\s+\d+|phan\s+\d+|trang\s+\d+)\b", norm)
        or re.search(rf"\b(?:trong|cua|o)\s+{_BOOK_NOUN_PREFIX_RE}\s+([a-z0-9][a-z0-9\s\-_]{{1,75}}?)\s+(?:co gi|co chuong|chuong\s+\d+|chapter\s+\d+|muc\s+\d+|trang\s+\d+|noi ve|noi gi)\b", norm)
    )
    if strict_pat:
        trimmed = _trim_book_candidate(strict_pat.group(1))
        if trimmed:
            return _restore_tech(trimmed), True

    noun_m = re.search(rf"\b{_BOOK_NOUN_PREFIX_RE}\s+([a-z0-9][a-z0-9\s\-_]{{1,75}})", norm)
    if noun_m:
        trimmed = _trim_book_candidate(noun_m.group(1))
        if trimmed:
            return _restore_tech(trimmed), False
    return "", False


def _score_text_against_book(candidate_norm: str, file_name: str, book_title: str, idf_map: Dict[str, float]) -> float:
    """Score how strongly `candidate_norm` identifies a specific indexed book (supports typos & partial titles)."""
    cand_norm_tech = _normalize_tech_symbols(candidate_norm)
    stem = Path(file_name).stem
    fn_norm = _normalize_tech_symbols(_strip_accents(stem))
    title_norm = _normalize_tech_symbols(_strip_accents(book_title))
    book_tokens = [
        t for t in re.findall(r"[a-z0-9]+", f"{fn_norm} {title_norm}")
        if len(t) >= 2 and t not in _BOOK_TITLE_TOKEN_STOPWORDS
    ]
    book_token_set = list(dict.fromkeys(book_tokens))
    cand_tokens = [
        t for t in re.findall(r"[a-z0-9]+", cand_norm_tech)
        if len(t) >= 2 and t not in _BOOK_TITLE_TOKEN_STOPWORDS
    ]
    if not book_token_set or not cand_tokens:
        return 0.0

    aug_cand = list(cand_tokens)
    joined_cand = " ".join(cand_tokens)
    if "tien" in cand_tokens and "xu" in cand_tokens and "ly" in cand_tokens:
        aug_cand.extend(["data", "preprocessing"])
    if "pandas" in cand_tokens:
        aug_cand.extend(["data", "preprocessing", "python"])
    if "machine" in cand_tokens and "learning" in cand_tokens:
        aug_cand.extend(["hoc", "may"])

    score = 0.0
    if len(cand_norm_tech) >= 5 and (cand_norm_tech in title_norm or cand_norm_tech in fn_norm):
        score += 45.0
    if title_norm and len(title_norm) >= 5 and title_norm in cand_norm_tech:
        score += 55.0

    matched_bt = set()
    for qt in dict.fromkeys(aug_cand):
        if qt in book_token_set and qt not in matched_bt:
            matched_bt.add(qt)
            score += 10.0 * idf_map.get(qt, 1.0)
            continue
        if len(qt) >= 4:
            best_ratio = 0.0
            best_bt = ""
            for bt in book_token_set:
                if bt in matched_bt or len(bt) < 4:
                    continue
                ratio = difflib.SequenceMatcher(None, qt, bt).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_bt = bt
            if best_ratio >= 0.78 and best_bt:
                matched_bt.add(best_bt)
                score += 8.5 * idf_map.get(best_bt, 1.0)

    if len(matched_bt) >= 2:
        score += 6.0 * len(matched_bt)
    elif joined_cand and any(joined_cand in bt for bt in book_token_set if len(bt) >= 6):
        score += 14.0

    # Prevent false-locks when a multi-word book name matches only 1 generic token (e.g. "python" in "Lap trinh Python nang cao")
    if len(cand_tokens) >= 3 and len(matched_bt) == 1 and score < 40.0:
        sole = next(iter(matched_bt))
        if sole in _GENERIC_SINGLE_TOKEN_GUARD or (len(matched_bt) / len(cand_tokens)) < 0.40:
            return 0.0

    return score


def resolve_target_book(
    conn: sqlite3.Connection,
    query: str,
    explicit_book_filter: str = "",
) -> Dict[str, Any]:
    """
    Dynamically resolve whether `query` / `explicit_book_filter` targets a specific indexed book:
      - `status="locked"` with exact `file_name` & `book_title`
      - `status="missing"` when a named book does not exist in `books`
      - `status="none"` for cross-book topic queries without a specific book target.
    """
    rows = conn.execute("SELECT file_name, book_title FROM books ORDER BY file_name ASC").fetchall()
    if not rows:
        return {"status": "none", "file_name": "", "book_title": "", "requested_name": "", "available_titles": []}

    available_titles = [str(r["book_title"] or r["file_name"]) for r in rows]
    df_counts: Dict[str, int] = {}
    for r in rows:
        toks = {
            t for t in re.findall(r"[a-z0-9]+", _strip_accents(f"{Path(r['file_name']).stem} {r['book_title']}"))
            if len(t) >= 2 and t not in _BOOK_TITLE_TOKEN_STOPWORDS
        }
        for t in toks:
            df_counts[t] = df_counts.get(t, 0) + 1
    n_books = len(rows)
    idf_map = {t: (1.8 if c == 1 and n_books > 1 else 1.0) for t, c in df_counts.items()}

    def _pick_best(candidate_text: str, min_score: float) -> Tuple[Optional[Dict[str, str]], float]:
        cand_norm = _strip_accents(candidate_text)
        scored: List[Tuple[float, str, str]] = []
        for r in rows:
            fn = str(r["file_name"])
            bt = str(r["book_title"] or Path(fn).stem)
            sc = _score_text_against_book(cand_norm, fn, bt, idf_map)
            scored.append((sc, fn, bt))
        scored.sort(key=lambda x: x[0], reverse=True)
        if not scored or scored[0][0] < min_score:
            return None, (scored[0][0] if scored else 0.0)
        if len(scored) >= 2 and scored[0][0] - scored[1][0] < 4.0 and scored[1][0] >= min_score:
            return None, scored[0][0]
        return {"file_name": scored[0][1], "book_title": scored[0][2]}, scored[0][0]

    exp_clean = str(explicit_book_filter or "").strip()
    if exp_clean:
        hit, _ = _pick_best(exp_clean, min_score=8.5)
        if hit is not None:
            return {"status": "locked", **hit, "requested_name": exp_clean, "available_titles": available_titles}
        return {"status": "missing", "file_name": "", "book_title": "", "requested_name": exp_clean, "available_titles": available_titles}

    named_cand, is_strict_missing = _extract_book_candidate_and_strictness(query)
    if named_cand:
        hit, _ = _pick_best(named_cand, min_score=9.5)
        if hit is not None:
            return {"status": "locked", **hit, "requested_name": named_cand, "available_titles": available_titles}
        hit_full, _ = _pick_best(query, min_score=22.0)
        if hit_full is not None:
            return {"status": "locked", **hit_full, "requested_name": named_cand, "available_titles": available_titles}
        if is_strict_missing:
            return {"status": "missing", "file_name": "", "book_title": "", "requested_name": named_cand, "available_titles": available_titles}

    hit_implicit, _ = _pick_best(query, min_score=22.0)
    if hit_implicit is not None:
        return {"status": "locked", **hit_implicit, "requested_name": hit_implicit["book_title"], "available_titles": available_titles}

    return {"status": "none", "file_name": "", "book_title": "", "requested_name": "", "available_titles": available_titles}


def detect_book_filter_from_query(query: str, books_db_path: Optional[Path] = None) -> str:
    """Return exact indexed book_title/file_name matched by `query`, or strict missing name, or ''."""
    raw = str(query or "").strip()
    q_m = re.search(rf"\b{_BOOK_NOUN_PREFIX_RE}\s+[\"']([^\"']{{2,140}})[\"']", raw, flags=re.IGNORECASE)
    if q_m:
        return q_m.group(1).strip()
    try:
        if books_db_path is not None and books_db_path.exists():
            conn = sqlite3.connect(str(books_db_path), timeout=5.0)
            conn.row_factory = sqlite3.Row
            try:
                res = resolve_target_book(conn, raw)
                if res["status"] == "locked":
                    return str(res["book_title"] or res["file_name"])
                if res["status"] == "missing":
                    return str(res["requested_name"])
            finally:
                conn.close()
    except Exception as exc:
        log_event(_LOGGER, logging.WARNING, "book_resolver_db_fallback", error=exc)
    cand, is_strict = _extract_book_candidate_and_strictness(raw)
    return cand if is_strict else ""
