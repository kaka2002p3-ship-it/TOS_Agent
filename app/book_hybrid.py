"""
Hybrid Retrieval Engine for TOS Book RAG (BM25 FTS5 + Neural Ollama Embeddings + Dense RRF):
  - Fast offline TF-IDF Dual-Granularity Matrix (word 1-2 grams + char_wb 3-4 grams)
    using scikit-learn sparse CSR matrices cached both in RAM and on disk as safe
    `.hybrid_cache.npz` + `.hybrid_cache.json` (zero pickle deserialization risk).
  - Real neural dense embeddings via local Ollama (`TOS_EMBED_MODEL`, e.g. `nomic-embed-text`),
    pre-computed into SQLite `chunk_embeddings` during indexing and loaded as a contiguous
    L2-normalized float32 matrix inside the hybrid index cache (< 1 ms per query).
  - Reciprocal Rank Fusion (RRF) combining lexical BM25 rank and semantic vector rank
    while strictly respecting Chapter Lock and Book Filter constraints.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import sqlite3
import struct
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as sklearn_l2_normalize

from app.logging_utils import get_logger, log_event

_LOGGER = get_logger("book_hybrid")

_WORD_TOKEN_RE = re.compile(r"(?u)\b[a-z0-9]{2,}\b")
_MULTI_SPACE_RE = re.compile(r"\s\s+")


class _SerializedTfidfQueryEncoder:
    """
    Safe, pickle-free query-time TF-IDF encoder reconstructed from JSON + NumPy `.npz` arrays.
    Matches scikit-learn `TfidfVectorizer(sublinear_tf=True, norm="l2")` for word/char_wb n-grams.
    """

    def __init__(
        self,
        vocabulary: Dict[str, int],
        idf: np.ndarray,
        analyzer: str,
        ngram_range: Tuple[int, int],
    ) -> None:
        self.vocabulary_ = vocabulary
        self.idf_ = np.asarray(idf, dtype=np.float32)
        self.analyzer = analyzer
        self.ngram_range = ngram_range

    def _extract_terms(self, text: str) -> List[str]:
        doc = str(text or "").lower()
        min_n, max_n = self.ngram_range
        if self.analyzer == "word":
            tokens = _WORD_TOKEN_RE.findall(doc)
            if min_n == 1 and max_n == 1:
                return tokens
            terms = list(tokens) if min_n == 1 else []
            for n in range(max(2, min_n), max_n + 1):
                for i in range(len(tokens) - n + 1):
                    terms.append(" ".join(tokens[i : i + n]))
            return terms

        cleaned = _MULTI_SPACE_RE.sub(" ", doc)
        terms = []
        for word in cleaned.split():
            padded = f" {word} "
            w_len = len(padded)
            for n in range(min_n, min(max_n, w_len) + 1):
                for i in range(w_len - n + 1):
                    terms.append(padded[i : i + n])
        return terms

    def transform(self, raw_documents: Sequence[str]) -> csr_matrix:
        indptr: List[int] = [0]
        indices: List[int] = []
        data: List[float] = []
        n_features = int(len(self.idf_))

        for doc in raw_documents:
            counts: Counter[int] = Counter()
            for term in self._extract_terms(doc):
                idx = self.vocabulary_.get(term)
                if idx is not None:
                    counts[idx] += 1
            if counts:
                row_pairs: List[Tuple[int, float]] = []
                sq_sum = 0.0
                for idx, tf in counts.items():
                    val = (1.0 + math.log(tf)) * float(self.idf_[idx])
                    row_pairs.append((idx, val))
                    sq_sum += val * val
                inv_norm = 1.0 / math.sqrt(sq_sum) if sq_sum > 0.0 else 1.0
                row_pairs.sort(key=lambda item: item[0])
                for idx, val in row_pairs:
                    indices.append(idx)
                    data.append(val * inv_norm)
            indptr.append(len(indices))

        return csr_matrix(
            (np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
            shape=(len(raw_documents), n_features),
            dtype=np.float32,
        )

_HYBRID_INDEX_CACHE: Dict[str, Any] = {
    "signature": None,
    "chunk_ids": [],
    "file_names": [],
    "book_titles": [],
    "section_norms": [],
    "word_vec": None,
    "char_vec": None,
    "word_mat": None,
    "char_mat": None,
    "emb_mat": None,
    "has_emb_mask": None,
}

_QUERY_EMB_CACHE: Dict[Tuple[str, str, str], np.ndarray] = {}


def _strip_accents_local(text: str) -> str:
    replaced = str(text or "").replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFKD", replaced)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch)).lower()


def get_hybrid_cache_path(db_key: str) -> Path:
    """Return sibling disk `.npz` cache file path for a given books_index.db path."""
    return Path(db_key).with_suffix(".hybrid_cache.npz")


def get_hybrid_meta_path(db_key: str) -> Path:
    """Return sibling JSON metadata cache path for a given books_index.db path."""
    return Path(db_key).with_suffix(".hybrid_cache.json")


def invalidate_hybrid_cache(db_key: Optional[str] = None) -> None:
    """Reset in-memory hybrid index cache and optionally delete the on-disk cache files."""
    _HYBRID_INDEX_CACHE.update(
        {
            "signature": None,
            "chunk_ids": [],
            "file_names": [],
            "book_titles": [],
            "section_norms": [],
            "word_vec": None,
            "char_vec": None,
            "word_mat": None,
            "char_mat": None,
            "emb_mat": None,
            "has_emb_mask": None,
        }
    )
    _QUERY_EMB_CACHE.clear()
    if db_key:
        for candidate in (
            get_hybrid_cache_path(db_key),
            get_hybrid_meta_path(db_key),
            Path(db_key).with_suffix(".hybrid_cache.pkl"),
        ):
            try:
                candidate.unlink(missing_ok=True)
            except OSError:
                pass


def ensure_embeddings_table(conn: sqlite3.Connection) -> None:
    """Create optional chunk_embeddings storage table inside books_index.db."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunk_embeddings (
            chunk_id INTEGER PRIMARY KEY,
            model_name TEXT NOT NULL,
            dim INTEGER NOT NULL,
            vector_blob BLOB NOT NULL
        )
        """
    )


def pack_vector(vec: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *(float(x) for x in vec))


def unpack_vector(blob: bytes) -> np.ndarray:
    n = len(blob) // 4
    return np.asarray(struct.unpack(f"<{n}f", blob), dtype=np.float32)


def _format_embed_text(text: str, embed_model: str, is_query: bool) -> str:
    body = str(text or "").strip()[:1600]
    if embed_model.lower().startswith("nomic-embed"):
        prefix = "search_query: " if is_query else "search_document: "
        if not body.startswith(prefix):
            return f"{prefix}{body}"
    return body


def _get_ollama_native_base() -> str:
    """Resolve Ollama base URL forcing IPv4 127.0.0.1 over localhost to avoid Windows IPv6 stall."""
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    native_base = base_url[:-3] if base_url.endswith("/v1") else base_url
    return native_base.replace("://localhost", "://127.0.0.1", 1)


def fetch_ollama_embedding(
    text: str,
    model_name: Optional[str] = None,
    timeout: float = 8.0,
) -> Optional[np.ndarray]:
    """Compute a normalized dense embedding vector for a query via local Ollama (cached)."""
    if os.getenv("TOS_DISABLE_OLLAMA", "0") == "1":
        return None
    embed_model = (model_name or os.getenv("TOS_EMBED_MODEL", "")).strip()
    if not embed_model:
        return None

    native_base = _get_ollama_native_base()
    prompt = _format_embed_text(text, embed_model, is_query=True)
    cache_key = (native_base, embed_model, prompt[:512])
    cached = _QUERY_EMB_CACHE.get(cache_key)
    if cached is not None:
        return cached

    vec: Optional[np.ndarray] = None
    try:
        from app.core.scheduler import PRIORITY_USER_CHAT, get_ollama_scheduler

        with get_ollama_scheduler().acquire_sync(priority=PRIORITY_USER_CHAT, label=f"embed:{embed_model}"):
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(
                    f"{native_base}/api/embed",
                    json={"model": embed_model, "input": prompt, "keep_alive": "30m"},
                )
                if resp.status_code == 200:
                    embs = resp.json().get("embeddings")
                    if isinstance(embs, list) and embs and isinstance(embs[0], list):
                        vec = np.asarray(embs[0], dtype=np.float32)
                elif resp.status_code == 404:
                    resp2 = client.post(
                        f"{native_base}/api/embeddings",
                        json={"model": embed_model, "prompt": prompt, "keep_alive": "30m"},
                    )
                    if resp2.status_code == 200:
                        emb = resp2.json().get("embedding")
                        if isinstance(emb, list) and emb:
                            vec = np.asarray(emb, dtype=np.float32)
    except Exception as exc:
        log_event(_LOGGER, logging.WARNING, "ollama_embed_query_failed", error=exc)
        return None

    if vec is None or vec.size == 0:
        return None
    norm = float(np.linalg.norm(vec))
    arr = (vec / norm) if norm > 0.0 else vec
    if len(_QUERY_EMB_CACHE) >= 128:
        _QUERY_EMB_CACHE.clear()
    _QUERY_EMB_CACHE[cache_key] = arr
    return arr


def fetch_ollama_embeddings_batch(
    texts: Sequence[str],
    model_name: Optional[str] = None,
    timeout: float = 30.0,
) -> Optional[List[np.ndarray]]:
    """Compute normalized dense embeddings for a batch of passages via Ollama /api/embed."""
    if os.getenv("TOS_DISABLE_OLLAMA", "0") == "1":
        return None
    embed_model = (model_name or os.getenv("TOS_EMBED_MODEL", "")).strip()
    if not embed_model or not texts:
        return None

    native_base = _get_ollama_native_base()
    formatted = [_format_embed_text(t, embed_model, is_query=False) for t in texts]

    try:
        from app.core.scheduler import PRIORITY_SUBAGENT, get_ollama_scheduler

        with get_ollama_scheduler().acquire_sync(priority=PRIORITY_SUBAGENT, label=f"embed_batch:{embed_model}"):
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(
                    f"{native_base}/api/embed",
                    json={"model": embed_model, "input": formatted, "keep_alive": "30m"},
                )
                if resp.status_code == 200:
                    raw_embs = resp.json().get("embeddings")
                    if isinstance(raw_embs, list) and len(raw_embs) == len(formatted):
                        out: List[np.ndarray] = []
                        for row in raw_embs:
                            arr = np.asarray(row, dtype=np.float32)
                            norm = float(np.linalg.norm(arr))
                            out.append((arr / norm) if norm > 0.0 else arr)
                        return out
                elif resp.status_code == 404:
                    out_fb: List[np.ndarray] = []
                    for item in formatted:
                        r2 = client.post(
                            f"{native_base}/api/embeddings",
                            json={"model": embed_model, "prompt": item, "keep_alive": "30m"},
                        )
                        if r2.status_code != 200:
                            return None
                        emb = r2.json().get("embedding")
                        if not isinstance(emb, list) or not emb:
                            return None
                        arr = np.asarray(emb, dtype=np.float32)
                        norm = float(np.linalg.norm(arr))
                        out_fb.append((arr / norm) if norm > 0.0 else arr)
                    return out_fb
    except Exception as exc:
        log_event(_LOGGER, logging.WARNING, "ollama_embed_batch_failed", error=exc)
        return None
    return None


def sync_chunk_embeddings(
    conn: sqlite3.Connection,
    model_name: Optional[str] = None,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Pre-compute and persist Ollama dense embeddings in `chunk_embeddings` for any chunks
    missing a vector under the active `TOS_EMBED_MODEL`. Safe no-op when Ollama is disabled
    or `TOS_EMBED_MODEL` is unset.
    """
    ensure_embeddings_table(conn)
    conn.execute(
        "DELETE FROM chunk_embeddings WHERE chunk_id NOT IN (SELECT chunk_id FROM book_chunks)"
    )

    embed_model = (model_name or os.getenv("TOS_EMBED_MODEL", "")).strip()
    if not embed_model or os.getenv("TOS_DISABLE_OLLAMA", "0") == "1":
        existing = conn.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0]
        return {
            "enabled": False,
            "model": embed_model,
            "newly_embedded": 0,
            "total_embedded": int(existing),
        }

    missing_rows = conn.execute(
        """
        SELECT c.chunk_id, c.book_title, c.section_title, c.content
        FROM book_chunks c
        LEFT JOIN chunk_embeddings e
          ON e.chunk_id = c.chunk_id AND e.model_name = ?
        WHERE e.chunk_id IS NULL
        ORDER BY c.chunk_id ASC
        """,
        (embed_model,),
    ).fetchall()

    newly_embedded = 0
    for start in range(0, len(missing_rows), max(1, batch_size)):
        batch = missing_rows[start : start + batch_size]
        passages = [
            f"{row['book_title']} | {row['section_title']}\n{str(row['content'] or '')[:1400]}"
            for row in batch
        ]
        vecs = fetch_ollama_embeddings_batch(passages, model_name=embed_model)
        if not vecs or len(vecs) != len(batch):
            break
        for row, vec in zip(batch, vecs):
            conn.execute(
                """
                INSERT OR REPLACE INTO chunk_embeddings (chunk_id, model_name, dim, vector_blob)
                VALUES (?, ?, ?, ?)
                """,
                (int(row["chunk_id"]), embed_model, int(vec.shape[0]), pack_vector(vec)),
            )
            newly_embedded += 1
        conn.commit()

    total_for_model = conn.execute(
        "SELECT COUNT(*) FROM chunk_embeddings WHERE model_name = ?",
        (embed_model,),
    ).fetchone()[0]
    return {
        "enabled": True,
        "model": embed_model,
        "newly_embedded": newly_embedded,
        "total_embedded": int(total_for_model),
    }


def reciprocal_rank_fusion(
    bm25_ids: Sequence[int],
    dense_ids: Sequence[int],
    k: int = 60,
    w_bm25: float = 0.62,
    w_dense: float = 0.38,
) -> Dict[int, float]:
    """
    Compute weighted Reciprocal Rank Fusion scores across lexical BM25 and dense lists.
    Normalized relative to theoretical rank-1 max score so output lies in [0.0, 1.0].
    """
    scores: Dict[int, float] = {}
    for rank, cid in enumerate(bm25_ids, start=1):
        scores[cid] = scores.get(cid, 0.0) + w_bm25 / (k + rank)
    for rank, cid in enumerate(dense_ids, start=1):
        scores[cid] = scores.get(cid, 0.0) + w_dense / (k + rank)

    max_possible = (w_bm25 + w_dense) / (k + 1)
    if max_possible > 0:
        for cid in list(scores.keys()):
            scores[cid] = min(1.0, scores[cid] / max_possible)
    return scores


def _build_emb_matrix(
    conn: sqlite3.Connection,
    chunk_ids: List[int],
    embed_model: str,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load precomputed `chunk_embeddings` into an L2-normalized float32 matrix aligned to `chunk_ids`."""
    if not embed_model or not chunk_ids:
        return None, None
    try:
        emb_rows = conn.execute(
            "SELECT chunk_id, dim, vector_blob FROM chunk_embeddings WHERE model_name = ?",
            (embed_model,),
        ).fetchall()
    except sqlite3.OperationalError:
        return None, None
    if not emb_rows:
        return None, None

    cid_to_idx = {cid: idx for idx, cid in enumerate(chunk_ids)}
    dim = int(emb_rows[0]["dim"])
    if dim <= 0:
        return None, None
    mat = np.zeros((len(chunk_ids), dim), dtype=np.float32)
    mask = np.zeros(len(chunk_ids), dtype=bool)
    for er in emb_rows:
        idx = cid_to_idx.get(int(er["chunk_id"]))
        if idx is None or int(er["dim"]) != dim:
            continue
        vec = unpack_vector(er["vector_blob"])
        if vec.shape[0] == dim:
            mat[idx] = vec
            mask[idx] = True
    if not np.any(mask):
        return None, None
    return mat, mask


def _ensure_hybrid_index(conn: sqlite3.Connection, db_key: str) -> None:
    """
    Build or reload (from RAM or sibling disk `.hybrid_cache.npz` + `.hybrid_cache.json`)
    the CSR dual-granularity TF-IDF index plus precomputed neural embedding matrix.
    """
    stats = conn.execute(
        "SELECT COUNT(*) AS cnt, COALESCE(MAX(chunk_id), 0) AS max_id FROM book_chunks"
    ).fetchone()
    total_chunks = int(stats["cnt"]) if stats else 0
    max_id = int(stats["max_id"]) if stats else 0
    embed_model = os.getenv("TOS_EMBED_MODEL", "").strip()
    emb_count = 0
    if embed_model:
        try:
            emb_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM chunk_embeddings WHERE model_name = ?",
                    (embed_model,),
                ).fetchone()[0]
            )
        except sqlite3.OperationalError:
            emb_count = 0

    sig = (str(Path(db_key).resolve()), total_chunks, max_id, embed_model, emb_count)
    if _HYBRID_INDEX_CACHE["signature"] == sig:
        return

    cache_path = get_hybrid_cache_path(db_key)
    meta_path = get_hybrid_meta_path(db_key)
    if total_chunks > 0 and cache_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            raw_sig = meta.get("signature")
            if isinstance(raw_sig, list) and tuple(raw_sig) == sig:
                with np.load(cache_path, allow_pickle=False) as npz:
                    word_mat = csr_matrix(
                        (npz["word_data"], npz["word_indices"], npz["word_indptr"]),
                        shape=tuple(meta["word_shape"]),
                    )
                    char_mat = csr_matrix(
                        (npz["char_data"], npz["char_indices"], npz["char_indptr"]),
                        shape=tuple(meta["char_shape"]),
                    )
                    word_vec = _SerializedTfidfQueryEncoder(
                        vocabulary={str(k): int(v) for k, v in meta["word_vocab"].items()},
                        idf=npz["word_idf"],
                        analyzer="word",
                        ngram_range=(1, 2),
                    )
                    char_vec = _SerializedTfidfQueryEncoder(
                        vocabulary={str(k): int(v) for k, v in meta["char_vocab"].items()},
                        idf=npz["char_idf"],
                        analyzer="char_wb",
                        ngram_range=(3, 4),
                    )
                    emb_mat = np.array(npz["emb_mat"], copy=True) if meta.get("has_emb") and "emb_mat" in npz.files else None
                    has_emb_mask = (
                        np.array(npz["has_emb_mask"], copy=True)
                        if meta.get("has_emb") and "has_emb_mask" in npz.files
                        else None
                    )
                _HYBRID_INDEX_CACHE.update(
                    {
                        "signature": sig,
                        "chunk_ids": [int(x) for x in meta["chunk_ids"]],
                        "file_names": [str(x) for x in meta["file_names"]],
                        "book_titles": [str(x) for x in meta["book_titles"]],
                        "section_norms": [str(x) for x in meta["section_norms"]],
                        "word_vec": word_vec,
                        "char_vec": char_vec,
                        "word_mat": word_mat,
                        "char_mat": char_mat,
                        "emb_mat": emb_mat,
                        "has_emb_mask": has_emb_mask,
                    }
                )
                return
        except Exception as exc:
            log_event(_LOGGER, logging.WARNING, "hybrid_cache_load_failed", path=str(cache_path), error=exc)

    rows = conn.execute(
        "SELECT chunk_id, file_name, book_title, section_title, norm_content FROM book_chunks ORDER BY chunk_id ASC"
    ).fetchall()
    if not rows:
        empty_state = {
            "signature": sig,
            "chunk_ids": [],
            "file_names": [],
            "book_titles": [],
            "section_norms": [],
            "word_vec": None,
            "char_vec": None,
            "word_mat": None,
            "char_mat": None,
            "emb_mat": None,
            "has_emb_mask": None,
        }
        _HYBRID_INDEX_CACHE.update(empty_state)
        return

    chunk_ids: List[int] = []
    file_names: List[str] = []
    book_titles: List[str] = []
    section_norms: List[str] = []
    docs: List[str] = []

    for r in rows:
        chunk_ids.append(int(r["chunk_id"]))
        file_names.append(str(r["file_name"] or "").lower())
        book_titles.append(_strip_accents_local(str(r["book_title"] or "")))
        sec_n = _strip_accents_local(str(r["section_title"] or ""))
        section_norms.append(sec_n)
        docs.append(f"{sec_n} {sec_n} {r['norm_content']}")

    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[a-z0-9]{2,}\b",
        sublinear_tf=True,
        dtype=np.float32,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 4),
        sublinear_tf=True,
        min_df=1 if len(docs) < 20 else 2,
        dtype=np.float32,
    )
    word_mat = sklearn_l2_normalize(word_vec.fit_transform(docs), norm="l2", copy=False)
    char_mat = sklearn_l2_normalize(char_vec.fit_transform(docs), norm="l2", copy=False)
    emb_mat, has_emb_mask = _build_emb_matrix(conn, chunk_ids, embed_model)

    state = {
        "signature": sig,
        "chunk_ids": chunk_ids,
        "file_names": file_names,
        "book_titles": book_titles,
        "section_norms": section_norms,
        "word_vec": word_vec,
        "char_vec": char_vec,
        "word_mat": word_mat,
        "char_mat": char_mat,
        "emb_mat": emb_mat,
        "has_emb_mask": has_emb_mask,
    }
    _HYBRID_INDEX_CACHE.update(state)

    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        w_csr = word_mat.tocsr()
        c_csr = char_mat.tocsr()
        arrays_payload: Dict[str, Any] = {
            "word_data": w_csr.data,
            "word_indices": w_csr.indices,
            "word_indptr": w_csr.indptr,
            "word_idf": np.asarray(word_vec.idf_, dtype=np.float32),
            "char_data": c_csr.data,
            "char_indices": c_csr.indices,
            "char_indptr": c_csr.indptr,
            "char_idf": np.asarray(char_vec.idf_, dtype=np.float32),
        }
        has_emb = emb_mat is not None and has_emb_mask is not None
        if has_emb:
            arrays_payload["emb_mat"] = emb_mat
            arrays_payload["has_emb_mask"] = has_emb_mask

        tmp_npz = cache_path.with_name(cache_path.stem + ".tmp.npz")
        with tmp_npz.open("wb") as fh:
            np.savez(fh, **arrays_payload)
        os.replace(tmp_npz, cache_path)

        meta_payload = {
            "signature": list(sig),
            "chunk_ids": chunk_ids,
            "file_names": file_names,
            "book_titles": book_titles,
            "section_norms": section_norms,
            "word_shape": list(w_csr.shape),
            "char_shape": list(c_csr.shape),
            "word_vocab": {str(k): int(v) for k, v in word_vec.vocabulary_.items()},
            "char_vocab": {str(k): int(v) for k, v in char_vec.vocabulary_.items()},
            "has_emb": has_emb,
        }
        tmp_meta = meta_path.with_name(meta_path.stem + ".tmp.json")
        tmp_meta.write_text(json.dumps(meta_payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_meta, meta_path)

        legacy_pkl = Path(db_key).with_suffix(".hybrid_cache.pkl")
        if legacy_pkl.exists():
            legacy_pkl.unlink(missing_ok=True)
    except Exception as exc:
        log_event(_LOGGER, logging.WARNING, "hybrid_cache_save_failed", path=str(cache_path), error=exc)


def search_hybrid_chunk_ids(
    conn: sqlite3.Connection,
    db_key: str,
    query_expanded: str,
    book_filter: str = "",
    chapter_num: Optional[int] = None,
    top_k: int = 40,
) -> List[Tuple[int, float]]:
    """
    Search `book_chunks` densely via cached TF-IDF sparse vectors blended with precomputed
    Ollama neural embeddings (`TOS_EMBED_MODEL`, matrix-vector dot in < 1 ms) while strictly
    enforcing Chapter Lock and Book Filter. Returns (chunk_id, similarity_score) descending.
    """
    _ensure_hybrid_index(conn, db_key)
    chunk_ids: List[int] = _HYBRID_INDEX_CACHE["chunk_ids"]
    if not chunk_ids or _HYBRID_INDEX_CACHE["word_vec"] is None:
        return []

    q_norm = _strip_accents_local(query_expanded)
    if not q_norm.strip():
        return []

    q_w = _HYBRID_INDEX_CACHE["word_vec"].transform([q_norm])
    q_c = _HYBRID_INDEX_CACHE["char_vec"].transform([q_norm])
    s_w = _HYBRID_INDEX_CACHE["word_mat"].dot(q_w.T).toarray().ravel()
    s_c = _HYBRID_INDEX_CACHE["char_mat"].dot(q_c.T).toarray().ravel()
    sims_tfidf = 0.60 * s_w + 0.40 * s_c
    sims = sims_tfidf

    emb_mat = _HYBRID_INDEX_CACHE.get("emb_mat")
    has_emb_mask = _HYBRID_INDEX_CACHE.get("has_emb_mask")
    if (
        emb_mat is not None
        and has_emb_mask is not None
        and os.getenv("TOS_EMBED_MODEL", "").strip()
        and os.getenv("TOS_DISABLE_OLLAMA", "0") != "1"
    ):
        q_emb = fetch_ollama_embedding(query_expanded)
        if q_emb is not None and q_emb.shape[0] == emb_mat.shape[1]:
            cos_e = np.clip(emb_mat @ q_emb, 0.0, 1.0)
            n_emb = int(np.count_nonzero(has_emb_mask))
            if n_emb >= 20:
                floor = max(0.65, float(np.percentile(cos_e[has_emb_mask], 90)))
            else:
                floor = 0.55
            denom = max(0.18, 0.92 - floor)
            neural_cal = np.clip((cos_e - floor) / denom, 0.0, 1.0)
            sims = np.where(has_emb_mask, 0.52 * sims_tfidf + 0.48 * neural_cal, sims_tfidf)

    bf = _strip_accents_local(book_filter) if book_filter else ""
    chap_pat = (
        re.compile(rf"\b(?:chuong|chapter)\s+{int(chapter_num)}\b")
        if chapter_num is not None
        else None
    )

    file_names: List[str] = _HYBRID_INDEX_CACHE["file_names"]
    book_titles: List[str] = _HYBRID_INDEX_CACHE["book_titles"]
    section_norms: List[str] = _HYBRID_INDEX_CACHE["section_norms"]

    if bf or chap_pat is not None:
        mask = np.ones(len(chunk_ids), dtype=bool)
        if bf:
            for i in range(len(chunk_ids)):
                if bf not in file_names[i] and bf not in book_titles[i]:
                    mask[i] = False
        if chap_pat is not None:
            for i in range(len(chunk_ids)):
                if mask[i] and not chap_pat.search(section_norms[i]):
                    mask[i] = False
        sims = np.where(mask, sims, 0.0)

    n_avail = int(np.count_nonzero(sims > 0.05))
    if n_avail == 0:
        return []
    k = min(top_k, n_avail)
    top_idx = np.argpartition(sims, -k)[-k:]
    top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
    return [(chunk_ids[int(i)], round(float(sims[int(i)]), 4)) for i in top_idx if sims[int(i)] > 0.05]
