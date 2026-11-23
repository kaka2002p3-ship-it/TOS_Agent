"""
Hybrid Retrieval Engine for TOS Book RAG (BM25 FTS5 + Neural Ollama Embeddings + Dense RRF):
  - Fast offline TF-IDF Dual-Granularity Matrix (word 1-2 grams + char_wb 3-4 grams)
    using scikit-learn sparse CSR matrices cached both in RAM and on disk (.hybrid_cache.pkl)
    to eliminate cold-start rebuild overhead.
  - Real neural dense embeddings via local Ollama (`TOS_EMBED_MODEL`, e.g. `nomic-embed-text`),
    pre-computed into SQLite `chunk_embeddings` during indexing and loaded as a contiguous
    L2-normalized float32 matrix inside the hybrid index cache (< 1 ms per query).
  - Reciprocal Rank Fusion (RRF) combining lexical BM25 rank and semantic vector rank
    while strictly respecting Chapter Lock and Book Filter constraints.
"""

from __future__ import annotations

import os
import pickle
import re
import sqlite3
import struct
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as sklearn_l2_normalize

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
    """Return sibling disk cache file path for a given books_index.db path."""
    return Path(db_key).with_suffix(".hybrid_cache.pkl")


def invalidate_hybrid_cache(db_key: Optional[str] = None) -> None:
    """Reset in-memory hybrid index cache and optionally delete the on-disk cache file."""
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
        try:
            get_hybrid_cache_path(db_key).unlink(missing_ok=True)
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
    except Exception:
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
    except Exception:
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
    Build or reload (from RAM or sibling disk `.hybrid_cache.pkl`) the CSR dual-granularity
    TF-IDF index plus precomputed neural embedding matrix over `book_chunks`.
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
    if total_chunks > 0 and cache_path.exists():
        try:
            with cache_path.open("rb") as fh:
                cached = pickle.load(fh)
            if isinstance(cached, dict) and cached.get("signature") == sig:
                _HYBRID_INDEX_CACHE.update(cached)
                return
        except Exception:
            pass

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
        tmp_path = cache_path.with_suffix(".hybrid_cache.tmp")
        with tmp_path.open("wb") as fh:
            pickle.dump(state, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, cache_path)
    except Exception:
        pass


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
