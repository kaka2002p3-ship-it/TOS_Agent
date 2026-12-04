"""
Thread-safe SQLite WAL + FTS5 Manager for Linger Memory subsystems:
  - wiki_pages + wiki_fts (with INSERT/UPDATE/DELETE triggers)
  - behavioral_rules
  - interaction_logs
  - background_tasks
  - approval_tickets
Automatically respects `TOS_DATA_DIR` for isolated unit/API testing.
"""

from __future__ import annotations

import atexit
import json
import logging
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.logging_utils import get_logger, log_event
from app.security import mask_sensitive_data
from app.sleep.sandbox import get_data_dir

_LOGGER = get_logger("memory.db")
_SCHEMA_PATH = Path(__file__).resolve().parent / "schema_v2.sql"

_LOCK = threading.RLock()
_CONN_POOL: Dict[str, sqlite3.Connection] = {}
_INITIALIZED_DBS: set[str] = set()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_linger_db_path() -> Path:
    """Return active SQLite path for Linger memory tables (respects TOS_DATA_DIR)."""
    data_dir = get_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir / "linger_memory.db"


def close_linger_connections() -> None:
    """Close all pooled SQLite connections cleanly (critical for Windows temp cleanup)."""
    with _LOCK:
        for conn in _CONN_POOL.values():
            try:
                conn.close()
            except Exception as exc:
                log_event(_LOGGER, logging.WARNING, "linger_conn_close_failed", error=exc)
        _CONN_POOL.clear()
        _INITIALIZED_DBS.clear()


atexit.register(close_linger_connections)


def _get_connection() -> sqlite3.Connection:
    db_path = get_linger_db_path()
    db_key = str(db_path.resolve())
    with _LOCK:
        conn = _CONN_POOL.get(db_key)
        if conn is None:
            conn = sqlite3.connect(db_key, timeout=5.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA foreign_keys=ON")
            _CONN_POOL[db_key] = conn
        if db_key not in _INITIALIZED_DBS:
            schema_sql = _SCHEMA_PATH.read_text(encoding="utf-8")
            conn.executescript(schema_sql)
            conn.commit()
            _INITIALIZED_DBS.add(db_key)
        return conn


def init_linger_db() -> Path:
    """Run idempotent schema_v2.sql migration and return the active database Path."""
    with _LOCK:
        _get_connection()
    return get_linger_db_path()


def _build_safe_fts_query(raw_query: str) -> str:
    tokens = [tok for tok in re.findall(r"[0-9A-Za-zÀ-ỹ]+", str(raw_query or "")) if len(tok) >= 2]
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens[:10])


def _extract_wiki_links(content_md: str) -> List[str]:
    found = re.findall(r"\[\[([a-zA-Z0-9_\-À-ỹ\s]+?)\]\]", str(content_md or ""))
    seen: set[str] = set()
    ordered: List[str] = []
    for raw in found:
        slug = re.sub(r"[^a-z0-9\-]+", "-", raw.strip().lower()).strip("-")
        if slug and slug not in seen:
            seen.add(slug)
            ordered.append(slug)
    return ordered


def upsert_wiki_page(
    slug: str,
    title: str,
    content_md: str,
    category: str = "general",
    links: Optional[List[str]] = None,
    source_refs: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Create or update a wiki page and auto-sync FTS5 via SQLite triggers."""
    clean_slug = re.sub(r"[^a-z0-9\-_]+", "-", str(slug or "").strip().lower()).strip("-_") or "untitled"
    safe_title = mask_sensitive_data(str(title or clean_slug).strip())[:240]
    safe_content = mask_sensitive_data(str(content_md or "").strip())
    merged_links = list(dict.fromkeys([*(links or []), *_extract_wiki_links(safe_content)]))
    refs = list(source_refs or [])
    now = _utc_now_iso()

    with _LOCK:
        conn = _get_connection()
        existing = conn.execute("SELECT id, created_at FROM wiki_pages WHERE slug = ?", (clean_slug,)).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE wiki_pages
                SET title = ?, category = ?, content_md = ?, links_json = ?, source_refs_json = ?, updated_at = ?
                WHERE slug = ?
                """,
                (
                    safe_title,
                    str(category or "general").strip()[:64],
                    safe_content,
                    json.dumps(merged_links, ensure_ascii=False),
                    json.dumps(refs, ensure_ascii=False),
                    now,
                    clean_slug,
                ),
            )
            created_at = existing["created_at"]
        else:
            created_at = now
            conn.execute(
                """
                INSERT INTO wiki_pages(slug, title, category, content_md, links_json, source_refs_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_slug,
                    safe_title,
                    str(category or "general").strip()[:64],
                    safe_content,
                    json.dumps(merged_links, ensure_ascii=False),
                    json.dumps(refs, ensure_ascii=False),
                    created_at,
                    now,
                ),
            )
        conn.commit()
    return {
        "slug": clean_slug,
        "title": safe_title,
        "category": category,
        "content_md": safe_content,
        "links": merged_links,
        "source_refs": refs,
        "created_at": created_at,
        "updated_at": now,
    }


def _row_to_wiki_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": int(row["id"]),
        "slug": str(row["slug"]),
        "title": str(row["title"]),
        "category": str(row["category"]),
        "content_md": str(row["content_md"]),
        "links": json.loads(row["links_json"] or "[]"),
        "source_refs": json.loads(row["source_refs_json"] or "[]"),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


def get_wiki_page(slug: str) -> Optional[Dict[str, Any]]:
    """Retrieve a single wiki page by slug."""
    with _LOCK:
        conn = _get_connection()
        row = conn.execute("SELECT * FROM wiki_pages WHERE slug = ?", (slug.strip().lower(),)).fetchone()
    return _row_to_wiki_dict(row) if row else None


def list_wiki_pages(limit: int = 20, category: Optional[str] = None) -> List[Dict[str, Any]]:
    """List recent wiki pages ordered by updated_at descending."""
    lim = max(1, min(100, int(limit)))
    with _LOCK:
        conn = _get_connection()
        if category:
            rows = conn.execute(
                "SELECT * FROM wiki_pages WHERE category = ? ORDER BY updated_at DESC LIMIT ?",
                (category.strip(), lim),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM wiki_pages ORDER BY updated_at DESC LIMIT ?",
                (lim,),
            ).fetchall()
    return [_row_to_wiki_dict(r) for r in rows]


def search_wiki_fts(query: str, limit: int = 6) -> List[Dict[str, Any]]:
    """Search wiki_pages using SQLite FTS5 BM25 ranking with safe fallback."""
    fts_expr = _build_safe_fts_query(query)
    if not fts_expr:
        return []
    lim = max(1, min(30, int(limit)))
    with _LOCK:
        conn = _get_connection()
        try:
            rows = conn.execute(
                """
                SELECT w.*, bm25(wiki_fts) AS rank
                FROM wiki_fts f
                JOIN wiki_pages w ON w.id = f.rowid
                WHERE wiki_fts MATCH ?
                ORDER BY rank ASC, w.updated_at DESC
                LIMIT ?
                """,
                (fts_expr, lim),
            ).fetchall()
            return [_row_to_wiki_dict(r) for r in rows]
        except sqlite3.OperationalError as exc:
            log_event(_LOGGER, logging.WARNING, "wiki_fts_query_fallback", query=query, error=exc)
            like_pat = f"%{str(query or '').strip()[:60]}%"
            rows = conn.execute(
                "SELECT * FROM wiki_pages WHERE title LIKE ? OR content_md LIKE ? ORDER BY updated_at DESC LIMIT ?",
                (like_pat, like_pat, lim),
            ).fetchall()
            return [_row_to_wiki_dict(r) for r in rows]


def log_interaction_event(
    event_type: str,
    topic_key: str,
    summary: str,
    user_reaction: str = "neutral",
    conversation_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Persist an interaction event (with PII masking) for DreamingEngine learning."""
    allowed = {"accepted", "rejected", "ignored", "expedited", "neutral"}
    reaction = user_reaction.strip().lower() if user_reaction else "neutral"
    if reaction not in allowed:
        reaction = "neutral"

    clean_topic = re.sub(r"[^a-zA-Z0-9_\-\.:]+", "_", str(topic_key or "general").strip()).strip("_") or "general"
    safe_summary = mask_sensitive_data(str(summary or "").strip())[:800]
    now = _utc_now_iso()

    with _LOCK:
        conn = _get_connection()
        cur = conn.execute(
            """
            INSERT INTO interaction_logs(conversation_id, event_type, topic_key, summary, user_reaction, metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                conversation_id,
                str(event_type or "notice").strip()[:64],
                clean_topic[:80],
                safe_summary,
                reaction,
                json.dumps(metadata or {}, ensure_ascii=False),
                now,
            ),
        )
        conn.commit()
        row_id = int(cur.lastrowid or 0)
    return {
        "id": row_id,
        "conversation_id": conversation_id,
        "event_type": event_type,
        "topic_key": clean_topic,
        "summary": safe_summary,
        "user_reaction": reaction,
        "created_at": now,
    }


def list_recent_interactions(limit: int = 100) -> List[Dict[str, Any]]:
    """Return recent interaction_logs newest-first."""
    lim = max(1, min(500, int(limit)))
    with _LOCK:
        conn = _get_connection()
        rows = conn.execute(
            "SELECT * FROM interaction_logs ORDER BY id DESC LIMIT ?",
            (lim,),
        ).fetchall()
    return [
        {
            "id": int(r["id"]),
            "conversation_id": r["conversation_id"],
            "event_type": str(r["event_type"]),
            "topic_key": str(r["topic_key"]),
            "summary": str(r["summary"]),
            "user_reaction": str(r["user_reaction"]),
            "metadata": json.loads(r["metadata_json"] or "{}"),
            "created_at": str(r["created_at"]),
        }
        for r in rows
    ]


def upsert_behavioral_rule(
    rule_key: str,
    rule_text: str,
    source_type: str,
    confidence: float = 0.8,
    active: bool = True,
) -> Dict[str, Any]:
    """Insert or update a learned behavioral rule."""
    clean_key = re.sub(r"[^a-zA-Z0-9_\-\.:]+", "_", str(rule_key or "rule").strip()).strip("_")[:100]
    safe_text = mask_sensitive_data(str(rule_text or "").strip())[:400]
    src = source_type if source_type in {"implicit_pushback", "implicit_expedite", "direct"} else "direct"
    conf = max(0.1, min(1.0, float(confidence)))
    now = _utc_now_iso()

    with _LOCK:
        conn = _get_connection()
        existing = conn.execute(
            "SELECT id, hit_count, created_at FROM behavioral_rules WHERE rule_key = ?",
            (clean_key,),
        ).fetchone()
        if existing:
            hits = int(existing["hit_count"]) + 1
            created_at = str(existing["created_at"])
            conn.execute(
                """
                UPDATE behavioral_rules
                SET rule_text = ?, source_type = ?, confidence = ?, active = ?, hit_count = ?, updated_at = ?
                WHERE rule_key = ?
                """,
                (safe_text, src, conf, 1 if active else 0, hits, now, clean_key),
            )
        else:
            hits = 1
            created_at = now
            conn.execute(
                """
                INSERT INTO behavioral_rules(rule_key, rule_text, source_type, confidence, active, hit_count, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (clean_key, safe_text, src, conf, 1 if active else 0, hits, created_at, now),
            )
        conn.commit()
    return {
        "rule_key": clean_key,
        "rule_text": safe_text,
        "source_type": src,
        "confidence": conf,
        "active": bool(active),
        "hit_count": hits,
        "created_at": created_at,
        "updated_at": now,
    }


def list_behavioral_rules(active_only: bool = True, limit: int = 20) -> List[Dict[str, Any]]:
    """List learned behavioral rules ordered by confidence and recency."""
    lim = max(1, min(100, int(limit)))
    with _LOCK:
        conn = _get_connection()
        if active_only:
            rows = conn.execute(
                "SELECT * FROM behavioral_rules WHERE active = 1 ORDER BY confidence DESC, updated_at DESC LIMIT ?",
                (lim,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM behavioral_rules ORDER BY active DESC, confidence DESC, updated_at DESC LIMIT ?",
                (lim,),
            ).fetchall()
    return [
        {
            "id": int(r["id"]),
            "rule_key": str(r["rule_key"]),
            "rule_text": str(r["rule_text"]),
            "source_type": str(r["source_type"]),
            "confidence": float(r["confidence"]),
            "active": bool(r["active"]),
            "hit_count": int(r["hit_count"]),
            "created_at": str(r["created_at"]),
            "updated_at": str(r["updated_at"]),
        }
        for r in rows
    ]


def upsert_background_task(
    task_id: str,
    plan_id: str,
    role: str,
    title: str,
    objective: str,
    priority: int = 1,
    status: str = "pending",
    payload: Optional[Dict[str, Any]] = None,
    result: Optional[Dict[str, Any]] = None,
    error_text: Optional[str] = None,
) -> Dict[str, Any]:
    """Insert or update a delegated background task row."""
    now = _utc_now_iso()
    safe_error = mask_sensitive_data(error_text)[:500] if error_text else None
    with _LOCK:
        conn = _get_connection()
        existing = conn.execute("SELECT created_at FROM background_tasks WHERE task_id = ?", (task_id,)).fetchone()
        created_at = str(existing["created_at"]) if existing else now
        if existing:
            conn.execute(
                """
                UPDATE background_tasks
                SET plan_id = ?, role = ?, title = ?, objective = ?, priority = ?, status = ?,
                    payload_json = ?, result_json = ?, error_text = ?, updated_at = ?
                WHERE task_id = ?
                """,
                (
                    plan_id,
                    role,
                    mask_sensitive_data(title)[:240],
                    mask_sensitive_data(objective)[:1200],
                    int(priority),
                    status,
                    json.dumps(payload or {}, ensure_ascii=False),
                    json.dumps(result, ensure_ascii=False) if result is not None else None,
                    safe_error,
                    now,
                    task_id,
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO background_tasks(task_id, plan_id, role, title, objective, priority, status, payload_json, result_json, error_text, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    plan_id,
                    role,
                    mask_sensitive_data(title)[:240],
                    mask_sensitive_data(objective)[:1200],
                    int(priority),
                    status,
                    json.dumps(payload or {}, ensure_ascii=False),
                    json.dumps(result, ensure_ascii=False) if result is not None else None,
                    safe_error,
                    created_at,
                    now,
                ),
            )
        conn.commit()
    return {
        "task_id": task_id,
        "plan_id": plan_id,
        "role": role,
        "title": title,
        "status": status,
        "priority": priority,
        "updated_at": now,
    }


def list_background_tasks(status: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
    """List background tasks filtered optionally by status."""
    lim = max(1, min(200, int(limit)))
    with _LOCK:
        conn = _get_connection()
        if status:
            rows = conn.execute(
                "SELECT * FROM background_tasks WHERE status = ? ORDER BY priority ASC, updated_at DESC LIMIT ?",
                (status, lim),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM background_tasks ORDER BY priority ASC, updated_at DESC LIMIT ?",
                (lim,),
            ).fetchall()
    return [
        {
            "task_id": str(r["task_id"]),
            "plan_id": str(r["plan_id"]),
            "role": str(r["role"]),
            "title": str(r["title"]),
            "objective": str(r["objective"]),
            "priority": int(r["priority"]),
            "status": str(r["status"]),
            "payload": json.loads(r["payload_json"] or "{}"),
            "result": json.loads(r["result_json"]) if r["result_json"] else None,
            "error_text": r["error_text"],
            "created_at": str(r["created_at"]),
            "updated_at": str(r["updated_at"]),
        }
        for r in rows
    ]


def insert_approval_ticket(ticket_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Persist a new ApprovalTicket row."""
    now = ticket_dict.get("created_at") or _utc_now_iso()
    with _LOCK:
        conn = _get_connection()
        conn.execute(
            """
            INSERT INTO approval_tickets(ticket_id, action_type, summary, target_path, diff_preview, payload_json, status, created_at, resolved_at, reviewer_note)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticket_dict["ticket_id"],
                ticket_dict["action_type"],
                mask_sensitive_data(ticket_dict["summary"])[:500],
                ticket_dict.get("target_path"),
                ticket_dict.get("diff_preview"),
                json.dumps(ticket_dict.get("payload") or {}, ensure_ascii=False),
                ticket_dict.get("status", "pending"),
                now,
                ticket_dict.get("resolved_at"),
                ticket_dict.get("reviewer_note"),
            ),
        )
        conn.commit()
    return ticket_dict


def _row_to_ticket_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "ticket_id": str(row["ticket_id"]),
        "action_type": str(row["action_type"]),
        "summary": str(row["summary"]),
        "target_path": row["target_path"],
        "diff_preview": row["diff_preview"],
        "payload": json.loads(row["payload_json"] or "{}"),
        "status": str(row["status"]),
        "created_at": str(row["created_at"]),
        "resolved_at": row["resolved_at"],
        "reviewer_note": row["reviewer_note"],
    }


def get_approval_ticket_row(ticket_id: str) -> Optional[Dict[str, Any]]:
    """Fetch a single ApprovalTicket row by ID."""
    with _LOCK:
        conn = _get_connection()
        row = conn.execute("SELECT * FROM approval_tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
    return _row_to_ticket_dict(row) if row else None


def list_approval_tickets(status: Optional[str] = "pending", limit: int = 50) -> List[Dict[str, Any]]:
    """List approval tickets filtered by status (or all when status is None)."""
    lim = max(1, min(200, int(limit)))
    with _LOCK:
        conn = _get_connection()
        if status:
            rows = conn.execute(
                "SELECT * FROM approval_tickets WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                (status, lim),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM approval_tickets ORDER BY created_at DESC LIMIT ?",
                (lim,),
            ).fetchall()
    return [_row_to_ticket_dict(r) for r in rows]


def update_approval_ticket_status(
    ticket_id: str,
    status: str,
    reviewer_note: str = "",
) -> Optional[Dict[str, Any]]:
    """Resolve an ApprovalTicket status atomically."""
    now = _utc_now_iso()
    safe_note = mask_sensitive_data(str(reviewer_note or "").strip())[:400]
    with _LOCK:
        conn = _get_connection()
        cur = conn.execute(
            """
            UPDATE approval_tickets
            SET status = ?, resolved_at = ?, reviewer_note = ?
            WHERE ticket_id = ?
            """,
            (status, now, safe_note, ticket_id),
        )
        conn.commit()
        if cur.rowcount == 0:
            return None
        row = conn.execute("SELECT * FROM approval_tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
    return _row_to_ticket_dict(row) if row else None
