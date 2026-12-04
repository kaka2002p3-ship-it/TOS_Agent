"""
Persistent SQLite Short-Term & Long-Term Memory Store for TOS Agent.
- session_memory: Retains up to 5 recent turns per device_name across server restarts
  (last_tool, last_book_title, last_book_topic, last_subject, last_date).
- long_term_memories: Persists permanent user profile facts, reminders/deadlines, and
  preferences across sessions with PII masking and <1ms SQLite WAL read/write.
"""

import atexit
import json
import logging
import os
import re
import sqlite3
import threading
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.logging_utils import get_logger, log_event
from app.security import mask_sensitive_data

_LOGGER = get_logger("session_store")

BASE_DIR = Path(__file__).resolve().parent.parent
MAX_SESSION_HISTORY = 5

_LOCK = threading.RLock()
_CONN_POOL: Dict[str, sqlite3.Connection] = {}
_MEM_CACHE: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
_LTM_CACHE: Dict[str, List[Dict[str, Any]]] = {}

_LTM_STOPWORDS = frozenset(
    {
        "toi", "ban", "nho", "gi", "ve", "da", "tung", "dan", "ghi", "chu",
        "la", "co", "khong", "hay", "cho", "biet", "xem", "danh", "sach",
        "cua", "duoc", "nhung", "giup", "nay", "kia", "do", "viec",
    }
)


def _strip_ltm_accents(text: str) -> str:
    replaced = str(text or "").replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFKD", replaced)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch)).lower().strip()


def get_session_db_path() -> Path:
    """Return active SQLite path for session & long-term memory (respects TOS_DATA_DIR)."""
    data_dir = Path(os.getenv("TOS_DATA_DIR", str(BASE_DIR / "data")))
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir / "session_memory.db"


def close_session_connections() -> None:
    """Close all pooled SQLite connections (safe cleanup for tests/shutdown)."""
    with _LOCK:
        for conn in _CONN_POOL.values():
            try:
                conn.close()
            except Exception as exc:
                log_event(_LOGGER, logging.WARNING, "session_conn_close_failed", error=exc)
        _CONN_POOL.clear()


atexit.register(close_session_connections)


def _get_connection() -> sqlite3.Connection:
    db_key = str(get_session_db_path())
    with _LOCK:
        conn = _CONN_POOL.get(db_key)
        if conn is not None:
            return conn
        conn = sqlite3.connect(db_key, timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS session_memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_name TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                query TEXT NOT NULL,
                mode TEXT NOT NULL,
                tool_used TEXT,
                args_json TEXT NOT NULL,
                result_json TEXT,
                reply TEXT NOT NULL,
                last_tool TEXT NOT NULL DEFAULT '',
                last_book_title TEXT NOT NULL DEFAULT '',
                last_book_topic TEXT NOT NULL DEFAULT '',
                last_subject TEXT NOT NULL DEFAULT '',
                last_date TEXT NOT NULL DEFAULT ''
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_session_device_id ON session_memory (device_name, id)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS long_term_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact_key TEXT NOT NULL DEFAULT '',
                fact_text TEXT NOT NULL,
                norm_text TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'general',
                device_name TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_conversations (
                conversation_id TEXT PRIMARY KEY,
                device_name TEXT NOT NULL DEFAULT 'Web_Chat',
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                message_count INTEGER NOT NULL DEFAULT 0,
                pinned INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(chat_conversations)").fetchall()}
        if "pinned" not in cols:
            conn.execute("ALTER TABLE chat_conversations ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chat_conv_updated ON chat_conversations (updated_at DESC)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                device_name TEXT NOT NULL DEFAULT 'Web_Chat',
                timestamp TEXT NOT NULL,
                query TEXT NOT NULL,
                reply TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT '',
                tool_used TEXT,
                latency_ms INTEGER NOT NULL DEFAULT 0,
                thinking TEXT NOT NULL DEFAULT ''
            )
            """
        )
        msg_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(chat_messages)").fetchall()}
        if "thinking" not in msg_cols:
            conn.execute("ALTER TABLE chat_messages ADD COLUMN thinking TEXT NOT NULL DEFAULT ''")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chat_msg_conv_id ON chat_messages (conversation_id, id ASC)"
        )
        _backfill_legacy_web_chat_if_empty(conn)
        conn.commit()
        _CONN_POOL[db_key] = conn
        return conn


def _row_to_turn(row: sqlite3.Row) -> Dict[str, Any]:
    try:
        args = json.loads(row["args_json"]) if row["args_json"] else {}
    except Exception:
        args = {}
    try:
        result = json.loads(row["result_json"]) if row["result_json"] else None
    except Exception:
        result = None
    return {
        "timestamp": row["timestamp"],
        "query": row["query"],
        "mode": row["mode"],
        "tool_used": row["tool_used"],
        "args": args,
        "result": result,
        "reply": row["reply"],
        "last_tool": row["last_tool"],
        "last_book_title": row["last_book_title"],
        "last_book_topic": row["last_book_topic"],
        "last_subject": row["last_subject"],
        "last_date": row["last_date"],
    }


def _row_to_ltm(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": int(row["id"]),
        "fact_key": row["fact_key"],
        "fact_text": row["fact_text"],
        "norm_text": row["norm_text"],
        "category": row["category"],
        "device_name": row["device_name"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _ensure_cache_loaded() -> Dict[str, List[Dict[str, Any]]]:
    db_key = str(get_session_db_path())
    with _LOCK:
        if db_key in _MEM_CACHE:
            return _MEM_CACHE[db_key]

        grouped: Dict[str, List[Dict[str, Any]]] = {}
        conn = _get_connection()
        rows = conn.execute("SELECT * FROM session_memory ORDER BY device_name ASC, id ASC").fetchall()
        for r in rows:
            grouped.setdefault(r["device_name"], []).append(_row_to_turn(r))
        _MEM_CACHE[db_key] = grouped
        return grouped


def _ensure_ltm_cache_loaded() -> List[Dict[str, Any]]:
    db_key = str(get_session_db_path())
    with _LOCK:
        if db_key in _LTM_CACHE:
            return _LTM_CACHE[db_key]

        conn = _get_connection()
        rows = conn.execute("SELECT * FROM long_term_memories ORDER BY id ASC").fetchall()
        items = [_row_to_ltm(r) for r in rows]
        _LTM_CACHE[db_key] = items
        return items


def append_session_turn(
    device_name: str,
    turn: Dict[str, Any],
    max_history: int = MAX_SESSION_HISTORY,
) -> None:
    """Persist a conversation turn for device_name and prune older turns beyond max_history."""
    with _LOCK:
        cache = _ensure_cache_loaded()
        turns = cache.setdefault(device_name, [])
        turns.append(dict(turn))
        if len(turns) > max_history:
            del turns[:-max_history]

        args_json = json.dumps(turn.get("args") or {}, ensure_ascii=False)
        result_val = turn.get("result")
        result_json = json.dumps(result_val, ensure_ascii=False) if isinstance(result_val, dict) else None

        conn = _get_connection()
        conn.execute(
            """
            INSERT INTO session_memory (
                device_name, timestamp, query, mode, tool_used,
                args_json, result_json, reply,
                last_tool, last_book_title, last_book_topic, last_subject, last_date
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                device_name,
                str(turn.get("timestamp") or ""),
                str(turn.get("query") or ""),
                str(turn.get("mode") or ""),
                turn.get("tool_used"),
                args_json,
                result_json,
                str(turn.get("reply") or ""),
                str(turn.get("last_tool") or turn.get("tool_used") or ""),
                str(turn.get("last_book_title") or ""),
                str(turn.get("last_book_topic") or ""),
                str(turn.get("last_subject") or ""),
                str(turn.get("last_date") or ""),
            ),
        )
        conn.execute(
            """
            DELETE FROM session_memory
            WHERE device_name = ?
              AND id NOT IN (
                  SELECT id FROM session_memory
                  WHERE device_name = ?
                  ORDER BY id DESC
                  LIMIT ?
              )
            """,
            (device_name, device_name, max(1, int(max_history))),
        )
        conn.commit()


def load_session_history(device_name: Optional[str] = None) -> Dict[str, List[Dict[str, Any]]]:
    """Load persisted session turns (either for one device_name or all devices)."""
    with _LOCK:
        cache = _ensure_cache_loaded()
        if device_name is not None:
            return {device_name: list(cache.get(device_name, []))}
        return {dev: list(turns) for dev, turns in cache.items()}


def clear_session_history(device_name: Optional[str] = None) -> None:
    """Delete persisted session turns for one device or all devices."""
    with _LOCK:
        db_key = str(get_session_db_path())
        cache = _MEM_CACHE.get(db_key)
        if cache is not None:
            if device_name is None:
                cache.clear()
            else:
                cache.pop(device_name, None)

        conn = _get_connection()
        if device_name is None:
            conn.execute("DELETE FROM session_memory")
        else:
            conn.execute("DELETE FROM session_memory WHERE device_name = ?", (device_name,))
        conn.commit()


def save_long_term_memory(
    fact_text: str,
    category: str = "general",
    fact_key: str = "",
    device_name: str = "",
) -> Dict[str, Any]:
    """Persist or update a permanent long-term user fact/note in SQLite with PII masking."""
    safe_fact = mask_sensitive_data(str(fact_text or "").strip())
    norm_text = _strip_ltm_accents(safe_fact)
    now_iso = datetime.now(timezone.utc).isoformat()
    clean_key = str(fact_key or "").strip()

    with _LOCK:
        items = _ensure_ltm_cache_loaded()
        conn = _get_connection()

        existing_idx: Optional[int] = None
        for idx, item in enumerate(items):
            if clean_key and item["fact_key"] == clean_key:
                existing_idx = idx
                break
            if not clean_key and item["norm_text"] == norm_text:
                existing_idx = idx
                break

        if existing_idx is not None:
            target = items[existing_idx]
            conn.execute(
                """
                UPDATE long_term_memories
                SET fact_text = ?, norm_text = ?, category = ?, device_name = ?, updated_at = ?
                WHERE id = ?
                """,
                (safe_fact, norm_text, category, device_name, now_iso, target["id"]),
            )
            conn.commit()
            updated = {
                **target,
                "fact_text": safe_fact,
                "norm_text": norm_text,
                "category": category,
                "device_name": device_name,
                "updated_at": now_iso,
            }
            items[existing_idx] = updated
            return dict(updated)

        cur = conn.execute(
            """
            INSERT INTO long_term_memories (
                fact_key, fact_text, norm_text, category, device_name, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (clean_key, safe_fact, norm_text, category, device_name, now_iso, now_iso),
        )
        conn.commit()
        created = {
            "id": int(cur.lastrowid),
            "fact_key": clean_key,
            "fact_text": safe_fact,
            "norm_text": norm_text,
            "category": category,
            "device_name": device_name,
            "created_at": now_iso,
            "updated_at": now_iso,
        }
        items.append(created)
        return dict(created)


def list_long_term_memories(limit: int = 50) -> List[Dict[str, Any]]:
    """Return persisted long-term memories (up to limit most recent entries)."""
    with _LOCK:
        items = _ensure_ltm_cache_loaded()
        if limit <= 0:
            return []
        return [dict(item) for item in items[-limit:]]


def search_long_term_memories(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """Search long-term memories by normalized token overlap (falls back to recent entries for broad queries)."""
    with _LOCK:
        items = _ensure_ltm_cache_loaded()
        if not items:
            return []

        norm_q = _strip_ltm_accents(query)
        raw_tokens = re.findall(r"[a-z0-9]+", norm_q)
        filter_tokens = [
            t for t in raw_tokens if (len(t) >= 2 or t.isdigit()) and t not in _LTM_STOPWORDS
        ]

        if not filter_tokens:
            return [dict(item) for item in items[-top_k:]]

        asks_name = "ten" in raw_tokens
        scored: List[tuple[int, int, Dict[str, Any]]] = []
        filter_set = set(filter_tokens)
        for item in items:
            item_tokens = set(re.findall(r"[a-z0-9]+", item["norm_text"]))
            overlap = len(filter_set & item_tokens)
            if asks_name and item["fact_key"] == "user_name":
                overlap += 3
            if overlap > 0:
                scored.append((overlap, item["id"], item))

        scored.sort(key=lambda pair: (pair[0], pair[1]), reverse=True)
        return [dict(pair[2]) for pair in scored[:top_k]]


def delete_long_term_memory(keyword: str = "all") -> int:
    """Delete all long-term memories or entries matching keyword; returns deleted row count."""
    raw_kw = str(keyword or "").strip()
    norm_kw = _strip_ltm_accents(raw_kw)

    with _LOCK:
        items = _ensure_ltm_cache_loaded()
        if not items:
            return 0

        conn = _get_connection()
        if raw_kw.lower() in {"all", "*", "tat ca"} or norm_kw in {"", "tat ca", "het", "toan bo"}:
            deleted_count = len(items)
            conn.execute("DELETE FROM long_term_memories")
            conn.commit()
            items.clear()
            return deleted_count

        cleaned_kw = re.sub(r"^(?:viec|ghi nho|nhac nho|noi dung)\s+", "", norm_kw).strip()
        kw_tokens = [t for t in re.findall(r"[a-z0-9]+", cleaned_kw) if len(t) >= 2 or t.isdigit()]

        to_delete_ids = []
        kept_items = []
        for item in items:
            norm_item = item["norm_text"]
            is_match = (cleaned_kw in norm_item) or (
                bool(kw_tokens) and all(tok in norm_item for tok in kw_tokens)
            )
            if is_match:
                to_delete_ids.append(item["id"])
            else:
                kept_items.append(item)

        if not to_delete_ids:
            return 0

        placeholders = ",".join("?" for _ in to_delete_ids)
        conn.execute(f"DELETE FROM long_term_memories WHERE id IN ({placeholders})", to_delete_ids)
        conn.commit()
        items[:] = kept_items
        return len(to_delete_ids)


def delete_long_term_memory_by_id(memory_id: int) -> bool:
    """Delete a single long-term memory record by primary key id."""
    with _LOCK:
        items = _ensure_ltm_cache_loaded()
        idx = next((i for i, item in enumerate(items) if int(item.get("id") or 0) == int(memory_id)), None)
        if idx is None:
            return False
        conn = _get_connection()
        conn.execute("DELETE FROM long_term_memories WHERE id = ?", (int(memory_id),))
        conn.commit()
        items.pop(idx)
        return True


def _derive_conversation_title(text: str, max_len: int = 64) -> str:
    """Create a clean compact title from the first user message."""
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return "Cuộc hội thoại mới"
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned.rfind(" ", int(max_len * 0.55), max_len - 2)
    if cut != -1:
        return cleaned[:cut].rstrip(",.;:- ") + "..."
    return cleaned[: max_len - 3].rstrip() + "..."


def _backfill_legacy_web_chat_if_empty(conn: sqlite3.Connection) -> None:
    """One-time migration: expose existing pre-history Web_Chat turns as the initial conversation."""
    existing_count = int(conn.execute("SELECT COUNT(*) FROM chat_conversations").fetchone()[0])
    if existing_count > 0:
        return
    rows = conn.execute(
        "SELECT timestamp, query, mode, tool_used, reply FROM session_memory "
        "WHERE device_name = 'Web_Chat' ORDER BY id ASC"
    ).fetchall()
    if not rows:
        return
    conv_id = "conv_web_legacy_1"
    first_ts = str(rows[0]["timestamp"] or datetime.now(timezone.utc).isoformat())
    last_ts = str(rows[-1]["timestamp"] or first_ts)
    title = _derive_conversation_title(str(rows[0]["query"] or ""))
    conn.execute(
        """
        INSERT OR IGNORE INTO chat_conversations (
            conversation_id, device_name, title, created_at, updated_at, message_count
        )
        VALUES (?, 'Web_Chat', ?, ?, ?, ?)
        """,
        (conv_id, title, first_ts, last_ts, len(rows)),
    )
    for r in rows:
        conn.execute(
            """
            INSERT INTO chat_messages (
                conversation_id, device_name, timestamp, query, reply, mode, tool_used, latency_ms
            )
            VALUES (?, 'Web_Chat', ?, ?, ?, ?, ?, 0)
            """,
            (
                conv_id,
                str(r["timestamp"] or last_ts),
                str(r["query"] or ""),
                str(r["reply"] or ""),
                str(r["mode"] or "consolidated_tool"),
                r["tool_used"],
            ),
        )


def create_conversation(
    device_name: str = "Web_Chat",
    title: str = "Cuộc hội thoại mới",
    conversation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a persistent chat conversation row (or return existing if conversation_id exists)."""
    conv_id = str(conversation_id or "").strip() or f"conv_{uuid.uuid4().hex[:12]}"
    clean_title = _derive_conversation_title(title, max_len=96) if str(title or "").strip() else "Cuộc hội thoại mới"
    now_iso = datetime.now(timezone.utc).isoformat()
    with _LOCK:
        conn = _get_connection()
        existing = conn.execute(
            "SELECT * FROM chat_conversations WHERE conversation_id = ?",
            (conv_id,),
        ).fetchone()
        if existing:
            return dict(existing)
        conn.execute(
            """
            INSERT INTO chat_conversations (
                conversation_id, device_name, title, created_at, updated_at, message_count
            )
            VALUES (?, ?, ?, ?, ?, 0)
            """,
            (conv_id, device_name, clean_title, now_iso, now_iso),
        )
        conn.commit()
        return {
            "conversation_id": conv_id,
            "device_name": device_name,
            "title": clean_title,
            "created_at": now_iso,
            "updated_at": now_iso,
            "message_count": 0,
        }


def append_chat_message(
    conversation_id: str,
    device_name: str,
    query: str,
    reply: str,
    mode: str,
    tool_used: Optional[str],
    latency_ms: int,
    timestamp: Optional[str] = None,
    thinking: Optional[str] = None,
) -> Dict[str, Any]:
    """Append a user+assistant turn into permanent chat history tables."""
    conv_id = str(conversation_id or "").strip()
    if not conv_id:
        raise ValueError("conversation_id must not be empty")
    now_iso = timestamp or datetime.now(timezone.utc).isoformat()
    safe_query = mask_sensitive_data(str(query or ""))
    safe_reply = mask_sensitive_data(str(reply or ""))
    safe_thinking = mask_sensitive_data(str(thinking or "").strip())
    auto_title = _derive_conversation_title(safe_query)

    with _LOCK:
        conn = _get_connection()
        conv = conn.execute(
            "SELECT * FROM chat_conversations WHERE conversation_id = ?",
            (conv_id,),
        ).fetchone()
        if conv is None:
            conn.execute(
                """
                INSERT INTO chat_conversations (
                    conversation_id, device_name, title, created_at, updated_at, message_count
                )
                VALUES (?, ?, ?, ?, ?, 0)
                """,
                (conv_id, device_name, auto_title, now_iso, now_iso),
            )
            current_title = auto_title
        else:
            current_title = str(conv["title"] or "")
            if not current_title or current_title == "Cuộc hội thoại mới":
                current_title = auto_title

        cur = conn.execute(
            """
            INSERT INTO chat_messages (
                conversation_id, device_name, timestamp, query, reply, mode, tool_used, latency_ms, thinking
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                conv_id,
                device_name,
                now_iso,
                safe_query,
                safe_reply,
                str(mode or ""),
                tool_used,
                max(0, int(latency_ms or 0)),
                safe_thinking,
            ),
        )
        conn.execute(
            """
            UPDATE chat_conversations
            SET title = ?, updated_at = ?, message_count = message_count + 1
            WHERE conversation_id = ?
            """,
            (current_title, now_iso, conv_id),
        )
        conn.commit()
        return {
            "id": int(cur.lastrowid),
            "conversation_id": conv_id,
            "device_name": device_name,
            "timestamp": now_iso,
            "query": safe_query,
            "reply": safe_reply,
            "thinking": safe_thinking or None,
            "mode": str(mode or ""),
            "tool_used": tool_used,
            "latency_ms": max(0, int(latency_ms or 0)),
        }


def list_conversations(
    device_name: Optional[str] = None,
    limit: int = 50,
    search: str = "",
) -> List[Dict[str, Any]]:
    """List saved chat conversations newest-first with preview text and optional accent-insensitive search."""
    norm_search = _strip_ltm_accents(search)
    capped_limit = max(1, min(int(limit or 50), 200))
    with _LOCK:
        conn = _get_connection()
        sql = """
            SELECT c.conversation_id, c.device_name, c.title, c.created_at, c.updated_at,
                   c.message_count, c.pinned,
                   (
                       SELECT m.query FROM chat_messages m
                       WHERE m.conversation_id = c.conversation_id
                       ORDER BY m.id DESC LIMIT 1
                   ) AS last_query,
                   (
                       SELECT m.reply FROM chat_messages m
                       WHERE m.conversation_id = c.conversation_id
                       ORDER BY m.id DESC LIMIT 1
                   ) AS last_reply
            FROM chat_conversations c
        """
        params: List[Any] = []
        if device_name:
            sql += " WHERE c.device_name = ?"
            params.append(device_name)
        sql += " ORDER BY c.pinned DESC, c.updated_at DESC"
        rows = conn.execute(sql, params).fetchall()

        results: List[Dict[str, Any]] = []
        for r in rows:
            conv_id = str(r["conversation_id"])
            title = str(r["title"] or "")
            raw_preview = str(r["last_reply"] or r["last_query"] or "")
            raw_preview = re.sub(r"^\[(?:1-Step Tool|Memory Follow-up):\s*[^\]]+\]\s*", "", raw_preview)
            last_preview = _derive_conversation_title(raw_preview, max_len=88) if raw_preview else ""

            if norm_search:
                title_hit = norm_search in _strip_ltm_accents(title)
                if not title_hit:
                    msg_rows = conn.execute(
                        "SELECT query, reply FROM chat_messages WHERE conversation_id = ?",
                        (conv_id,),
                    ).fetchall()
                    body_hit = any(
                        norm_search in _strip_ltm_accents(f"{mr['query']} {mr['reply']}")
                        for mr in msg_rows
                    )
                    if not body_hit:
                        continue

            results.append(
                {
                    "conversation_id": conv_id,
                    "device_name": str(r["device_name"]),
                    "title": title,
                    "created_at": str(r["created_at"]),
                    "updated_at": str(r["updated_at"]),
                    "message_count": int(r["message_count"] or 0),
                    "pinned": bool(r["pinned"] or 0),
                    "last_preview": last_preview,
                }
            )
            if len(results) >= capped_limit:
                break
        return results


def toggle_pin_conversation(conversation_id: str) -> Optional[Dict[str, Any]]:
    """Toggle pinned flag (0 <-> 1) on a chat conversation and return updated metadata."""
    conv_id = str(conversation_id or "").strip()
    if not conv_id:
        return None
    with _LOCK:
        conn = _get_connection()
        row = conn.execute(
            "SELECT * FROM chat_conversations WHERE conversation_id = ?",
            (conv_id,),
        ).fetchone()
        if row is None:
            return None
        new_pin = 0 if int(row["pinned"] or 0) else 1
        conn.execute(
            "UPDATE chat_conversations SET pinned = ? WHERE conversation_id = ?",
            (new_pin, conv_id),
        )
        conn.commit()
        return {
            "conversation_id": conv_id,
            "device_name": str(row["device_name"]),
            "title": str(row["title"]),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
            "message_count": int(row["message_count"] or 0),
            "pinned": bool(new_pin),
        }


def rename_conversation(conversation_id: str, new_title: str) -> Optional[Dict[str, Any]]:
    """Update a conversation title cleanly and return its metadata."""
    conv_id = str(conversation_id or "").strip()
    clean_title = _derive_conversation_title(new_title, max_len=120)
    if not conv_id or not str(new_title or "").strip():
        return None
    with _LOCK:
        conn = _get_connection()
        row = conn.execute(
            "SELECT * FROM chat_conversations WHERE conversation_id = ?",
            (conv_id,),
        ).fetchone()
        if row is None:
            return None
        conn.execute(
            "UPDATE chat_conversations SET title = ? WHERE conversation_id = ?",
            (clean_title, conv_id),
        )
        conn.commit()
        return {
            "conversation_id": conv_id,
            "device_name": str(row["device_name"]),
            "title": clean_title,
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
            "message_count": int(row["message_count"] or 0),
            "pinned": bool(row["pinned"] or 0),
        }


def get_conversation_messages(
    conversation_id: str,
    limit: int = 200,
) -> Optional[Dict[str, Any]]:
    """Return conversation metadata and chronological messages for conversation_id."""
    conv_id = str(conversation_id or "").strip()
    if not conv_id:
        return None
    capped_limit = max(1, min(int(limit or 200), 1000))
    with _LOCK:
        conn = _get_connection()
        conv = conn.execute(
            "SELECT * FROM chat_conversations WHERE conversation_id = ?",
            (conv_id,),
        ).fetchone()
        if conv is None:
            return None
        rows = conn.execute(
            """
            SELECT id, conversation_id, device_name, timestamp, query, reply, mode, tool_used, latency_ms, thinking
            FROM chat_messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            LIMIT ?
            """,
            (conv_id, capped_limit),
        ).fetchall()
        messages = [
            {
                "id": int(r["id"]),
                "conversation_id": str(r["conversation_id"]),
                "device_name": str(r["device_name"]),
                "timestamp": str(r["timestamp"]),
                "query": str(r["query"]),
                "reply": str(r["reply"]),
                "thinking": (str(r["thinking"] or "").strip() or None),
                "mode": str(r["mode"] or ""),
                "tool_used": r["tool_used"],
                "latency_ms": int(r["latency_ms"] or 0),
            }
            for r in rows
        ]
        return {
            "conversation_id": str(conv["conversation_id"]),
            "device_name": str(conv["device_name"]),
            "title": str(conv["title"]),
            "created_at": str(conv["created_at"]),
            "updated_at": str(conv["updated_at"]),
            "message_count": int(conv["message_count"] or len(messages)),
            "messages": messages,
        }


def delete_conversation(conversation_id: str) -> bool:
    """Delete a conversation, all its messages, and any scoped short-term context."""
    conv_id = str(conversation_id or "").strip()
    if not conv_id:
        return False
    with _LOCK:
        conn = _get_connection()
        existing = conn.execute(
            "SELECT device_name FROM chat_conversations WHERE conversation_id = ?",
            (conv_id,),
        ).fetchone()
        if existing is None:
            return False
        scoped_key = f"{existing['device_name']}::{conv_id}"
        conn.execute("DELETE FROM chat_messages WHERE conversation_id = ?", (conv_id,))
        conn.execute("DELETE FROM chat_conversations WHERE conversation_id = ?", (conv_id,))
        conn.execute("DELETE FROM session_memory WHERE device_name = ?", (scoped_key,))
        conn.commit()

        db_key = str(get_session_db_path())
        cache = _MEM_CACHE.get(db_key)
        if cache is not None:
            cache.pop(scoped_key, None)
        return True
