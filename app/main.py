"""
FastAPI entrypoint for the TOS (Self-Evolving Wake-Sleep) Agent Server.
Exposes REST APIs for Wake reasoning, Sleep consolidation, Tools/Traces inspection,
and serves the Dark Mode Web Dashboard at GET /.
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.logging_utils import get_logger, log_event
from app.book_rag import (
    SUPPORTED_BOOK_EXTENSIONS,
    delete_book_from_index,
    get_books_dir,
    list_indexed_books,
    reindex_books,
)
from app.core.approval_queue import ApprovalQueue
from app.core.event_bus import get_event_bus
from app.core.orchestrator import TeamOrchestrator
from app.core.scheduler import PRIORITY_SLEEP_BACKGROUND, get_ollama_scheduler
from app.core.skill_router import get_skill_router
from app.ocr_engine import SUPPORTED_IMAGE_EXTENSIONS, extract_text_from_image_bytes
from app.memory.db_manager import (
    close_linger_connections,
    get_wiki_page,
    init_linger_db,
    list_approval_tickets,
    list_behavioral_rules,
    list_wiki_pages,
    search_wiki_fts,
)
from app.memory.dreaming import DreamingEngine
from app.memory.wiki_synthesizer import WikiSynthesizer
from app.proactive import build_daily_briefing, send_telegram_briefing
from app.proactive_watcher import AnotherMeWatcher
from app.schedule_ics import import_ics_to_schedule
from app.sleep.sandbox import get_data_dir, load_pricing_config

from app.schemas import (
    AskRequest,
    AskResponse,
    ConsolidatedTool,
    CreateConversationRequest,
    CreateMemoryRequest,
    RenameConversationRequest,
    SleepResponse,
    WakeTraceRecord,
)
from pydantic import BaseModel, Field
from app.security import safe_resolve_path, verify_api_key, verify_api_key_header_or_query
from app.session_store import (
    create_conversation,
    delete_conversation,
    delete_long_term_memory,
    delete_long_term_memory_by_id,
    get_conversation_messages,
    list_conversations,
    list_long_term_memories,
    rename_conversation,
    save_long_term_memory,
    toggle_pin_conversation,
)
from app.sleep_engine import get_pending_cluster_summary, run_sleep_cycle
from app.wake_engine import (
    get_ollama_config,
    get_session_memory,
    get_wake_traces_dir,
    load_registered_tools,
    process_ask,
    stream_ask,
)

load_dotenv()
_LOGGER = get_logger("main")

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
STATIC_INDEX_PATH = STATIC_DIR / "index.html"

_AUTO_SLEEP_STATE: Dict[str, Any] = {
    "last_check_at": None,
    "last_run_at": None,
    "last_result": None,
}
_AUTO_SLEEP_STOP = threading.Event()


def _is_auto_sleep_enabled() -> bool:
    if os.getenv("PYTEST_CURRENT_TEST"):
        return False
    return os.getenv("TOS_AUTO_SLEEP_ENABLED", "0") == "1"


def _get_auto_sleep_interval_sec() -> int:
    try:
        return max(60, int(os.getenv("TOS_AUTO_SLEEP_INTERVAL_SEC", "1800")))
    except ValueError:
        return 1800


def run_linger_sleep_cycle() -> Dict[str, Any]:
    """Execute Priority 2 Linger maintenance (Wiki, Dreaming, Digest, Proactive Watcher)."""
    scheduler = get_ollama_scheduler()
    if scheduler.yield_if_high_priority(PRIORITY_SLEEP_BACKGROUND):
        return {"status": "yielded_to_high_priority"}

    wiki_res = WikiSynthesizer().synthesize_recent(use_llm=False)
    dream_res = DreamingEngine().consolidate_behavioral_rules(min_signals=2)
    digest_res = get_skill_router().execute_skill_tool("info_digest", "compile_sleep_digest", {"max_items": 8})
    watch_res = AnotherMeWatcher().run_watch_cycle()
    return {
        "status": "completed",
        "wiki": {"status": wiki_res.get("status"), "pages_written": wiki_res.get("pages_written", 0)},
        "dreaming": {"rules_updated": dream_res.get("rules_updated", 0)},
        "digest": {"ok": digest_res.get("ok", False), "slug": digest_res.get("slug")},
        "watcher": {"notices_count": len(watch_res.get("notices") or []), "suppressed_topics": watch_res.get("suppressed_topics") or []},
    }


def _auto_sleep_worker() -> None:
    interval = _get_auto_sleep_interval_sec()
    while not _AUTO_SLEEP_STOP.wait(interval):
        try:
            _AUTO_SLEEP_STATE["last_check_at"] = datetime.now(timezone.utc).isoformat()
            summary = get_pending_cluster_summary()
            sleep_dump: Optional[Dict[str, Any]] = None
            if summary.get("ready_count", 0) > 0:
                res = run_sleep_cycle()
                sleep_dump = res.model_dump()
            linger_res = run_linger_sleep_cycle()
            _AUTO_SLEEP_STATE["last_run_at"] = datetime.now(timezone.utc).isoformat()
            _AUTO_SLEEP_STATE["last_result"] = {
                "sleep_cycle": sleep_dump,
                "linger": linger_res,
            }
        except Exception as exc:
            log_event(_LOGGER, logging.WARNING, "auto_sleep_worker_error", error=exc)
            _AUTO_SLEEP_STATE["last_result"] = {"status": "error", "detail": str(exc)}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_linger_db()
    get_skill_router()
    worker: Optional[threading.Thread] = None
    _AUTO_SLEEP_STOP.clear()
    if _is_auto_sleep_enabled():
        worker = threading.Thread(target=_auto_sleep_worker, name="tos_auto_sleep", daemon=True)
        worker.start()
    try:
        yield
    finally:
        _AUTO_SLEEP_STOP.set()
        if worker is not None and worker.is_alive():
            worker.join(timeout=1.0)
        close_linger_connections()


APP_VERSION = "3.2.0"
DEFAULT_MAX_BOOK_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB
_DEFAULT_CORS_ORIGINS = [
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:3000",
    "http://localhost:3000",
]


def _get_allowed_cors_origins() -> List[str]:
    raw = os.getenv("TOS_CORS_ORIGINS", "").strip()
    if not raw:
        return list(_DEFAULT_CORS_ORIGINS)
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or list(_DEFAULT_CORS_ORIGINS)


def _get_max_upload_bytes() -> int:
    try:
        return max(64, int(os.getenv("TOS_MAX_UPLOAD_BYTES", str(DEFAULT_MAX_BOOK_UPLOAD_BYTES))))
    except ValueError:
        return DEFAULT_MAX_BOOK_UPLOAD_BYTES


app = FastAPI(
    title="TOS - Self-Evolving Wake-Sleep Agent",
    version=APP_VERSION,
    description="Wake-Sleep Neuro-Symbolic Agent with Streaming SSE, Dual-Mode SFT, Hybrid RAG & AST Gatekeeper",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_allowed_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key", "Range"],
)


@app.get("/", response_class=HTMLResponse)
def serve_dashboard() -> HTMLResponse:
    """Serve the Dark Mode Web Control Dashboard."""
    if STATIC_INDEX_PATH.exists():
        return HTMLResponse(content=STATIC_INDEX_PATH.read_text(encoding="utf-8"))
    return HTMLResponse(
        content="<h1>TOS Agent</h1><p>Dashboard file app/static/index.html not found.</p>",
        status_code=200,
    )


@app.get("/health")
@app.get("/api/v1/health")
def health_check() -> Dict[str, Any]:
    """Return service status, configured LLM endpoint, and wake/sleep counts."""
    traces_dir = get_wake_traces_dir()
    tools = load_registered_tools()
    trace_files = list(traces_dir.glob("*.json"))
    ollama_url, model_name = get_ollama_config()
    return {
        "status": "healthy",
        "service": "TOS_Agent",
        "version": APP_VERSION,
        "ollama_base_url": ollama_url,
        "model_name": model_name,
        "pending_traces_count": len(trace_files),
        "consolidated_tools_count": len(tools),
        "hybrid_rag_enabled": True,
        "streaming_enabled": True,
        "auto_sleep_enabled": _is_auto_sleep_enabled(),
        "pending_approvals_count": len(list_approval_tickets(status="pending", limit=50)),
        "active_skills_count": len(get_skill_router().list_skills()),
        "scheduler_stats": get_ollama_scheduler().get_stats(),
    }


@app.post("/api/v1/ask", response_model=AskResponse)
def ask_endpoint(
    payload: AskRequest,
    _api_key: str = Depends(verify_api_key),
) -> AskResponse:
    """Process a user query in the Wake Phase (1-step consolidated tool or ReAct)."""
    return process_ask(payload)


@app.post("/api/v1/ask/stream")
def ask_stream_endpoint(
    payload: AskRequest,
    _api_key: str = Depends(verify_api_key),
) -> StreamingResponse:
    """SSE endpoint streaming progressive tokens during Deep Tutor synthesis or instant 1-step replies."""
    def event_generator():
        for evt in stream_ask(payload):
            yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/v1/sleep", response_model=SleepResponse)
def sleep_endpoint(
    _api_key: str = Depends(verify_api_key),
) -> SleepResponse:
    """Trigger the Sleep Phase to cluster wake traces, synthesize tools, verify AST, and GC."""
    return run_sleep_cycle()


@app.get("/api/v1/sleep/status")
def sleep_status_endpoint(
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Inspect pending Wake trace clusters and Auto-Sleep scheduler status."""
    return {
        "auto_sleep_enabled": _is_auto_sleep_enabled(),
        "interval_seconds": _get_auto_sleep_interval_sec(),
        "scheduler": dict(_AUTO_SLEEP_STATE),
        "pending": get_pending_cluster_summary(),
    }


@app.get("/api/v1/briefing")
def get_briefing_endpoint(
    target_date: Optional[str] = None,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Assemble proactive daily briefing (Lunar date, today/tomorrow classes, LTM reminders)."""
    try:
        return build_daily_briefing(target_date=target_date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid date format (expected YYYY-MM-DD): {exc}") from exc


@app.post("/api/v1/briefing/notify")
def notify_briefing_endpoint(
    target_date: Optional[str] = None,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Generate proactive daily briefing and push to Telegram if configured."""
    brief = build_daily_briefing(target_date=target_date)
    push = send_telegram_briefing(brief["briefing_text"])
    return {"briefing": brief, "telegram": push}


class ImportIcsRequest(BaseModel):
    ics_text: str = Field(..., min_length=10, description="RFC 5545 .ics calendar payload")
    merge: bool = Field(default=True, description="Merge with existing schedule.json entries")


@app.post("/api/v1/schedule/import-ics")
def import_schedule_ics_endpoint(
    payload: ImportIcsRequest,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Import RFC 5545 .ics calendar events into the active schedule.json store."""
    try:
        return import_ics_to_schedule(payload.ics_text, merge=payload.merge)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v1/config/pricing")
def get_pricing_config_endpoint(
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Return active externalized tariff & tax bracket configuration (pricing_config.json)."""
    return load_pricing_config()


@app.get("/api/v1/tools", response_model=List[ConsolidatedTool])
def list_tools_endpoint(
    _api_key: str = Depends(verify_api_key),
) -> List[ConsolidatedTool]:
    """List all consolidated Python tools registered in data/tool_registry/."""
    return load_registered_tools()


@app.get("/api/v1/traces", response_model=List[WakeTraceRecord])
def list_traces_endpoint(
    _api_key: str = Depends(verify_api_key),
) -> List[WakeTraceRecord]:
    """List all pending PII-masked wake traces waiting in data/wake_traces/."""
    traces_dir = get_wake_traces_dir()
    records: List[WakeTraceRecord] = []
    for file_path in sorted(traces_dir.glob("*.json"), reverse=True):
        try:
            safe_path = safe_resolve_path(traces_dir, file_path.name)
            data = json.loads(safe_path.read_text(encoding="utf-8"))
            records.append(WakeTraceRecord.model_validate(data))
        except Exception as exc:
            log_event(get_logger("main"), logging.WARNING, "trace_record_parse_skipped", file=file_path.name, error=exc)
            continue
    return records


@app.get("/api/v1/memory")
def get_memory_endpoint(
    device_name: Optional[str] = None,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Return short-term session memory (up to 5 turns/device) and permanent long-term memories."""
    return {
        "max_turns_per_device": 5,
        "sessions": get_session_memory(device_name=device_name),
        "long_term_memories": list_long_term_memories(),
    }


@app.post("/api/v1/memory/long-term")
def create_long_term_memory_endpoint(
    payload: CreateMemoryRequest,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Create a persistent long-term memory entry from UI/API."""
    return save_long_term_memory(
        fact_text=payload.fact_text,
        category=payload.category,
        device_name=payload.device_name,
    )


@app.delete("/api/v1/memory/long-term/{memory_id}")
def delete_long_term_memory_by_id_endpoint(
    memory_id: int,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Delete a single long-term memory entry by ID."""
    if not delete_long_term_memory_by_id(memory_id):
        raise HTTPException(status_code=404, detail=f"Memory id {memory_id} not found.")
    return {"deleted": True, "id": memory_id}


@app.delete("/api/v1/memory/long-term")
def delete_long_term_memory_endpoint(
    keyword: str = "all",
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Delete long-term memories matching keyword (or all if keyword='all')."""
    return {"deleted_count": delete_long_term_memory(keyword)}


@app.get("/api/v1/conversations")
def list_conversations_endpoint(
    device_name: Optional[str] = None,
    search: str = "",
    limit: int = 50,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """List saved chat conversations newest-first."""
    return {
        "conversations": list_conversations(device_name=device_name, limit=limit, search=search),
    }


@app.post("/api/v1/conversations")
def create_conversation_endpoint(
    payload: Optional[CreateConversationRequest] = None,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Create a new persistent chat conversation entry."""
    req = payload or CreateConversationRequest()
    return create_conversation(device_name=req.device_name, title=req.title)


@app.get("/api/v1/conversations/{conversation_id}")
def get_conversation_endpoint(
    conversation_id: str,
    limit: int = 200,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Retrieve a conversation and its chronological messages."""
    conv = get_conversation_messages(conversation_id=conversation_id, limit=limit)
    if conv is None:
        raise HTTPException(status_code=404, detail=f"Conversation '{conversation_id}' not found.")
    return conv


@app.delete("/api/v1/conversations/{conversation_id}")
def delete_conversation_endpoint(
    conversation_id: str,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Delete a chat conversation and its messages."""
    deleted = delete_conversation(conversation_id=conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Conversation '{conversation_id}' not found.")
    return {"deleted": True, "conversation_id": conversation_id}


@app.patch("/api/v1/conversations/{conversation_id}/pin")
def toggle_pin_conversation_endpoint(
    conversation_id: str,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Pin or unpin a chat conversation in history sidebar."""
    updated = toggle_pin_conversation(conversation_id=conversation_id)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Conversation '{conversation_id}' not found.")
    return updated


@app.patch("/api/v1/conversations/{conversation_id}")
def rename_conversation_endpoint(
    conversation_id: str,
    payload: RenameConversationRequest,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Rename a chat conversation cleanly."""
    updated = rename_conversation(conversation_id=conversation_id, new_title=payload.title)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Conversation '{conversation_id}' not found.")
    return updated


@app.post("/api/v1/books/upload")
async def upload_book_endpoint(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    background: bool = False,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Upload a supported book (.pdf/.docx/.txt/.md/.epub <= 100 MB) into data/books/ without blocking event loop."""
    raw_name = Path(str(file.filename or "")).name
    if not raw_name:
        raise HTTPException(status_code=400, detail="Missing filename.")
    ext = Path(raw_name).suffix.lower()
    if ext not in SUPPORTED_BOOK_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(SUPPORTED_BOOK_EXTENSIONS)}",
        )
    books_dir = get_books_dir()
    try:
        safe_path = safe_resolve_path(books_dir, raw_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    max_bytes = _get_max_upload_bytes()
    tmp_path = safe_path.with_name(f".upload_{uuid.uuid4().hex}.tmp")
    total_bytes = 0
    chunk_size = 1024 * 1024
    try:
        with tmp_path.open("wb") as out_fh:
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum upload limit ({max_bytes} bytes).",
                    )
                out_fh.write(chunk)
        os.replace(tmp_path, safe_path)
    except HTTPException:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    if background:
        background_tasks.add_task(reindex_books, False)
        return {
            "uploaded": True,
            "file_name": safe_path.name,
            "size_bytes": total_bytes,
            "indexing_status": "queued",
            "index_result": None,
        }

    idx_res = await run_in_threadpool(reindex_books, False)
    return {
        "uploaded": True,
        "file_name": safe_path.name,
        "size_bytes": total_bytes,
        "indexing_status": "completed",
        "index_result": idx_res,
    }


@app.post("/api/v1/books/reindex")
async def reindex_books_endpoint(
    force: bool = False,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Scan data/books/ incrementally and index .pdf/.docx/.txt/.md/.epub books in a worker thread."""
    return await run_in_threadpool(reindex_books, force)


@app.get("/api/v1/books")
def list_books_endpoint(
    _api_key: str = Depends(verify_api_key),
) -> List[Dict[str, Any]]:
    """List all indexed books with section/page and chunk counts."""
    return list_indexed_books()


def _iter_file_range(file_path: Path, start: int, end: int, chunk_size: int = 65536):
    """Yield exact byte slices from [start, end] without buffering whole files in RAM."""
    with open(file_path, "rb") as f:
        f.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            data = f.read(min(chunk_size, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


def _build_inline_disposition(filename: str) -> str:
    ascii_name = filename.encode("ascii", "ignore").decode("ascii").replace('"', "") or "document"
    encoded_name = quote(filename, safe="")
    return f'inline; filename="{ascii_name}"; filename*=UTF-8\'\'{encoded_name}'


@app.get("/api/v1/books/{file_name}/file")
def get_book_file_endpoint(
    file_name: str,
    request: Request,
    _api_key: str = Depends(verify_api_key_header_or_query),
):
    """Serve an indexed local book file inline with HTTP Range Request streaming support."""
    books_dir = get_books_dir()
    try:
        safe_path = safe_resolve_path(books_dir, file_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not safe_path.is_file() or safe_path.suffix.lower() not in SUPPORTED_BOOK_EXTENSIONS:
        raise HTTPException(status_code=404, detail=f"Book file '{file_name}' not found.")

    media_types = {
        ".pdf": "application/pdf",
        ".txt": "text/plain; charset=utf-8",
        ".md": "text/markdown; charset=utf-8",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".epub": "application/epub+zip",
    }
    media_type = media_types.get(safe_path.suffix.lower(), "application/octet-stream")
    file_size = safe_path.stat().st_size
    range_header = request.headers.get("range", "").strip()

    if range_header and file_size > 0:
        m = re.match(r"^bytes=(\d*)-(\d*)$", range_header, re.IGNORECASE)
        if not m or (not m.group(1) and not m.group(2)):
            raise HTTPException(
                status_code=416,
                detail="Invalid Range header",
                headers={"Content-Range": f"bytes */{file_size}"},
            )
        start_str, end_str = m.group(1), m.group(2)
        if not start_str:
            # Suffix range: bytes=-N (last N bytes)
            suffix_len = int(end_str)
            if suffix_len <= 0:
                raise HTTPException(status_code=416, detail="Invalid Range", headers={"Content-Range": f"bytes */{file_size}"})
            start = max(0, file_size - suffix_len)
            end = file_size - 1
        else:
            start = int(start_str)
            end = int(end_str) if end_str else file_size - 1
            end = min(end, file_size - 1)

        if start >= file_size or start > end:
            raise HTTPException(
                status_code=416,
                detail="Requested Range Not Satisfiable",
                headers={"Content-Range": f"bytes */{file_size}"},
            )

        content_length = end - start + 1
        headers = {
            "Accept-Ranges": "bytes",
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Content-Length": str(content_length),
            "Content-Disposition": _build_inline_disposition(safe_path.name),
            "Cache-Control": "private, max-age=300",
        }
        return StreamingResponse(
            _iter_file_range(safe_path, start, end),
            status_code=206,
            media_type=media_type,
            headers=headers,
        )

    return FileResponse(
        path=safe_path,
        media_type=media_type,
        filename=safe_path.name,
        content_disposition_type="inline",
        headers={"Accept-Ranges": "bytes"},
    )


@app.delete("/api/v1/books/{file_name}")
def delete_book_endpoint(
    file_name: str,
    delete_source_file: bool = False,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Remove a book from books_index.db (and optionally delete the source file)."""
    try:
        res = delete_book_from_index(file_name, delete_source_file=delete_source_file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not res.get("deleted"):
        raise HTTPException(status_code=404, detail=f"Book '{file_name}' not found in index.")
    return res


class ResolveApprovalRequest(BaseModel):
    approve: bool
    reviewer_note: str = Field(default="", max_length=400)


class InteractionReactionRequest(BaseModel):
    event_type: str = Field(default="proactive_notice", max_length=64)
    topic_key: str = Field(..., min_length=1, max_length=80)
    summary: str = Field(..., min_length=1, max_length=800)
    user_reaction: str = Field(default="neutral", pattern="^(accepted|rejected|ignored|expedited|neutral)$")
    conversation_id: Optional[str] = None


class DirectRuleRequest(BaseModel):
    rule_key: str = Field(..., min_length=1, max_length=80)
    rule_text: str = Field(..., min_length=3, max_length=400)
    confidence: float = Field(default=0.98, ge=0.1, le=1.0)


class DelegateTasksRequest(BaseModel):
    goal: str = Field(..., min_length=3, max_length=600)
    tasks: Optional[List[Dict[str, Any]]] = None
    execute_background: bool = False


class RouteSkillsRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    max_skills: int = Field(default=2, ge=1, le=2)


class ExecuteSkillRequest(BaseModel):
    skill_name: str = Field(..., min_length=1, max_length=64)
    tool_name: str = Field(..., min_length=1, max_length=64)
    arguments: Dict[str, Any] = Field(default_factory=dict)


@app.get("/api/v1/approvals/pending")
def list_pending_approvals_endpoint(
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """List pending ApprovalTickets waiting for human sign-off."""
    tickets = [t.model_dump(mode="json") for t in ApprovalQueue().list_pending(limit=50)]
    return {"count": len(tickets), "tickets": tickets}


@app.post("/api/v1/approvals/{ticket_id}/resolve")
def resolve_approval_endpoint(
    ticket_id: str,
    payload: ResolveApprovalRequest,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Approve or reject a pending ApprovalTicket (applies code_patch only when approved)."""
    try:
        return ApprovalQueue().resolve_ticket(
            ticket_id=ticket_id,
            approve=payload.approve,
            reviewer_note=payload.reviewer_note,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/interactions/react")
def record_interaction_reaction_endpoint(
    payload: InteractionReactionRequest,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Record user reaction (`accepted`/`rejected`/`ignored`/`expedited`) and update Dreaming rules."""
    dreaming = DreamingEngine()
    logged = dreaming.record_interaction(
        event_type=payload.event_type,
        topic_key=payload.topic_key,
        summary=payload.summary,
        user_reaction=payload.user_reaction,
        conversation_id=payload.conversation_id,
    )
    consolidation = dreaming.consolidate_behavioral_rules(min_signals=2)
    return {"interaction": logged, "dreaming": consolidation}


@app.get("/api/v1/memory/wiki")
def list_or_search_wiki_endpoint(
    q: str = "",
    limit: int = 20,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Search `wiki_fts` (when `q` is given) or list recent synthesized Wiki pages."""
    init_linger_db()
    pages = search_wiki_fts(q, limit=limit) if q.strip() else list_wiki_pages(limit=limit)
    return {"query": q.strip(), "count": len(pages), "pages": pages}


@app.get("/api/v1/memory/wiki/{slug}")
def get_wiki_page_detail_endpoint(
    slug: str,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Return full Markdown content of a single Wiki page by slug."""
    init_linger_db()
    page = get_wiki_page(slug)
    if page is None:
        raise HTTPException(status_code=404, detail=f"Wiki page '{slug}' not found.")
    return {"page": page}


@app.get("/api/v1/memory/rules")
def list_behavioral_rules_endpoint(
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """List active behavioral rules learned by DreamingEngine."""
    init_linger_db()
    rules = list_behavioral_rules(active_only=True, limit=30)
    return {"count": len(rules), "rules": rules}


@app.post("/api/v1/memory/rules/direct")
def create_direct_rule_endpoint(
    payload: DirectRuleRequest,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Persist a direct user behavioral instruction with high confidence."""
    rule = DreamingEngine().record_direct_preference(
        rule_key=payload.rule_key,
        rule_text=payload.rule_text,
        confidence=payload.confidence,
    )
    return {"saved": True, "rule": rule}


@app.get("/api/v1/team")
def get_team_plan_endpoint(
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Read current bidirectional `workspace/team.md` plan state."""
    orchestrator = TeamOrchestrator()
    plan = orchestrator.load_plan()
    return {
        "plan": plan.model_dump(mode="json"),
        "markdown": plan.to_markdown(),
        "team_md_path": str(orchestrator.team_md_path),
    }


@app.post("/api/v1/tasks/delegate")
def delegate_tasks_endpoint(
    payload: DelegateTasksRequest,
    background_tasks: BackgroundTasks,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Decompose a goal into `workspace/team.md` TaskContracts and optionally run in background."""
    orchestrator = TeamOrchestrator()
    plan = orchestrator.create_or_update_plan(goal=payload.goal, tasks=payload.tasks)
    queued_exec = False
    if payload.execute_background:
        background_tasks.add_task(orchestrator.execute_plan_background, plan.plan_id)
        queued_exec = True
    return {
        "delegated": True,
        "execution_queued": queued_exec,
        "plan": plan.model_dump(mode="json"),
    }


@app.get("/api/v1/skills")
def list_skills_endpoint(
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """List all discovered Linger Domain Skills and their tool definitions."""
    router = get_skill_router()
    skills = [m.model_dump(mode="json") for m in router.list_skills()]
    return {"count": len(skills), "skills": skills}


@app.post("/api/v1/skills/route")
def route_skills_endpoint(
    payload: RouteSkillsRequest,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Dynamically route a query to AT MOST 2 domain skills via FTS5 + triggers."""
    router = get_skill_router()
    selected = [m.model_dump(mode="json") for m in router.route(payload.query, max_skills=payload.max_skills)]
    return {"query": payload.query, "selected_count": len(selected), "skills": selected}


@app.post("/api/v1/skills/execute")
def execute_skill_endpoint(
    payload: ExecuteSkillRequest,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Execute a tool on a registered domain skill under AST/Sandbox/Approval safeguards."""
    router = get_skill_router()
    try:
        return router.execute_skill_tool(
            skill_name=payload.skill_name,
            tool_name=payload.tool_name,
            arguments=payload.arguments,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


_SUPPORTED_TABULAR_EXTENSIONS = frozenset({".csv", ".xlsx", ".json"})
_DEFAULT_MAX_TABULAR_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
_DEFAULT_MAX_OCR_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB


def _get_max_ocr_image_bytes() -> int:
    try:
        return max(64, int(os.getenv("TOS_MAX_OCR_IMAGE_BYTES", str(_DEFAULT_MAX_OCR_IMAGE_BYTES))))
    except ValueError:
        return _DEFAULT_MAX_OCR_IMAGE_BYTES


@app.post("/api/v1/ocr")
async def ocr_image_endpoint(
    file: UploadFile = File(...),
    mode: str = "vi",
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Run CPU-only OCR (RapidOCR + optional VietOCR for Vietnamese diacritics) on an uploaded image."""
    raw_name = Path(str(file.filename or "clipboard.png")).name
    ext = Path(raw_name).suffix.lower() or ".png"
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format '{ext}'. Allowed: .png, .jpg, .jpeg, .webp, .bmp",
        )
    max_bytes = _get_max_ocr_image_bytes()
    chunks: List[bytes] = []
    total_bytes = 0
    try:
        while True:
            chunk = await file.read(256 * 1024)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Image exceeds maximum OCR upload limit ({max_bytes} bytes).",
                )
            chunks.append(chunk)
    finally:
        await file.close()

    raw_bytes = b"".join(chunks)
    clean_mode = "fast" if str(mode or "").strip().lower() == "fast" else "vi"
    try:
        ocr_res = await run_in_threadpool(extract_text_from_image_bytes, raw_bytes, clean_mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    log_event(
        _LOGGER,
        logging.INFO,
        "ocr_image_processed",
        mode=ocr_res.get("mode"),
        engine=ocr_res.get("engine"),
        box_count=ocr_res.get("box_count"),
        char_count=ocr_res.get("char_count"),
        duration_ms=ocr_res.get("duration_ms"),
    )
    return {"file_name": raw_name, "size_bytes": total_bytes, **ocr_res}


def _get_max_tabular_upload_bytes() -> int:
    try:
        return max(64, int(os.getenv("TOS_MAX_TABULAR_UPLOAD_BYTES", str(_DEFAULT_MAX_TABULAR_UPLOAD_BYTES))))
    except ValueError:
        return _DEFAULT_MAX_TABULAR_UPLOAD_BYTES


@app.post("/api/v1/data/upload")
async def upload_tabular_data_endpoint(
    file: UploadFile = File(...),
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Upload a CSV, XLSX, or JSON file safely into `data/uploads/` for offline `local_data_ops`."""
    raw_name = Path(str(file.filename or "")).name
    if not raw_name:
        raise HTTPException(status_code=400, detail="Missing upload filename.")
    ext = Path(raw_name).suffix.lower()
    if ext not in _SUPPORTED_TABULAR_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported tabular format '{ext}'. Allowed: .csv, .xlsx, .json",
        )
    uploads_dir = get_data_dir() / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^\w.\-\s()]+", "_", raw_name).strip() or f"dataset{ext}"
    try:
        safe_path = safe_resolve_path(uploads_dir, safe_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    max_bytes = _get_max_tabular_upload_bytes()
    tmp_path = safe_path.with_name(f".upload_{uuid.uuid4().hex}.tmp")
    total_bytes = 0
    try:
        with tmp_path.open("wb") as out_fh:
            while True:
                chunk = await file.read(256 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Tabular file exceeds maximum upload limit ({max_bytes} bytes).",
                    )
                out_fh.write(chunk)
        os.replace(tmp_path, safe_path)
    except HTTPException:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    return {
        "uploaded": True,
        "file_name": safe_path.name,
        "size_bytes": total_bytes,
        "extension": ext,
    }


@app.get("/api/v1/data/files")
def list_tabular_data_files_endpoint(
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """List uploaded `.csv`, `.xlsx`, and `.json` files stored under `data/uploads/`."""
    uploads_dir = get_data_dir() / "uploads"
    if not uploads_dir.exists():
        return {"count": 0, "files": []}
    items: List[Dict[str, Any]] = []
    for p in uploads_dir.iterdir():
        if not p.is_file() or p.suffix.lower() not in _SUPPORTED_TABULAR_EXTENSIONS:
            continue
        st = p.stat()
        items.append(
            {
                "file_name": p.name,
                "size_bytes": st.st_size,
                "extension": p.suffix.lower(),
                "modified_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
            }
        )
    items.sort(key=lambda row: row["modified_at"], reverse=True)
    return {"count": len(items), "files": items}


@app.get("/api/v1/notifications/recent")
def list_recent_notifications_endpoint(
    limit: int = 20,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Return recent proactive notices published to the in-memory EventBus."""
    items = get_event_bus().recent(limit=limit)
    return {"count": len(items), "notifications": items}


@app.get("/api/v1/notifications/stream")
async def stream_notifications_endpoint(
    request: Request,
    once: bool = False,
    include_recent: bool = True,
    _api_key: str = Depends(verify_api_key),
) -> StreamingResponse:
    """Stream proactive watcher notices over SSE (`text/event-stream`) with X-API-Key header auth."""
    bus = get_event_bus()
    loop, queue = bus.subscribe()

    async def _event_generator():
        try:
            yield ": connected\n\n"
            if include_recent:
                for item in bus.recent(limit=5):
                    yield f"event: proactive_notice\ndata: {json.dumps(item, ensure_ascii=False)}\n\n"
            if once:
                return
            while True:
                if await request.is_disconnected():
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"event: proactive_notice\ndata: {json.dumps(item, ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
        finally:
            bus.unsubscribe(loop, queue)

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/v1/sleep/linger")
def trigger_linger_sleep_endpoint(
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Trigger Priority 2 Linger Sleep maintenance (Wiki, Dreaming, Digest, Proactive Watcher)."""
    return run_linger_sleep_cycle()


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app.main:app", host=host, port=port, reload=False)
