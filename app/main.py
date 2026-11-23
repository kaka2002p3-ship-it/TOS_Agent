"""
FastAPI entrypoint for the TOS (Self-Evolving Wake-Sleep) Agent Server.
Exposes REST APIs for Wake reasoning, Sleep consolidation, Tools/Traces inspection,
and serves the Dark Mode Web Dashboard at GET /.
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.book_rag import (
    SUPPORTED_BOOK_EXTENSIONS,
    delete_book_from_index,
    get_books_dir,
    list_indexed_books,
    reindex_books,
)
from app.proactive import build_daily_briefing, send_telegram_briefing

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
    get_tool_registry_dir,
    get_wake_traces_dir,
    load_registered_tools,
    process_ask,
    stream_ask,
)

load_dotenv()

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


def _auto_sleep_worker() -> None:
    interval = _get_auto_sleep_interval_sec()
    while not _AUTO_SLEEP_STOP.wait(interval):
        try:
            _AUTO_SLEEP_STATE["last_check_at"] = datetime.now(timezone.utc).isoformat()
            summary = get_pending_cluster_summary()
            if summary.get("ready_count", 0) > 0:
                res = run_sleep_cycle()
                _AUTO_SLEEP_STATE["last_run_at"] = datetime.now(timezone.utc).isoformat()
                _AUTO_SLEEP_STATE["last_result"] = res.model_dump()
        except Exception as exc:
            _AUTO_SLEEP_STATE["last_result"] = {"status": "error", "detail": str(exc)}


@asynccontextmanager
async def lifespan(_app: FastAPI):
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


app = FastAPI(
    title="TOS - Self-Evolving Wake-Sleep Agent",
    version="3.0.0",
    description="Wake-Sleep Neuro-Symbolic Agent with Streaming SSE, Dual-Mode SFT, Hybrid RAG & AST Gatekeeper",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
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
        "version": "3.0.0",
        "ollama_base_url": ollama_url,
        "model_name": model_name,
        "pending_traces_count": len(trace_files),
        "consolidated_tools_count": len(tools),
        "hybrid_rag_enabled": True,
        "streaming_enabled": True,
        "auto_sleep_enabled": _is_auto_sleep_enabled(),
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
        except Exception:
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
    file: UploadFile = File(...),
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Upload a supported book (.pdf/.docx/.txt/.md/.epub) into data/books/ and index it."""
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

    data = await file.read()
    safe_path.write_bytes(data)
    idx_res = reindex_books(force=False)
    return {
        "uploaded": True,
        "file_name": safe_path.name,
        "size_bytes": len(data),
        "index_result": idx_res,
    }


@app.post("/api/v1/books/reindex")
def reindex_books_endpoint(
    force: bool = False,
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, Any]:
    """Scan data/books/ incrementally and index .pdf/.docx/.txt/.md/.epub books into SQLite FTS5."""
    return reindex_books(force=force)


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


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app.main:app", host=host, port=port, reload=False)
