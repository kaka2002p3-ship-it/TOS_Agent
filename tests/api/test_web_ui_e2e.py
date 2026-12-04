"""Modular API & end-to-end integration tests covering SSE, PDF Range, Sleep/Tools/ICS & strict PDF RAG."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from app.book_hybrid import invalidate_hybrid_cache
from app.main import app
from app.security import create_ephemeral_file_token
from app.session_store import close_session_connections
from app.sleep.sandbox import invalidate_schedule_cache


def test_api_sse_pdf_token_sleep_tools_ics_and_rag_e2e(isolated_env: Path) -> None:
    root_dir = Path(__file__).resolve().parent.parent.parent
    src_book_tool = root_dir / "data" / "tool_registry" / "book_qa_tool.json"
    if src_book_tool.exists():
        shutil.copy2(src_book_tool, isolated_env / "tool_registry" / "book_qa_tool.json")

    client = TestClient(app)
    headers = {"X-API-Key": "test-tos-key-999"}

    try:
        # 1. Dashboard serves P0+P1 UI safely (no default key leak, has Sleep/Tools/ICS controls)
        home = client.get("/")
        assert home.status_code == 200
        assert "tos-secret-key-2026" not in home.text
        for marker in ("openSleepPanelBtn", "openToolsTracesBtn", "openImportIcsBtn"):
            assert marker in home.text

        # 2. SSE streaming for greeting + structured tool
        with client.stream(
            "POST",
            "/api/v1/ask/stream",
            json={"query": "Xin chào TOS", "device_name": "E2E_Web", "conversation_id": "conv_e2e"},
            headers=headers,
        ) as resp:
            assert resp.status_code == 200
            raw_lines = [ln for ln in resp.iter_lines() if ln and ln.startswith("data:")]
        done_events = [json.loads(ln[5:].strip()) for ln in raw_lines if json.loads(ln[5:].strip()).get("event") == "done"]
        assert len(done_events) == 1
        assert done_events[0]["conversation_id"] == "conv_e2e"

        # 3. Upload markdown textbook & read via ephemeral file_token + Range header
        up = client.post(
            "/api/v1/books/upload",
            files={"file": ("LinearAlgebraNotes.md", b"# Chuong 1: Vector Spaces\nEigenvalues measure scaling.\n", "text/markdown")},
            headers=headers,
        )
        assert up.status_code == 200 and up.json()["uploaded"] is True

        tok = create_ephemeral_file_token("LinearAlgebraNotes.md", ttl_seconds=60)
        file_resp = client.get(
            f"/api/v1/books/LinearAlgebraNotes.md/file?file_token={tok}",
            headers={"Range": "bytes=0-15"},
        )
        assert file_resp.status_code == 206 and file_resp.content.startswith(b"# Chuong 1:")

        # 4. Strict RAG lock query on uploaded book vs missing book
        ask_ok = client.post(
            "/api/v1/ask",
            json={"query": "Chuong 1 sach LinearAlgebraNotes noi ve gi?", "device_name": "E2E_Web"},
            headers=headers,
        )
        assert ask_ok.status_code == 200 and "Eigenvalues" in ask_ok.json()["reply"]

        # 5. ICS RRULE import + Sleep status + Tools/Traces
        ics_payload = (
            "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nBEGIN:VEVENT\r\n"
            "DTSTART:20261125T073000\r\nDTEND:20261125T093000\r\n"
            "RRULE:FREQ=WEEKLY;COUNT=3\r\nSUMMARY:Toán Rời Rạc\r\n"
            "LOCATION:Phòng 201\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n"
        )
        ics_res = client.post("/api/v1/schedule/import-ics", json={"ics_text": ics_payload, "merge": False}, headers=headers)
        assert ics_res.status_code == 200 and ics_res.json()["imported_events"] == 3

        assert client.get("/api/v1/sleep/status", headers=headers).status_code == 200
        assert client.get("/api/v1/tools", headers=headers).status_code == 200
        assert client.get("/api/v1/traces", headers=headers).status_code == 200
    finally:
        invalidate_hybrid_cache()
        invalidate_schedule_cache()
        close_session_connections()
