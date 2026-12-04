"""API & integration tests for SkillRouter, 5 Domain Skills, AnotherMeWatcher, FastAPI Linger endpoints & Web UI."""

from __future__ import annotations

from pathlib import Path

import openpyxl
import pytest
from fastapi.testclient import TestClient

from app.core.approval_queue import ApprovalQueue
from app.core.skill_router import SkillRouter
from app.main import app
from app.memory.db_manager import close_linger_connections, upsert_wiki_page
from app.memory.dreaming import DreamingEngine
from app.proactive_watcher import AnotherMeWatcher
from app.session_store import close_session_connections


def test_skill_router_selects_max_two_relevant_skills() -> None:
    router = SkillRouter()
    all_skills = router.list_skills()
    names = {s.name for s in all_skills}
    assert {"swe_dev", "research_kb", "local_data_ops", "project_orchestrator", "info_digest"}.issubset(names)

    swe_pick = router.route("sửa bug python và chạy pytest diff cho code", max_skills=2)
    assert 1 <= len(swe_pick) <= 2
    assert swe_pick[0].name == "swe_dev"

    data_pick = router.route("phân tích file excel xlsx và csv thống kê", max_skills=2)
    assert 1 <= len(data_pick) <= 2
    assert data_pick[0].name == "local_data_ops"

    casual_pick = router.route("hôm nay trời đẹp quá", max_skills=2)
    assert casual_pick == []

    compact = router.build_compact_tool_prompt("truy vấn wiki và sách giáo trình", max_skills=2)
    assert len(compact) < 900


def test_all_five_domain_skills_and_watcher(isolated_env: Path) -> None:
    try:
        router = SkillRouter()

        # 1. swe_dev (scan, read, propose_code_patch -> ApprovalQueue without mutating disk, diagnostic)
        scan_res = router.execute_skill_tool("swe_dev", "scan_project_tree", {"subdir": "app/contracts", "max_depth": 2})
        assert scan_res["ok"] is True
        assert any("agent_contracts.py" in p for p in scan_res["files"])

        chunk_res = router.execute_skill_tool(
            "swe_dev",
            "read_file_chunk",
            {"rel_path": "app/contracts/agent_contracts.py", "start_line": 1, "end_line": 35},
        )
        assert chunk_res["ok"] is True
        assert "SubAgentRole" in chunk_res["content"]

        # Propose patch on an isolated test file inside workspace_test? Better use real file check without approving
        patch_res = router.execute_skill_tool(
            "swe_dev",
            "propose_code_patch",
            {
                "rel_path": "workspace/team.md",
                "target_snippet": "TOS Orchestrator",
                "replacement_snippet": "TOS Orchestrator Verified",
                "reason": "Test patch queue without writing disk",
            },
        )
        assert patch_res["queued_for_approval"] is True
        assert "TOS Orchestrator Verified" in patch_res["diff_preview"]
        assert ApprovalQueue().resolve_ticket(patch_res["ticket_id"], approve=False)["applied"] is False

        diag_res = router.execute_skill_tool(
            "swe_dev",
            "run_safe_diagnostic",
            {"command": "py_compile", "target": "app/contracts/agent_contracts.py"},
        )
        assert diag_res["ok"] is True

        # 2. research_kb (Tier 1 wiki_fts + [[slug]] + Tier 2 book_rag)
        upsert_wiki_page(
            slug="lagrange-note",
            title="Nhân tử Lagrange",
            content_md="Phương pháp tối ưu có ràng buộc cho [[hoc-may-chinh-xac]].",
            category="study",
        )
        upsert_wiki_page(
            slug="hoc-may-chinh-xac",
            title="Giải thuật tối ưu hóa",
            content_md="Trang tham khảo phương pháp gradient và điều kiện KKT.",
            category="study",
        )
        kb_res = router.execute_skill_tool(
            "research_kb",
            "query_knowledge_2tier",
            {"query": "Nhân tử Lagrange", "top_k": 3},
        )
        assert kb_res["ok"] is True
        assert len(kb_res["tier1_wiki_hits"]) >= 1
        assert any(p["slug"] == "hoc-may-chinh-xac" for p in kb_res["linked_wiki_pages"])

        # 3. local_data_ops (CSV & XLSX offline analysis via host loader + IsolatedRunner)
        uploads_dir = isolated_env / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        (uploads_dir / "scores.csv").write_text("mon,diem\nToan,8.5\nTin,9.5\n", encoding="utf-8")

        csv_res = router.execute_skill_tool(
            "local_data_ops",
            "analyze_tabular_file",
            {
                "file_name": "scores.csv",
                "analysis_code": "def analyze(rows):\n    return round(sum(float(r['diem']) for r in rows) / len(rows), 2)\n",
                "base_subdir": "uploads",
            },
        )
        assert csv_res["ok"] is True
        assert csv_res["result"] == 9.0

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(["item", "cost"])
        ws.append(["A", 100])
        ws.append(["B", 250])
        xlsx_path = uploads_dir / "costs.xlsx"
        wb.save(xlsx_path)
        wb.close()

        xlsx_res = router.execute_skill_tool(
            "local_data_ops",
            "analyze_tabular_file",
            {
                "file_name": "costs.xlsx",
                "analysis_code": "def analyze(rows):\n    return sum(int(r['cost']) for r in rows)\n",
                "base_subdir": "uploads",
            },
        )
        assert xlsx_res["ok"] is True
        assert xlsx_res["result"] == 350

        # 4. project_orchestrator
        orch_res = router.execute_skill_tool(
            "project_orchestrator",
            "sync_team_plan",
            {"goal": "Nghiên cứu tài liệu môn học máy", "trigger_execution": True},
        )
        assert orch_res["ok"] is True
        assert Path(orch_res["team_md_path"]).exists()
        assert orch_res["execution_summary"]["executed"] >= 1

        # 5. info_digest & AnotherMeWatcher obeying Dreaming pushback rules
        dreaming = DreamingEngine()
        dreaming.record_interaction("proactive_notice", "schedule", "Bỏ qua 1", user_reaction="ignored")
        dreaming.record_interaction("proactive_notice", "schedule", "Bỏ qua 2", user_reaction="rejected")
        dreaming.consolidate_behavioral_rules(min_signals=2)

        digest_res = router.execute_skill_tool("info_digest", "compile_sleep_digest", {"max_items": 8})
        assert digest_res["ok"] is True
        assert "schedule" in digest_res["filtered_topics"]

        watch_res = AnotherMeWatcher().run_watch_cycle()
        assert watch_res["status"] == "completed"
        assert "schedule" in watch_res["suppressed_topics"]
    finally:
        close_linger_connections()
        close_session_connections()


def test_linger_rest_endpoints_and_web_ui(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    headers = {"X-API-Key": "test-tos-key-999"}
    try:
        with TestClient(app) as client:
            # Unauthorized guard
            assert client.get("/api/v1/approvals/pending").status_code == 401
            assert client.get("/api/v1/skills").status_code == 401

            # Health includes Linger metadata
            h = client.get("/api/v1/health")
            assert h.status_code == 200
            h_json = h.json()
            assert h_json["version"] == "3.2.0"
            assert h_json["active_skills_count"] >= 5
            assert "scheduler_stats" in h_json

            # Skills list & route <= 2
            s_res = client.get("/api/v1/skills", headers=headers)
            assert s_res.status_code == 200 and s_res.json()["count"] >= 5

            r_res = client.post(
                "/api/v1/skills/route",
                headers=headers,
                json={"query": "phân tích csv excel và sửa code", "max_skills": 2},
            )
            assert r_res.status_code == 200
            assert 1 <= r_res.json()["selected_count"] <= 2

            # Direct rule + reaction + wiki search + sleep/linger
            dr_res = client.post(
                "/api/v1/memory/rules/direct",
                headers=headers,
                json={"rule_key": "style", "rule_text": "Trả lời ngắn gọn kèm ví dụ Python."},
            )
            assert dr_res.status_code == 200 and dr_res.json()["saved"] is True

            rules_res = client.get("/api/v1/memory/rules", headers=headers)
            assert rules_res.status_code == 200 and rules_res.json()["count"] >= 1

            react_res = client.post(
                "/api/v1/interactions/react",
                headers=headers,
                json={
                    "event_type": "proactive_notice",
                    "topic_key": "ads_topic",
                    "summary": "Không quan tâm",
                    "user_reaction": "rejected",
                },
            )
            assert react_res.status_code == 200

            # Team delegation
            del_res = client.post(
                "/api/v1/tasks/delegate",
                headers=headers,
                json={"goal": "Kiểm tra tiến độ học tập", "execute_background": False},
            )
            assert del_res.status_code == 200 and del_res.json()["delegated"] is True
            assert client.get("/api/v1/team", headers=headers).status_code == 200

            # Trigger Linger Sleep & verify wiki populated
            sl_res = client.post("/api/v1/sleep/linger", headers=headers)
            assert sl_res.status_code == 200 and sl_res.json()["status"] == "completed"
            wiki_res = client.get("/api/v1/memory/wiki?limit=10", headers=headers)
            assert wiki_res.status_code == 200 and wiki_res.json()["count"] >= 1
            first_slug = wiki_res.json()["pages"][0]["slug"]
            slug_res = client.get(f"/api/v1/memory/wiki/{first_slug}", headers=headers)
            assert slug_res.status_code == 200 and slug_res.json()["page"]["slug"] == first_slug
            assert client.get("/api/v1/memory/wiki/nonexistent-slug-xyz", headers=headers).status_code == 404

            # Wake slash-command skill bridge (/approvals, /skills, /wiki, /team)
            for q_cmd, expected_tool in (
                ("/approvals", "linger_approvals"),
                ("/skills excel", "skill_router"),
                ("/wiki Tổng hợp", "research_kb"),
                ("/team Kiểm tra slash", "project_orchestrator"),
            ):
                ask_r = client.post("/api/v1/ask", headers=headers, json={"query": q_cmd})
                assert ask_r.status_code == 200
                assert ask_r.json()["tool_used"] == expected_tool

            # Web UI has all Linger controls & zero hardcoded secret
            ui = client.get("/")
            assert ui.status_code == 200
            for marker in (
                "openApprovalsPanelBtn",
                "openWikiRulesPanelBtn",
                "openTeamPlanPanelBtn",
                "triggerLingerSleepNowBtn",
                "sendReactionSignal",
                "/api/v1/skills",
                "scheduler_stats",
            ):
                assert marker in ui.text
            assert "tos-secret-key-2026" not in ui.text

            # Phase 2/3 split static assets must load offline with zero CDN / hardcoded secrets
            assert "/static/css/app.css" in ui.text
            for asset_path in (
                "/static/css/app.css",
                "/static/js/core.js",
                "/static/js/chat.js",
                "/static/js/modals.js",
                "/static/js/linger.js",
            ):
                asset_resp = client.get(asset_path)
                assert asset_resp.status_code == 200
                assert "tos-secret-key-2026" not in asset_resp.text
                assert "?api_key=" not in asset_resp.text
                assert "https://cdn." not in asset_resp.text
            linger_js = client.get("/static/js/linger.js").text
            assert "openWikiReportModal" in linger_js and "refreshTeamPlanPanel" in linger_js

            # OCR #1 & #2: POST /api/v1/ocr endpoint + UI attachment/Ctrl+V markers
            import io
            from PIL import Image

            assert "ocrImageBtn" in ui.text and "/api/v1/ocr" in ui.text and "ocrPreviewBar" in ui.text
            chat_js = client.get("/static/js/chat.js").text
            assert "processOcrImageFile" in chat_js and "paste" in chat_js

            assert client.post("/api/v1/ocr", files={"file": ("a.png", b"123", "image/png")}).status_code == 401
            bad_ocr = client.post(
                "/api/v1/ocr",
                headers=headers,
                files={"file": ("bad.txt", b"hello", "text/plain")},
            )
            assert bad_ocr.status_code == 400

            monkeypatch.setenv("TOS_MAX_OCR_IMAGE_BYTES", "64")
            big_ocr = client.post(
                "/api/v1/ocr",
                headers=headers,
                files={"file": ("big.png", b"X" * 128, "image/png")},
            )
            assert big_ocr.status_code == 413

            monkeypatch.delenv("TOS_MAX_OCR_IMAGE_BYTES", raising=False)
            img = Image.new("RGB", (240, 80), color=(255, 255, 255))
            img_buf = io.BytesIO()
            img.save(img_buf, format="PNG")
            monkeypatch.setattr(
                "app.main.extract_text_from_image_bytes",
                lambda _b, mode="vi": {
                    "ok": True,
                    "text": "Học máy ứng dụng",
                    "lines": ["Học máy ứng dụng"],
                    "engine": "rapidocr+vietocr",
                    "mode": mode,
                    "box_count": 1,
                    "char_count": 16,
                    "duration_ms": 12.5,
                },
            )
            ok_ocr = client.post(
                "/api/v1/ocr?mode=vi",
                headers=headers,
                files={"file": ("sample.png", img_buf.getvalue(), "image/png")},
            )
            assert ok_ocr.status_code == 200
            ocr_json = ok_ocr.json()
            assert ocr_json["ok"] is True
            assert ocr_json["engine"] == "rapidocr+vietocr"
            assert ocr_json["text"] == "Học máy ứng dụng"

            # F4: Upload CSV/XLSX/JSON + size limit + file list
            bad_ext = client.post(
                "/api/v1/data/upload",
                headers=headers,
                files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
            )
            assert bad_ext.status_code == 400

            good_csv = client.post(
                "/api/v1/data/upload",
                headers=headers,
                files={"file": ("sales_2026.csv", b"region,amount\nHN,150\nHCM,250\n", "text/csv")},
            )
            assert good_csv.status_code == 200
            assert good_csv.json()["file_name"] == "sales_2026.csv"

            files_res = client.get("/api/v1/data/files", headers=headers)
            assert files_res.status_code == 200
            assert any(item["file_name"] == "sales_2026.csv" for item in files_res.json()["files"])

            monkeypatch.setenv("TOS_MAX_TABULAR_UPLOAD_BYTES", "64")
            big_csv = client.post(
                "/api/v1/data/upload",
                headers=headers,
                files={"file": ("big.csv", b"a,b\n" + b"1,2\n" * 40, "text/csv")},
            )
            assert big_csv.status_code == 413

            # F3: EventBus recent + SSE /api/v1/notifications/stream (X-API-Key header protected)
            from app.core.event_bus import get_event_bus

            assert client.get("/api/v1/notifications/stream?once=true").status_code == 401
            bus = get_event_bus()
            bus.clear()
            bus.publish({"topic_key": "schedule", "message": "Hôm nay có môn Học máy lúc 13:00."})

            recent_res = client.get("/api/v1/notifications/recent", headers=headers)
            assert recent_res.status_code == 200
            assert any("Học máy" in n["message"] for n in recent_res.json()["notifications"])

            sse_res = client.get("/api/v1/notifications/stream?once=true&include_recent=true", headers=headers)
            assert sse_res.status_code == 200
            assert "text/event-stream" in sse_res.headers.get("content-type", "")
            assert "event: proactive_notice" in sse_res.text
            assert "Học máy" in sse_res.text
            bus.clear()
    finally:
        close_linger_connections()
        close_session_connections()
