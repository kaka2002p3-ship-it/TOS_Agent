"""Unit tests for Linger contracts, SQLite schema_v2 + FTS5, Dreaming, WikiSynthesizer, Scheduler, IsolatedRunner & ApprovalQueue."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from pathlib import Path

import pytest

from app.contracts.agent_contracts import SubAgentRole, TaskContract, TaskStatus, TeamPlanState
from app.core.approval_queue import ApprovalQueue
from app.core.isolated_runner import IsolatedRunner
from app.core.scheduler import PRIORITY_SLEEP_BACKGROUND, PRIORITY_USER_CHAT, OllamaPriorityScheduler
from app.memory.db_manager import (
    close_linger_connections,
    init_linger_db,
    search_wiki_fts,
    upsert_wiki_page,
)
from app.memory.dreaming import DreamingEngine
from app.memory.wiki_synthesizer import WikiSynthesizer
from app.session_store import append_chat_message, close_session_connections


def test_schema_v2_wiki_fts_triggers_and_links(isolated_env: Path) -> None:
    try:
        db_path = init_linger_db()
        assert db_path.exists()
        assert db_path.parent == isolated_env

        upsert_wiki_page(
            slug="hoc-may-svm",
            title="Tổng quan Support Vector Machine",
            content_md="Thuật toán SVM tối đa hóa biên phân cách. Xem thêm [[toi-uu-lagrange]].",
            category="study",
        )
        hits = search_wiki_fts("biên phân cách")
        assert len(hits) == 1
        assert hits[0]["slug"] == "hoc-may-svm"
        assert "toi-uu-lagrange" in hits[0]["links"]

        # Update trigger keeps FTS5 in sync
        upsert_wiki_page(
            slug="hoc-may-svm",
            title="Support Vector Machine Kernel Trick",
            content_md="Bổ sung hàm nhân RBF Gaussian.",
            category="study",
        )
        assert len(search_wiki_fts("RBF Gaussian")) == 1
        assert len(search_wiki_fts("biên phân cách")) == 0
    finally:
        close_linger_connections()


def test_dreaming_implicit_and_direct_rules(isolated_env: Path) -> None:
    try:
        engine = DreamingEngine()
        # 2 rejected/ignored -> implicit_pushback
        engine.record_interaction("proactive_notice", "schedule_spam", "Nhắc lịch 1", user_reaction="rejected")
        engine.record_interaction("proactive_notice", "schedule_spam", "Nhắc lịch 2", user_reaction="ignored")
        # 2 expedited -> implicit_expedite
        engine.record_interaction("briefing", "exam_deadline", "Hạn nộp bài", user_reaction="expedited")
        engine.record_interaction("briefing", "exam_deadline", "Lịch thi", user_reaction="expedited")
        # Direct preference
        engine.record_direct_preference("concise_vi", "Luôn trả lời súc tích dưới 5 gạch đầu dòng.")

        summary = engine.consolidate_behavioral_rules(min_signals=2)
        assert summary["rules_updated"] >= 2
        assert "schedule_spam" in engine.get_suppressed_topics()

        prompt_addendum = engine.get_active_rules_prompt(max_rules=10)
        assert "schedule_spam" in prompt_addendum
        assert "exam_deadline" in prompt_addendum
        assert len(prompt_addendum) <= 950

        # Accepted signals outweigh pushback -> decay/deactivate pushback rule
        for idx in range(3):
            engine.record_interaction("proactive_notice", "schedule_spam", f"Accepted {idx}", user_reaction="accepted")
        engine.consolidate_behavioral_rules(min_signals=2, window_hours=24)
        assert "schedule_spam" not in engine.get_suppressed_topics()
    finally:
        close_linger_connections()


def test_wiki_synthesizer_offline_builds_linked_pages(isolated_env: Path) -> None:
    try:
        append_chat_message(
            conversation_id="conv-wiki-test",
            device_name="test-device",
            query="Ôn tập chương 2 học máy",
            reply="Đã tóm tắt hồi quy tuyến tính.",
            mode="consolidated_tool",
            tool_used="book_qa_tool",
            latency_ms=4,
        )
        res = WikiSynthesizer().synthesize_recent(use_llm=False, max_conversations=5)
        assert res["status"] == "completed"
        assert res["pages_written"] >= 2
        hits = search_wiki_fts("Tổng hợp Tri thức")
        assert len(hits) >= 1
    finally:
        close_linger_connections()
        close_session_connections()


def test_scheduler_priority_preemption_sync_and_async() -> None:
    sched = OllamaPriorityScheduler()
    order: list[str] = []
    blocker_started = threading.Event()

    def hold_gpu_briefly() -> None:
        with sched.acquire_sync(priority=PRIORITY_SLEEP_BACKGROUND, label="bg_init"):
            blocker_started.set()
            time.sleep(0.08)
            assert sched.yield_if_high_priority(PRIORITY_SLEEP_BACKGROUND) is True
            order.append("init")

    def p2_worker() -> None:
        blocker_started.wait(timeout=2.0)
        with sched.acquire_sync(priority=PRIORITY_SLEEP_BACKGROUND, label="p2_worker"):
            order.append("p2")

    def p0_user() -> None:
        blocker_started.wait(timeout=2.0)
        time.sleep(0.02)
        with sched.acquire_sync(priority=PRIORITY_USER_CHAT, label="p0_user"):
            order.append("p0")

    t_init = threading.Thread(target=hold_gpu_briefly)
    t_p2 = threading.Thread(target=p2_worker)
    t_p0 = threading.Thread(target=p0_user)
    t_init.start()
    t_p2.start()
    t_p0.start()
    t_init.join(timeout=3.0)
    t_p2.join(timeout=3.0)
    t_p0.join(timeout=3.0)

    assert order == ["init", "p0", "p2"]

    async def _check_async() -> None:
        async with sched.acquire_async(priority=PRIORITY_USER_CHAT, label="async_p0"):
            assert sched.get_stats()["busy"] is True

    asyncio.run(_check_async())
    assert sched.get_stats()["busy"] is False


def test_isolated_runner_blocks_malicious_ast_and_kills_timeout() -> None:
    runner = IsolatedRunner()

    unsafe = runner.run_python_code(
        python_code="import os\ndef exploit():\n    return os.getcwd()\n",
        function_name="exploit",
        arguments={},
    )
    assert unsafe.ok is False
    assert unsafe.failure is not None
    assert unsafe.failure.error_type == "SecurityViolationError"

    dunder = runner.run_python_code(
        python_code="def hack():\n    return ().__class__.__mro__\n",
        function_name="hack",
        arguments={},
    )
    assert dunder.ok is False
    assert dunder.failure is not None
    assert "d_under" not in dunder.failure.safe_message

    valid = runner.run_python_code(
        python_code="def total_score(items):\n    return sum(items)\n",
        function_name="total_score",
        arguments={"items": [7.5, 8.5, 9.0]},
    )
    assert valid.ok is True
    assert valid.result == 25.0

    infinite = runner.run_python_code(
        python_code="def spin():\n    while True:\n        pass\n",
        function_name="spin",
        arguments={},
        timeout_sec=0.5,
        max_ops=50_000_000,
    )
    assert infinite.ok is False
    assert infinite.failure is not None

    blocked_cmd = runner.run_whitelisted_diagnostic("rm -rf /", target="app")
    assert blocked_cmd.ok is False
    assert blocked_cmd.failure is not None
    assert blocked_cmd.failure.error_type == "SecurityViolationError"


def test_approval_queue_and_team_plan_roundtrip(isolated_env: Path) -> None:
    try:
        fake_repo = isolated_env / "repo"
        fake_repo.mkdir(parents=True, exist_ok=True)
        target_py = fake_repo / "sample.py"
        target_py.write_text("VALUE = 1\n", encoding="utf-8")

        queue = ApprovalQueue(project_root=fake_repo)
        t_reject = queue.create_ticket(
            action_type="code_patch",
            summary="Đề xuất bị từ chối",
            target_path="sample.py",
            diff_preview="-VALUE = 1\n+VALUE = 99",
            payload={"target_rel_path": "sample.py", "new_content": "VALUE = 99\n"},
        )
        res_rej = queue.resolve_ticket(t_reject.ticket_id, approve=False)
        assert res_rej["applied"] is False
        assert target_py.read_text(encoding="utf-8") == "VALUE = 1\n"

        t_approve = queue.create_ticket(
            action_type="code_patch",
            summary="Đề xuất được duyệt",
            target_path="sample.py",
            diff_preview="-VALUE = 1\n+VALUE = 2",
            payload={"target_rel_path": "sample.py", "new_content": "VALUE = 2\n"},
        )
        res_app = queue.resolve_ticket(t_approve.ticket_id, approve=True)
        assert res_app["applied"] is True
        assert target_py.read_text(encoding="utf-8") == "VALUE = 2\n"

        # TOCTOU check: proposing patch against VALUE = 2, then mutating disk externally -> must refuse apply
        stale_ticket = queue.create_ticket(
            action_type="code_patch",
            summary="Stale patch",
            target_path="sample.py",
            diff_preview="-VALUE = 2\n+VALUE = 3",
            payload={
                "target_rel_path": "sample.py",
                "new_content": "VALUE = 3\n",
                "base_sha256": hashlib.sha256(b"VALUE = 2\n").hexdigest(),
            },
        )
        target_py.write_text("VALUE = 999\n", encoding="utf-8")
        with pytest.raises(ValueError, match="TOCTOU conflict"):
            queue.resolve_ticket(stale_ticket.ticket_id, approve=True)
        assert target_py.read_text(encoding="utf-8") == "VALUE = 999\n"

        plan = TeamPlanState(
            plan_id="plan-abc",
            goal="Kiểm thử đồng bộ Markdown",
            tasks=[
                TaskContract(
                    task_id="t1",
                    title="Kiểm tra RAG",
                    role=SubAgentRole.RESEARCHER,
                    objective="Truy vấn giáo trình",
                    status=TaskStatus.COMPLETED,
                )
            ],
        )
        team_md = isolated_env / "workspace" / "team.md"
        plan.save_to_file(team_md)
        reloaded = TeamPlanState.load_from_file(team_md)
        assert reloaded.plan_id == "plan-abc"
        assert len(reloaded.tasks) == 1
        assert reloaded.tasks[0].status == TaskStatus.COMPLETED
    finally:
        close_linger_connections()


def test_new_missing_book_query_not_mislabeled_as_memory_followup(isolated_env: Path) -> None:
    """Asking about a different/missing book after a prior book query must NOT get [Memory Follow-up:] prefix."""
    import shutil
    from app.book_rag import reindex_books
    from app.schemas import AskRequest
    from app.wake_engine import clear_session_memory, process_ask

    repo_tool = Path(__file__).resolve().parent.parent.parent / "data" / "tool_registry" / "book_qa_tool.json"
    shutil.copy2(repo_tool, isolated_env / "tool_registry" / "book_qa_tool.json")
    books_dir = isolated_env / "books"
    books_dir.mkdir(parents=True, exist_ok=True)
    (books_dir / "GT Hoc may.txt").write_text(
        "# Chuong 1: Tong quan\n1.1 Khai niem hoc may va cay quyet dinh.\n",
        encoding="utf-8",
    )
    reindex_books(force=True)

    dev = "BookSwitch_Check_Dev"
    clear_session_memory(dev)
    try:
        r1 = process_ask(AskRequest(query="Trong sách GT Hoc may chương 1 nói gì?", device_name=dev))
        assert r1.tool_used == "book_qa_tool"

        r2 = process_ask(AskRequest(query="trong sách Giải tích 2 chương 1 nói về gì?", device_name=dev))
        assert r2.tool_used == "book_qa_tool"
        assert "[Memory Follow-up:" not in r2.reply
        assert "Không tìm thấy" in r2.reply

        r3 = process_ask(AskRequest(query="Trong sách Giải tích 2 chương 4 có định lý nào?", device_name=dev, deep_mode=True))
        assert r3.tool_used == "book_qa_tool"
        assert "Không tìm thấy" in r3.reply
    finally:
        clear_session_memory(dev)
        close_session_connections()


def test_phase1_book_rag_code_guardrail_resolver_and_router(isolated_env: Path) -> None:
    """
    Verify Phase 1 Book RAG fixes:
      - `.melt()` / `.quantum_warp()` / `SuperQuantumSort()` absent from locked book must refuse honestly.
      - Router must not let `lap trinh` steal explicit book queries (`Chương 1 sách Lập trình Rust nói gì?`).
      - `C++` is preserved cleanly (`Lập trình C++`).
      - Generic single word `"python"` must not false-lock `"Sách Lập trình Python nâng cao..."`.
    """
    import shutil
    from app.book_rag import query_books, reindex_books
    from app.rag.book_resolver import detect_book_filter_from_query
    from app.schemas import AskRequest
    from app.session_store import close_session_connections
    from app.wake.router import normalize_intent_signature
    from app.wake_engine import clear_session_memory, process_ask

    repo_tool = Path(__file__).resolve().parent.parent.parent / "data" / "tool_registry" / "book_qa_tool.json"
    shutil.copy2(repo_tool, isolated_env / "tool_registry" / "book_qa_tool.json")
    books_dir = isolated_env / "books"
    books_dir.mkdir(parents=True, exist_ok=True)
    (books_dir / "GT Hoc may.txt").write_text(
        "# Chuong 1: Tong quan Hoc may\n"
        "1.1 Cay quyet dinh su dung Entropy va Gini de chia nhanh du lieu.\n",
        encoding="utf-8",
    )
    (books_dir / "Hands-On Data Preprocessing in Python.txt").write_text(
        "# Chapter 1: Pandas Basics\n"
        "Use DataFrame.melt() to unpivot wide tables into long format cleanly.\n",
        encoding="utf-8",
    )
    reindex_books(force=True)

    dev = "Phase1_BookGuardrail_Dev"
    clear_session_memory(dev)
    try:
        # 1. `.melt()` asked against GT Hoc may must refuse honestly (no book leakage, no title-anchor bypass)
        rag_melt_ml = query_books("Trong sách GT Hoc may, hàm .melt() dùng để làm gì?", book_filter="GT Hoc may")
        assert rag_melt_ml["found"] is False

        # 2. Fake code functions in real Hands-On book must refuse cleanly
        rag_fake_dot = query_books(
            "Trong sách Hands-On Data Preprocessing, hàm .quantum_warp() dùng để làm gì?",
            book_filter="Hands-On Data Preprocessing in Python",
        )
        assert rag_fake_dot["found"] is False
        rag_fake_camel = query_books(
            "Trong sách Hands-On Data Preprocessing, thuật toán SuperQuantumSort() hoạt động sao?",
            book_filter="Hands-On Data Preprocessing in Python",
        )
        assert rag_fake_camel["found"] is False

        # 3. Router & resolver edge cases: Rust / C++ / Python nâng cao
        assert normalize_intent_signature("Chương 1 sách Lập trình Rust nói gì?") == "book_qa_tool"
        r_rust = process_ask(AskRequest(query="Chương 1 sách Lập trình Rust nói gì?", device_name=dev))
        assert r_rust.tool_used == "book_qa_tool"
        assert "Không tìm thấy" in r_rust.reply

        cpp_filter = detect_book_filter_from_query("Trong sách Lập trình C++ nói gì về con trỏ?")
        assert "c++" in cpp_filter.lower()
        r_cpp = process_ask(AskRequest(query="Trong sách Lập trình C++ nói gì về con trỏ?", device_name=dev))
        assert r_cpp.tool_used == "book_qa_tool"
        assert "Không tìm thấy" in r_cpp.reply

        r_py_adv = process_ask(AskRequest(query="Sách Lập trình Python nâng cao có chương nào?", device_name=dev))
        assert r_py_adv.tool_used == "book_qa_tool"
        assert "Không tìm thấy cuốn sách" in r_py_adv.reply
        assert "unpivot" not in r_py_adv.reply and "Chapter 1" not in r_py_adv.reply
    finally:
        clear_session_memory(dev)
        close_session_connections()


def test_phase1_watcher_digest_utc7_dedup_and_wiki_messages(isolated_env: Path) -> None:
    """
    Verify UTC+7 schedule fields (`mon_hoc`, `thoi_gian`, `phong_hoc`), full class list,
    cross-cycle watcher deduplication, event_bus publishing, and WikiSynthesizer message extraction.
    """
    from datetime import datetime, timedelta, timezone
    from app.core.event_bus import get_event_bus
    from app.core.skill_router import get_skill_router
    from app.memory.db_manager import close_linger_connections
    from app.memory.wiki_synthesizer import WikiSynthesizer
    from app.proactive_watcher import AnotherMeWatcher
    from app.session_store import close_session_connections, create_conversation
    from app.sleep.sandbox import _SCHEDULE_CACHE

    bus = get_event_bus()
    bus.clear()
    _SCHEDULE_CACHE["key"] = None
    _SCHEDULE_CACHE["items"] = []

    today_vn = datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d")
    (isolated_env / "schedule.json").write_text(
        json.dumps(
            [
                {
                    "ngay_hoc": today_vn,
                    "ngay_hoc_vn": today_vn,
                    "mon_hoc": "Học máy ứng dụng",
                    "thoi_gian": "Ca sáng (Tiết 1-3)",
                    "phong_hoc": "A2.401",
                },
                {
                    "ngay_hoc": today_vn,
                    "ngay_hoc_vn": today_vn,
                    "mon_hoc": "Xử lý ngôn ngữ tự nhiên",
                    "thoi_gian": "Ca chiều (Tiết 6-8)",
                    "phong_hoc": "C5.302",
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    try:
        watcher = AnotherMeWatcher()
        cycle1 = watcher.run_watch_cycle()
        assert cycle1["status"] == "completed"
        sched_notices = [n for n in cycle1["notices"] if n["topic_key"] == "schedule"]
        assert len(sched_notices) == 1
        assert "Học máy ứng dụng" in sched_notices[0]["message"]
        assert "Xử lý ngôn ngữ tự nhiên" in sched_notices[0]["message"]
        assert "Ca chiều (Tiết 6-8)" in sched_notices[0]["message"]
        assert any("Học máy ứng dụng" in e["message"] for e in bus.recent(limit=10))

        # Second cycle same day deduplicates identical schedule notice
        cycle2 = watcher.run_watch_cycle()
        assert [n for n in cycle2["notices"] if n["topic_key"] == "schedule"] == []

        # InfoDigest renders full mon_hoc / thoi_gian / phong_hoc rows
        digest_res = get_skill_router().execute_skill_tool("info_digest", "compile_sleep_digest", {"max_items": 10})
        assert digest_res["ok"] is True
        digest_md = digest_res["page"]["content_md"]
        assert "Học máy ứng dụng" in digest_md
        assert "Xử lý ngôn ngữ tự nhiên" in digest_md
        assert "C5.302" in digest_md

        # WikiSynthesizer extracts real masked conversation turns (not just title metadata)
        create_conversation(device_name="Web_Chat", title="Ôn thi Học máy", conversation_id="conv_wiki_real_1")
        append_chat_message(
            conversation_id="conv_wiki_real_1",
            device_name="Web_Chat",
            query="Số điện thoại thầy là 0912345678, Entropy trong cây quyết định tính sao?",
            reply="Entropy đo mức độ hỗn loạn của nhãn theo công thức Shannon.",
            mode="react_reasoning",
            tool_used="tutor_llm",
            latency_ms=120,
        )
        wiki_res = WikiSynthesizer().synthesize_recent(use_llm=False, max_conversations=5)
        assert wiki_res["status"] == "completed"
        conv_pages = [p for p in wiki_res["pages"] if p["slug"] == "topic-conv-wiki-real-1"]
        assert len(conv_pages) == 1
        md = conv_pages[0]["content_md"]
        assert "Entropy đo mức độ hỗn loạn" in md
        assert "0912345678" not in md
    finally:
        bus.clear()
        close_linger_connections()
        close_session_connections()


def test_phase3_orchestrator_data_analyst_objective_and_multipass_depends(isolated_env: Path) -> None:
    """Verify F4 objective-targeted tabular file selection and out-of-order `depends_on` resolution."""
    from app.contracts.agent_contracts import TaskStatus
    from app.core.orchestrator import TeamOrchestrator
    from app.memory.db_manager import close_linger_connections

    uploads_dir = isolated_env / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    (uploads_dir / "alpha.csv").write_text("item,qty\na,1\n", encoding="utf-8")
    (uploads_dir / "doanh_thu_q4.csv").write_text(
        "nhom,tien\nBan_hang,100\nBan_hang,200\nDich_vu,300\n",
        encoding="utf-8",
    )

    try:
        orch = TeamOrchestrator()
        plan = orch.create_or_update_plan(
            goal="Phân tích doanh_thu_q4.csv rồi tổng hợp Digest",
            tasks=[
                {
                    "task_id": "t-digest",
                    "title": "Tổng hợp kết quả sau phân tích",
                    "role": "DIGEST_WRITER",
                    "objective": "Ghi digest",
                    "depends_on": ["t-analyst"],
                },
                {
                    "task_id": "t-analyst",
                    "title": "Phân tích bảng doanh thu Q4",
                    "role": "DATA_ANALYST",
                    "objective": "Phân tích doanh_thu_q4.csv tính tổng tien theo nhom",
                },
            ],
        )
        exec_res = orch.execute_plan_background(plan.plan_id)
        assert exec_res["executed"] == 2
        by_id = {t["task_id"]: t for t in exec_res["tasks"]}
        assert by_id["t-analyst"]["status"] == TaskStatus.COMPLETED.value
        assert by_id["t-digest"]["status"] == TaskStatus.COMPLETED.value
        summary = by_id["t-analyst"]["result_summary"]
        assert "doanh_thu_q4.csv" in summary
        assert "600.0" in summary
        assert by_id["t-analyst"]["result_detail_md"] and "600.0" in by_id["t-analyst"]["result_detail_md"]
        assert by_id["t-digest"]["report_slug"] and by_id["t-digest"]["result_detail_md"]

        # Check word-boundary truncation and RESEARCHER detail report persistence in Wiki
        from app.core.orchestrator import _truncate_words

        truncated = _truncate_words("Nghiên cứu kiến thức về cây quyết định, Entropy và xử lý dữ liệu khuyết thiếu trong giáo trình Học máy", 90)
        assert not truncated.endswith("t...")
        assert truncated.endswith("...")
        res_plan = orch.create_or_update_plan(goal="Nghiên cứu cây quyết định trong giáo trình Học máy")
        assert len(res_plan.tasks) == 2
        res_exec = orch.execute_plan_background(res_plan.plan_id)
        t1 = next(t for t in res_exec["tasks"] if t["task_id"] == "task-1")
        assert t1["report_slug"] and t1["report_slug"].startswith("research-report-")
        assert "Tầng 1" in t1["result_detail_md"] and "Tầng 2" in t1["result_detail_md"]
    finally:
        close_linger_connections()


def test_unquoted_vietnamese_slug_and_word_count_extractors() -> None:
    """Verify unquoted natural-language slug and word-count queries strip command prefixes cleanly."""
    from app.wake.extractors import _extract_quoted_or_tail_text, _solve_react_deterministic

    assert _extract_quoted_or_tail_text("tạo slug cho tiêu đề Hệ Thống AI Cục Bộ 2026") == "Hệ Thống AI Cục Bộ 2026"
    assert _extract_quoted_or_tail_text("đếm số từ trong câu Xin chào trợ lý TOS") == "Xin chào trợ lý TOS"
    assert _extract_quoted_or_tail_text('tạo slug cho: "Hệ Thống AI"') == "Hệ Thống AI"
    assert _extract_quoted_or_tail_text("Đếm từ: Xin chào thế giới") == "Xin chào thế giới"
    assert _extract_quoted_or_tail_text("It's a dog's life") == "It's a dog's life"

    _, slug_reply = _solve_react_deterministic(
        "chuan_hoa_slug_url",
        "tạo slug cho tiêu đề Hệ Thống AI Cục Bộ 2026",
    )
    assert "he-thong-ai-cuc-bo-2026" in slug_reply
    assert "tao-slug" not in slug_reply

    _, wc_reply = _solve_react_deterministic(
        "dem_tu_va_ky_tu",
        "đếm số từ trong câu Xin chào trợ lý TOS",
    )
    assert "5 từ" in wc_reply
    assert "19 ký tự" in wc_reply
