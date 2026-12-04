"""
Automated End-to-End Verification Suite for TOS (Self-Evolving Wake-Sleep Agent):
  1. AST Security Gatekeeper tests (blocks os/eval/exec/open/dunder; allows math/re).
  2. 3-Layer Security tests (X-API-Key HTTP 401, PII Masking for CCCD/Phone/Bank, Path Traversal).
  3. Stage 1 Self-Repair Loop test (AST SecurityViolation -> AssertionError -> Fixed + SFT trace).
  4. Stage 3 Two-Stage Vector + LLM Verification Router test across 16 tools + unknown rejection.
  5. Full Wake -> Sleep -> AST Sandbox -> GC -> 1-Step Consolidated Tool lifecycle test.
  6. Stage 2 (>= 600 SFT samples) & Stage 4 Eval Suite verification.
"""

import json
import shutil
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.main import app  # noqa: E402
from app.schemas import ReActStep, WakeTraceRecord  # noqa: E402
from app.security import mask_sensitive_data, safe_resolve_path  # noqa: E402
from app.sleep_engine import (  # noqa: E402
    execute_in_sandbox,
    run_sleep_cycle,
    validate_ast_security,
)
from app.wake_engine import (  # noqa: E402
    load_registered_tools,
    process_ask,
    retrieve_top_k_tools,
    route_query_two_stage,
)
from app.schemas import AskRequest  # noqa: E402
from eval_tos import run_benchmark  # noqa: E402


def test_ast_gatekeeper_blocks_dangerous_code() -> None:
    """AST Gatekeeper must reject os/subprocess imports, eval/exec/open, and dunder access."""
    bad_samples = [
        "import os\ndef bad():\n    return os.getcwd()\n",
        "from subprocess import Popen\ndef bad():\n    return Popen\n",
        "def bad(x):\n    return eval(x)\n",
        "def bad(x):\n    exec(x)\n    return 1\n",
        "def bad():\n    return open('/etc/passwd').read()\n",
        "def bad():\n    return ().__class__.__bases__\n",
        "def bad():\n    return __import__('os')\n",
    ]
    for code in bad_samples:
        is_safe, reason = validate_ast_security(code)
        assert not is_safe, f"Expected AST rejection for code:\n{code}\nReason: {reason}"


def test_ast_gatekeeper_allows_whitelisted_imports_and_runs_sandbox() -> None:
    """AST Gatekeeper must allow math and re imports and execute safely in restricted globals."""
    safe_code = (
        "import math\n"
        "import re\n\n"
        "def tinh_dien_tich_tron(text: str) -> float:\n"
        "    nums = re.findall(r'\\d+(?:\\.\\d+)?', text)\n"
        "    r = float(nums[0])\n"
        "    return round(math.pi * r * r, 2)\n"
    )
    is_safe, reason = validate_ast_security(safe_code)
    assert is_safe, f"Safe code was unexpectedly rejected: {reason}"

    result = execute_in_sandbox(
        safe_code,
        "tinh_dien_tich_tron",
        {"text": "Ban kinh r = 2"},
    )
    assert result == 12.57


def test_security_pii_masking_and_path_traversal(tmp_path: Path) -> None:
    """Verify Vietnamese CCCD, mobile numbers, bank accounts are masked and '../' is blocked."""
    raw = (
        "Khach hang Nguyen Van A, CCCD 079123456789, SDT 0912345678 "
        "va so phu +84387654321, STK: 19034567890123 can ho tro."
    )
    masked = mask_sensitive_data(raw)
    assert "079123456789" not in masked
    assert "0912345678" not in masked
    assert "+84387654321" not in masked
    assert "19034567890123" not in masked
    assert "[MASKED_CCCD]" in masked
    assert "[MASKED_PHONE]" in masked
    assert "[MASKED_BANK_ACCOUNT]" in masked

    with pytest.raises(ValueError):
        safe_resolve_path(tmp_path, "../secret.txt")
    with pytest.raises(ValueError):
        safe_resolve_path(tmp_path, "..\\secret.txt")
    valid_path = safe_resolve_path(tmp_path, "trace_001.json")
    assert valid_path.parent == tmp_path.resolve()


def test_api_authentication_and_dashboard(isolated_env: Path) -> None:
    """Verify HTTP 401 when X-API-Key is missing/wrong, and HTTP 200 on health and dashboard."""
    client = TestClient(app)

    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert "TOS" in home_resp.text

    health_resp = client.get("/api/v1/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "healthy"

    unauth = client.post("/api/v1/ask", json={"query": "Xin chao"})
    assert unauth.status_code == 401

    wrong_key = client.get("/api/v1/tools", headers={"X-API-Key": "wrong-key"})
    assert wrong_key.status_code == 401


def test_sleep_self_repair_loop_and_sft_trace(isolated_env: Path) -> None:
    """
    Stage 1 Test: Verify 3-round Reflective Retry Self-Repair Loop:
      - Round 1: Returns `import os` -> AST Gatekeeper rejects with SecurityViolationError.
      - Round 2: Returns wrong arithmetic -> Unit test fails with AssertionError + input/expected/got.
      - Round 3: Returns fixed AST-safe code -> Passes 100% and records self_repair_sft trace.
    """
    traces = []
    for i in range(3):
        rec = WakeTraceRecord(
            trace_id=f"repair_trace_{i}",
            timestamp="2026-11-16T00:00:00Z",
            device_name="iPhone_X",
            intent_signature="tinh_dien_tich_hcn",
            masked_query=f"Tinh dien tich hinh chu nhat chieu dai {10 + i} chieu rong {5 + i}",
            steps=[
                ReActStep(
                    step_id=1,
                    thought="Tinh chieu dai nhan chieu rong",
                    action="multiply",
                    action_input={"length": 10 + i, "width": 5 + i},
                    observation=f"{(10 + i) * (5 + i)}",
                )
            ],
            final_answer=f"Dien tich la {(10 + i) * (5 + i)}",
            is_successful=True,
        )
        (isolated_env / "wake_traces" / f"{rec.trace_id}.json").write_text(
            rec.model_dump_json(indent=2), encoding="utf-8"
        )
        traces.append(rec)

    observed_prompts = []

    attempt_payloads = [
        {
            "tool_name": "tinh_dien_tich_hcn",
            "description": "Tinh dien tich hcn.",
            "parameters_schema": {"type": "object", "properties": {"length": {"type": "number"}, "width": {"type": "number"}}},
            "python_code": "import os\ndef tinh_dien_tich_hcn(length, width):\n    return length * width\n",
            "test_cases": [
                {"input": {"length": 10, "width": 5}, "expected_output": 50},
                {"input": {"length": 11, "width": 6}, "expected_output": 66},
            ],
        },
        {
            "tool_name": "tinh_dien_tich_hcn",
            "description": "Tinh dien tich hcn.",
            "parameters_schema": {"type": "object", "properties": {"length": {"type": "number"}, "width": {"type": "number"}}},
            "python_code": "def tinh_dien_tich_hcn(length, width):\n    return length + width\n",
            "test_cases": [
                {"input": {"length": 10, "width": 5}, "expected_output": 50},
                {"input": {"length": 11, "width": 6}, "expected_output": 66},
            ],
        },
        {
            "tool_name": "tinh_dien_tich_hcn",
            "description": "Tinh dien tich hinh chu nhat.",
            "parameters_schema": {"type": "object", "properties": {"length": {"type": "number"}, "width": {"type": "number"}}},
            "python_code": "import math\ndef tinh_dien_tich_hcn(length: float, width: float) -> float:\n    return float(length) * float(width)\n",
            "test_cases": [
                {"input": {"length": 10, "width": 5}, "expected_output": 50},
                {"input": {"length": 11, "width": 6}, "expected_output": 66},
            ],
        },
    ]

    def mock_llm(messages):
        observed_prompts.append(messages[-1]["content"])
        idx = len(observed_prompts) - 1
        return json.dumps(attempt_payloads[idx], ensure_ascii=False)

    sleep_res = run_sleep_cycle(llm_call_fn=mock_llm)
    assert len(observed_prompts) == 3
    assert "SecurityViolationError" in observed_prompts[1]
    assert "os" in observed_prompts[1]
    assert "AssertionError" in observed_prompts[2]
    assert "expected 50" in observed_prompts[2]

    assert sleep_res.status == "consolidated"
    assert "tinh_dien_tich_hcn" in sleep_res.consolidated_tools
    assert sleep_res.traces_deleted == 3
    # 1 self-repair SFT trace + 3 consolidated tool SFT traces = 4
    assert sleep_res.sft_records_added == 4

    sft_lines = [
        json.loads(line)
        for line in (isolated_env / "datasets" / "kaggle_sft_train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    repair_records = [r for r in sft_lines if r.get("record_type") == "self_repair_sft"]
    assert len(repair_records) == 1
    assert repair_records[0]["repair_attempt"] == 3
    assert len(repair_records[0]["messages"]) == 7


def test_two_stage_semantic_and_llm_router_with_16_tools(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Stage 3 Test: Verify Two-Stage Vector + Verification Router across 16 tools:
      - Stage 1 Vector Search returns Top-3 candidates quickly.
      - Stage 2 routes known tasks to exact tool and rejects unknown tasks.
      - System-1 Fast Reflex handles high-confidence known queries without calling Ollama.
    """
    real_registry = ROOT_DIR / "data" / "tool_registry"
    for f in real_registry.glob("*.json"):
        shutil.copy2(f, isolated_env / "tool_registry" / f.name)

    tools = load_registered_tools()
    assert len(tools) >= 15

    # Stage 1 Top-3 retrieval check
    top_3 = retrieve_top_k_tools("Quy doi 200 USD sang VND ty gia 25400", tools=tools, top_k=3)
    assert len(top_3) == 3
    assert "quy_doi_ngoai_te" in [t.tool_name for t, _ in top_3]

    # Stage 2 deterministic verification selects matching tool & rejects unknown queries
    selected_known, _ = route_query_two_stage("Tinh khoang cach ngay tu 2026-01-10 den 2026-02-20")
    assert selected_known is not None
    assert selected_known.tool_name == "tinh_khoang_cach_ngay"

    selected_unknown, _ = route_query_two_stage("Viet mot bai tho ve hoa sua Ha Noi")
    assert selected_unknown is None

    # Stage 2 LLM verification callback check
    selected_via_llm, _ = route_query_two_stage(
        "Chuyen 25 do C sang do F",
        llm_verify_fn=lambda _msgs: '{"matched": true, "tool_name": "chuyen_doi_nhiet_do"}',
    )
    assert selected_via_llm is not None
    assert selected_via_llm.tool_name == "chuyen_doi_nhiet_do"

    # System-1 Fast Reflex check: even with TOS_DISABLE_OLLAMA=0, high-confidence query skips LLM
    import app.wake_engine as wake_mod

    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "0")
    ollama_calls: list[int] = []
    monkeypatch.setattr(
        wake_mod,
        "_call_ollama_chat",
        lambda *_args, **_kwargs: (ollama_calls.append(1) or None),
    )
    fast_resp = process_ask(AskRequest(query="Tinh chi so BMI cho nguoi cao 1.7m nang 65kg", device_name="Eval"))
    assert fast_resp.mode == "consolidated_tool"
    assert fast_resp.tool_used == "tinh_chi_so_bmi"
    assert ollama_calls == [], f"System-1 Fast Reflex should skip Ollama, got {len(ollama_calls)} calls"


def test_full_wake_sleep_consolidated_tool_lifecycle(isolated_env: Path) -> None:
    """
    Verify complete self-evolving cycle:
      1. 3 Wake requests (same intent) -> mode='react_reasoning', 3 PII-masked traces saved.
      2. Sleep phase -> clusters >= 3 traces, AST-verifies & registers tool, appends SFT JSONL,
         deletes raw traces (Garbage Collection).
      3. 4th Wake request -> hits consolidated_tool in 1 step!
    """
    client = TestClient(app)
    headers = {"X-API-Key": "test-tos-key-999"}

    queries = [
        "Khach hang SDT 0912345678 CCCD 079123456789 hoi don hang 1000000 dong giam gia 10% va thue VAT 8%",
        "Tinh gia sau cung cho san pham 500000 dong chiet khau 20% roi tinh VAT 10%",
        "Don hang 2500000 dong giam 15% sau do cong thue VAT 8% thi phai tra bao nhieu?",
    ]
    for q in queries:
        resp = client.post(
            "/api/v1/ask",
            headers=headers,
            json={"query": q, "device_name": "iPhone_X"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "react_reasoning"
        assert body["tool_used"] is None
        assert body["steps_count"] >= 2

    traces_resp = client.get("/api/v1/traces", headers=headers)
    assert traces_resp.status_code == 200
    traces = traces_resp.json()
    assert len(traces) == 3
    first_trace_text = json.dumps(traces, ensure_ascii=False)
    assert "0912345678" not in first_trace_text
    assert "079123456789" not in first_trace_text

    sleep_resp = client.post("/api/v1/sleep", headers=headers)
    assert sleep_resp.status_code == 200
    sleep_data = sleep_resp.json()
    assert sleep_data["status"] == "consolidated"
    assert "tinh_thue_vat_va_chiet_khau" in sleep_data["consolidated_tools"]
    assert sleep_data["traces_deleted"] == 3
    assert sleep_data["sft_records_added"] == 3

    assert len(list((isolated_env / "wake_traces").glob("*.json"))) == 0

    tools_resp = client.get("/api/v1/tools", headers=headers)
    assert tools_resp.status_code == 200
    tools = tools_resp.json()
    assert len(tools) == 1
    assert tools[0]["tool_name"] == "tinh_thue_vat_va_chiet_khau"
    assert tools[0]["security_verified"] is True

    sft_file = isolated_env / "datasets" / "kaggle_sft_train.jsonl"
    assert sft_file.exists()
    sft_lines = sft_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(sft_lines) == 3
    for line in sft_lines:
        row = json.loads(line)
        assert isinstance(json.loads(row["messages"][-1]["content"]), dict)

    fast_resp = client.post(
        "/api/v1/ask",
        headers=headers,
        json={
            "query": "Tinh tien don hang 2000000 dong chiet khau 10% va VAT 8%",
            "device_name": "iPhone_X",
        },
    )
    assert fast_resp.status_code == 200
    fast_body = fast_resp.json()
    assert fast_body["mode"] == "consolidated_tool"
    assert fast_body["tool_used"] == "tinh_thue_vat_va_chiet_khau"
    assert fast_body["steps_count"] == 1
    assert "1,944,000" in fast_body["reply"]


def test_seed_dataset_notebook_and_eval_suite() -> None:
    """Verify the 700+ sample pure-JSON Vietnamese dataset, 5-cell Kaggle notebook, and Eval Suite."""
    seed_file = ROOT_DIR / "data" / "datasets" / "wake_traces_dataset.jsonl"
    assert seed_file.exists(), "wake_traces_dataset.jsonl must exist"
    lines = seed_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 700, f"Expected >= 700 pure-JSON SFT samples, got {len(lines)}"
    for line in lines:
        row = json.loads(line)
        assert "messages" in row and len(row["messages"]) >= 3
        assistant_content = row["messages"][-1]["content"]
        parsed_assistant = json.loads(assistant_content)
        assert isinstance(parsed_assistant, dict), "All SFT assistant replies must be pure JSON objects"

    nb_file = ROOT_DIR / "kaggle_train_tos.ipynb"
    assert nb_file.exists(), "kaggle_train_tos.ipynb must exist"
    nb = json.loads(nb_file.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 5
    joined_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "unsloth/Qwen2.5-7B-Instruct-bnb-4bit" in joined_src
    assert "save_pretrained_gguf" in joined_src

    report = run_benchmark(live_ollama=False, save_report=False)
    assert report["json_format_adherence"]["adherence_pct"] == 100.0
    assert report["tool_selection"]["overall_accuracy_pct"] == 100.0


def test_vn_calendar_and_class_schedule_tools_system1_fast_reflex(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify vn_calendar_tool & class_schedule_tool:
      - data/schedule.json schema contains all 7 required Vietnamese fields.
      - Both tools pass AST Gatekeeper (no open()) and sandbox unit tests.
      - System-1 Fast Reflex executes both tools cleanly with 0 Ollama calls and < 10ms warm latency.
    """
    import time
    import app.wake_engine as wake_mod
    from app.sleep_engine import execute_in_sandbox, run_sandbox_unit_tests

    real_schedule = ROOT_DIR / "data" / "schedule.json"
    assert real_schedule.exists(), "data/schedule.json must exist"
    real_items = json.loads(real_schedule.read_text(encoding="utf-8"))
    assert isinstance(real_items, list) and len(real_items) == 60
    required_keys = {"thu", "tiet", "thoi_gian", "mon_hoc", "phong_hoc", "giang_vien", "ghi_chu", "ngay_hoc", "meet_link", "hinh_thuc"}
    for row in real_items:
        assert required_keys <= set(row.keys())
        assert len(row["ngay_hoc"]) == 10 and row["ngay_hoc"][4] == "-"
    all_rooms = " ".join(r["phong_hoc"] for r in real_items)
    for expected_loc in (
        "GĐTV1",
        "C3.401",
        "C5.302",
        "https://meet.google.com/meet/gsr-hcqm-rfv",
        "https://meet.google.com/vgb-pmrg-zej",
        "https://meet.google.com/mqi-eayb-hki",
    ):
        assert expected_loc in all_rooms

    # Copy all tools (16 core + 2 new tools) and the real 60-row schedule.json into isolated_env
    for f in (ROOT_DIR / "data" / "tool_registry").glob("*.json"):
        shutil.copy2(f, isolated_env / "tool_registry" / f.name)
    shutil.copy2(real_schedule, isolated_env / "schedule.json")

    tools_map = {t.tool_name: t for t in load_registered_tools()}
    assert "vn_calendar_tool" in tools_map
    assert "class_schedule_tool" in tools_map

    for t_name in ("vn_calendar_tool", "class_schedule_tool"):
        tool = tools_map[t_name]
        assert "open(" not in tool.python_code
        is_safe, reason = validate_ast_security(tool.python_code)
        assert is_safe, f"{t_name} failed AST gatekeeper: {reason}"
        passed, err = run_sandbox_unit_tests(tool.python_code, tool.tool_name, tool.test_cases)
        assert passed, f"{t_name} sandbox tests failed: {err}"

    # Verify solar->lunar conversion & Can Chi on Tet 2026 (2026-02-17) and live today (day_offset=0)
    cal_live = execute_in_sandbox(
        tools_map["vn_calendar_tool"].python_code,
        "vn_calendar_tool",
        {"day_offset": 0, "reference_date": ""},
    )
    assert cal_live["timezone"] == "Asia/Ho_Chi_Minh (UTC+7)"
    assert ":" in cal_live["current_time"] and len(cal_live["current_time"]) == 8

    # Enable Ollama check (must bypass Ollama completely via System-1 Fast Reflex)
    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "0")
    ollama_calls: list[int] = []
    monkeypatch.setattr(
        wake_mod,
        "_call_ollama_chat",
        lambda *_args, **_kwargs: (ollama_calls.append(1) or None),
    )

    # Warm vector index and bytecode cache once
    process_ask(AskRequest(query="Quy đổi ngày 2026-02-17 sang âm lịch", device_name="Test"))
    process_ask(AskRequest(query="Lịch học Thứ 2 có môn gì?", device_name="Test"))

    t0 = time.perf_counter()
    r_cal = process_ask(AskRequest(query="Quy đổi ngày 2026-02-17 sang âm lịch", device_name="Test"))
    cal_ms = (time.perf_counter() - t0) * 1000.0
    assert r_cal.mode == "consolidated_tool"
    assert r_cal.tool_used == "vn_calendar_tool"
    assert "01/01" in r_cal.reply and "Bính Ngọ" in r_cal.reply and "Nhâm Tuất" in r_cal.reply
    assert cal_ms < 10.0, f"Expected <10ms System-1 reflex for vn_calendar_tool, got {cal_ms:.2f}ms"

    r_cal_rel = process_ask(AskRequest(query="Ngày mai là thứ mấy, ngày âm bao nhiêu?", device_name="Test"))
    assert r_cal_rel.mode == "consolidated_tool"
    assert r_cal_rel.tool_used == "vn_calendar_tool"
    assert "Ngày mai" in r_cal_rel.reply

    t1 = time.perf_counter()
    r_sch_online = process_ask(AskRequest(query="Lịch học ngày 25/11/2026", device_name="Test"))
    sch_online_ms = (time.perf_counter() - t1) * 1000.0
    assert r_sch_online.mode == "consolidated_tool"
    assert r_sch_online.tool_used == "class_schedule_tool"
    assert "Lịch sử Đảng Cộng sản Việt Nam" in r_sch_online.reply
    assert "https://meet.google.com/meet/gsr-hcqm-rfv" in r_sch_online.reply
    assert sch_online_ms < 10.0, f"Expected <10ms System-1 reflex for class_schedule_tool, got {sch_online_ms:.2f}ms"

    t2 = time.perf_counter()
    r_sch_offline = process_ask(AskRequest(query="Lịch học ngày 18/11/2026", device_name="Test"))
    sch_offline_ms = (time.perf_counter() - t2) * 1000.0
    assert r_sch_offline.mode == "consolidated_tool"
    assert r_sch_offline.tool_used == "class_schedule_tool"
    assert "Lịch sử Đảng Cộng sản Việt Nam" in r_sch_offline.reply
    assert "GĐTV1" in r_sch_offline.reply
    assert sch_offline_ms < 10.0, f"Expected <10ms System-1 reflex for class_schedule_tool, got {sch_offline_ms:.2f}ms"

    r_sch_fri = process_ask(AskRequest(query="Thời khóa biểu Thứ 6", device_name="Test"))
    assert r_sch_fri.mode == "consolidated_tool"
    assert r_sch_fri.tool_used == "class_schedule_tool"
    assert "Học máy" in r_sch_fri.reply and "C3.401" in r_sch_fri.reply

    # Weekly schedule queries & empty-weekday queries must not return past classes
    t3 = time.perf_counter()
    r_sch_week1 = process_ask(AskRequest(query="lịch học trong tuần này có những môn gì", device_name="Test"))
    sch_w1_ms = (time.perf_counter() - t3) * 1000.0
    assert r_sch_week1.mode == "consolidated_tool"
    assert r_sch_week1.tool_used == "class_schedule_tool"
    assert "Chủ nghĩa xã hội khoa học" not in r_sch_week1.reply
    assert "Triển khai và quản trị hệ thống phần mềm" not in r_sch_week1.reply
    assert sch_w1_ms < 10.0, f"Expected <10ms System-1 reflex for weekly query, got {sch_w1_ms:.2f}ms"

    t4 = time.perf_counter()
    r_sch_week2 = process_ask(AskRequest(query="tuần này học những môn gì", device_name="Test"))
    sch_w2_ms = (time.perf_counter() - t4) * 1000.0
    assert r_sch_week2.mode == "consolidated_tool"
    assert r_sch_week2.tool_used == "class_schedule_tool"
    assert "Chủ nghĩa xã hội khoa học" not in r_sch_week2.reply
    assert "Triển khai và quản trị hệ thống phần mềm" not in r_sch_week2.reply
    assert sch_w2_ms < 10.0, f"Expected <10ms System-1 reflex for natural weekly query, got {sch_w2_ms:.2f}ms"

    r_sch_w19 = process_ask(AskRequest(query="lịch học tuần 19", device_name="Test"))
    assert r_sch_w19.mode == "consolidated_tool"
    assert r_sch_w19.tool_used == "class_schedule_tool"
    for subj in ("Lịch sử Đảng Cộng sản Việt Nam", "Học máy", "Lập trình cho khoa học dữ liệu", "Thu thập và tiền xử lý dữ liệu"):
        assert subj in r_sch_w19.reply

    r_sch_mon = process_ask(AskRequest(query="thứ 2 tuần này học môn gì", device_name="Test"))
    assert r_sch_mon.mode == "consolidated_tool"
    assert r_sch_mon.tool_used == "class_schedule_tool"
    assert "Không có lịch học nào" in r_sch_mon.reply

    assert ollama_calls == [], f"Expected 0 Ollama calls for System-1 Fast Reflex, got {len(ollama_calls)}"

    # Ensure unrelated queries do not misroute to new tools
    selected_unknown, _ = route_query_two_stage("Viết một bài thơ ngắn về biển")
    assert selected_unknown is None


def test_guardrails_memory_and_advanced_calendar_schedule(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify architectural code upgrades:
      1. Clean data/wake_traces/ & strict anti-poisoning trace filter.
      2. System-1 Greetings, Dynamic Capability Help, & Short-Fragment Guardrail (0 traces saved).
      3. Two-way Solar <-> Lunar calendar + common date/time phrases (< 10ms).
      4. Multi-dimensional class schedule queries (subject, teacher, online Google Meet).
      5. Short-term session memory (5 turns/device) & GET /api/v1/memory endpoint.
    """
    import time
    import app.wake_engine as wake_mod

    # 1. Verify production wake_traces is clean of old poisoned traces
    real_traces = list((ROOT_DIR / "data" / "wake_traces").glob("*.json"))
    assert len(real_traces) == 0, f"Expected 0 residual traces, found {[p.name for p in real_traces]}"

    # Copy tools & 60-row schedule into isolated_env
    for f in (ROOT_DIR / "data" / "tool_registry").glob("*.json"):
        shutil.copy2(f, isolated_env / "tool_registry" / f.name)
    shutil.copy2(ROOT_DIR / "data" / "schedule.json", isolated_env / "schedule.json")

    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "0")
    ollama_calls: list[int] = []
    monkeypatch.setattr(
        wake_mod,
        "_call_ollama_chat",
        lambda *_args, **_kwargs: (ollama_calls.append(1) or None),
    )

    device = "Mem_iPhone_Test"
    wake_mod.clear_session_memory(device)

    # 2. Greetings, dynamic capabilities, & short fragment guardrail (0 Ollama calls)
    r_hi = process_ask(AskRequest(query="Xin chào", device_name=device))
    assert r_hi.mode == "consolidated_tool" and r_hi.tool_used == "system1_greeting"
    assert "TOS" in r_hi.reply and "đồng" not in r_hi.reply

    r_cap = process_ask(AskRequest(query="Bạn có thể hỗ trợ tôi ở những mục nào", device_name=device))
    assert r_cap.mode == "consolidated_tool" and r_cap.tool_used == "system1_capability"
    assert "19 công cụ" in r_cap.reply and "class_schedule_tool" in r_cap.reply and "vn_calendar_tool" in r_cap.reply and "book_qa_tool" in r_cap.reply

    r_short = process_ask(AskRequest(query="Hôm", device_name=device))
    assert r_short.mode == "consolidated_tool" and r_short.tool_used == "system1_guardrail"
    assert "ngắn" in r_short.reply and "đồng" not in r_short.reply

    # Verify strict quality filter rejects hallucinated kWh/dong strings when no numbers exist
    assert not wake_mod._is_valid_trace_for_sleep(
        "hom",
        "Hôm",
        [ReActStep(step_id=1, thought="t", action="compute", action_input={}, observation="o")],
        "Tiền điện sinh hoạt cho 35 kWh là 29,076 đồng.",
    )

    # 3. Warm vector index/cache, then verify <10ms on common date/time & Lunar->Solar
    process_ask(AskRequest(query="Hôm nay ngày bao nhiêu", device_name=device))
    process_ask(AskRequest(query="Môn Học máy học phòng nào?", device_name=device))

    t0 = time.perf_counter()
    r_today = process_ask(AskRequest(query="Hôm nay ngày bao nhiêu", device_name=device))
    assert (time.perf_counter() - t0) * 1000.0 < 10.0
    assert r_today.tool_used == "vn_calendar_tool" and "Âm lịch" in r_today.reply

    t1 = time.perf_counter()
    r_l2s = process_ask(AskRequest(query="Rằm tháng 10 âm lịch năm 2026 là ngày mấy dương?", device_name=device))
    assert (time.perf_counter() - t1) * 1000.0 < 10.0
    assert r_l2s.tool_used == "vn_calendar_tool" and "23/11/2026" in r_l2s.reply

    r_tet = process_ask(AskRequest(query="Mùng 1 Tết âm lịch năm 2027 ngày mấy dương?", device_name=device))
    assert r_tet.tool_used == "vn_calendar_tool" and "06/02/2027" in r_tet.reply

    # 4. Multi-dimensional schedule filter (subject, online Meet, teacher)
    t2 = time.perf_counter()
    r_subj = process_ask(AskRequest(query="Môn Học máy học phòng nào?", device_name=device))
    assert (time.perf_counter() - t2) * 1000.0 < 10.0
    assert r_subj.tool_used == "class_schedule_tool" and "C3.401" in r_subj.reply

    t3 = time.perf_counter()
    r_online = process_ask(AskRequest(query="Khi nào học online môn Lịch sử Đảng?", device_name=device))
    assert (time.perf_counter() - t3) * 1000.0 < 10.0
    assert r_online.tool_used == "class_schedule_tool"
    assert "https://meet.google.com/meet/gsr-hcqm-rfv" in r_online.reply

    t4 = time.perf_counter()
    r_teacher = process_ask(AskRequest(query="Thầy Trần Quang Quý dạy những môn nào?", device_name=device))
    assert (time.perf_counter() - t4) * 1000.0 < 10.0
    assert r_teacher.tool_used == "class_schedule_tool"
    assert "Học máy" in r_teacher.reply and "Thu thập và tiền xử lý dữ liệu" in r_teacher.reply

    # 5. Short-term session memory (multi-turn follow-up resolution via API & /api/v1/memory)
    client = TestClient(app)
    headers = {"X-API-Key": "test-tos-key-999"}
    mem_dev = "iPhone_MultiTurn_Test"
    wake_mod.clear_session_memory(mem_dev)

    r_turn1 = client.post(
        "/api/v1/ask",
        headers=headers,
        json={"query": "Lịch học ngày 25/11/2026 có môn gì?", "device_name": mem_dev},
    )
    assert r_turn1.status_code == 200
    assert "Lịch sử Đảng Cộng sản Việt Nam" in r_turn1.json()["reply"]

    r_turn2 = client.post(
        "/api/v1/ask",
        headers=headers,
        json={"query": "Ai dạy môn đó?", "device_name": mem_dev},
    )
    assert r_turn2.status_code == 200
    assert "Hoàng Ngọc Bích" in r_turn2.json()["reply"]

    r_turn3 = client.post(
        "/api/v1/ask",
        headers=headers,
        json={"query": "Học ở phòng nào hay có link Meet không?", "device_name": mem_dev},
    )
    assert r_turn3.status_code == 200
    assert "https://meet.google.com/meet/gsr-hcqm-rfv" in r_turn3.json()["reply"]

    mem_resp = client.get(f"/api/v1/memory?device_name={mem_dev}", headers=headers)
    assert mem_resp.status_code == 200
    assert len(mem_resp.json()["sessions"][mem_dev]) == 3

    # All System-1 & multi-turn memory turns must make 0 Ollama calls
    assert ollama_calls == [], f"Expected 0 Ollama calls for System-1/memory, got {len(ollama_calls)}"

    # Fallback on truly unknown query must NOT save poisoned trace to wake_traces/
    r_unk = process_ask(AskRequest(query="Kể cho tôi nghe về triết học Hy Lạp cổ đại", device_name=device))
    assert r_unk.mode == "react_reasoning"
    assert "chưa có công cụ chuyên biệt" in r_unk.reply
    assert len(list((isolated_env / "wake_traces").glob("*.json"))) == 0


def test_local_cross_lingual_book_rag_and_api(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify incremental Book RAG indexing, VI->EN cross-lingual QA, grounded guardrail, and API endpoints."""
    import shutil
    from fastapi.testclient import TestClient
    from app.main import app
    from app.security import get_expected_api_key

    project_root = Path(__file__).resolve().parent.parent
    src_registry = project_root / "data" / "tool_registry"
    dst_registry = isolated_env / "tool_registry"
    dst_registry.mkdir(parents=True, exist_ok=True)
    for tool_file in src_registry.glob("*.json"):
        shutil.copy2(tool_file, dst_registry / tool_file.name)

    src_schedule = project_root / "data" / "schedule.json"
    if src_schedule.exists():
        shutil.copy2(src_schedule, isolated_env / "schedule.json")

    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "1")
    monkeypatch.setenv("TOS_DATA_DIR", str(isolated_env))

    books_dir = isolated_env / "books"
    books_dir.mkdir(parents=True, exist_ok=True)
    sample_book = books_dir / "ai_textbook.md"
    sample_book.write_text(
        "# Chapter 6: Neural Networks and Backpropagation\n"
        "Backpropagation is the foundational supervised learning algorithm used to train artificial neural networks "
        "by computing the gradient of the loss function with respect to each weight using the chain rule of calculus. "
        "During training, the forward pass calculates network predictions and measures prediction error against target labels, "
        "while the backward pass propagates error derivatives layer by layer from the output layer back toward the input layer. "
        "Optimization algorithms such as Gradient Descent and Stochastic Gradient Descent (SGD) iteratively update network weights "
        "in the opposite direction of the gradient to minimize training loss. Regularization techniques like dropout, weight decay, "
        "and early stopping help prevent overfitting so the trained neural network generalizes reliably to unseen test datasets.\n\n"
        "# Chương 7: Cây quyết định và Học máy\n"
        "Cây quyết định (Decision Tree) là một mô hình học máy có giám sát được sử dụng phổ biến cho cả bài toán phân loại "
        "và hồi quy bằng cách chia tách không gian đặc trưng theo các ngưỡng tối ưu dựa trên chỉ số Gini hoặc Entropy. "
        "Để đánh giá khách quan hiệu năng tổng quát của mô hình và tránh quá khớp, kỹ thuật Xác thực chéo (Cross Validation) "
        "thường được áp dụng nhằm chia tập dữ liệu thành nhiều phần kiểm thử luân phiên.\n",
        encoding="utf-8",
    )

    client = TestClient(app)
    headers = {"X-API-Key": get_expected_api_key()}

    # 1. Incremental reindex (first run indexes, second run skips unchanged file)
    r_idx1 = client.post("/api/v1/books/reindex", headers=headers)
    assert r_idx1.status_code == 200
    d_idx1 = r_idx1.json()
    assert d_idx1["total_books"] == 1
    assert d_idx1["total_chunks"] >= 2
    assert d_idx1["newly_indexed"] == ["ai_textbook.md"]

    r_idx2 = client.post("/api/v1/books/reindex", headers=headers)
    assert r_idx2.status_code == 200
    d_idx2 = r_idx2.json()
    assert d_idx2["unchanged_skipped"] == ["ai_textbook.md"]
    assert d_idx2["newly_indexed"] == []

    # 2. List indexed books
    r_list = client.get("/api/v1/books", headers=headers)
    assert r_list.status_code == 200
    books_list = r_list.json()
    assert len(books_list) == 1
    assert books_list[0]["file_name"] == "ai_textbook.md"
    assert books_list[0]["total_sections"] == 2

    # 3. Cross-lingual VI -> EN query
    r_vi_en = client.post(
        "/api/v1/ask",
        json={"query": "Trong sách giải thích khái niệm lan truyền ngược là gì?", "device_name": "BookTest_Dev"},
        headers=headers,
    )
    assert r_vi_en.status_code == 200
    d_vi_en = r_vi_en.json()
    assert d_vi_en["mode"] == "consolidated_tool"
    assert d_vi_en["tool_used"] == "book_qa_tool"
    assert "lan truyền ngược (Backpropagation)" in d_vi_en["reply"]
    assert "[ai textbook - Chapter 6: Neural Networks and Backpropagation]" in d_vi_en["reply"]

    # 4. Vietnamese query against Vietnamese section
    r_vi = client.post(
        "/api/v1/ask",
        json={"query": "Theo giáo trình cây quyết định dùng để làm gì?", "device_name": "BookTest_Dev"},
        headers=headers,
    )
    assert r_vi.status_code == 200
    d_vi = r_vi.json()
    assert d_vi["tool_used"] == "book_qa_tool"
    assert "Chương 7: Cây quyết định và Học máy" in d_vi["reply"]

    # 5. Grounded guardrail for out-of-scope topic
    r_miss = client.post(
        "/api/v1/ask",
        json={"query": "Trong sách nói gì về công thức nấu phở bò?", "device_name": "BookTest_Dev"},
        headers=headers,
    )
    assert r_miss.status_code == 200
    d_miss = r_miss.json()
    assert d_miss["tool_used"] == "book_qa_tool"
    assert "Không tìm thấy thông tin này trong kho sách đã nạp" in d_miss["reply"]

    # 6. No Sleep trace poisoning from book_qa_tool queries & existing System-1 latency stays < 15ms
    assert len(list((isolated_env / "wake_traces").glob("*.json"))) == 0

    r_sched = client.post(
        "/api/v1/ask",
        json={"query": "Thời khóa biểu Thứ 6", "device_name": "BookTest_Dev"},
        headers=headers,
    )
    assert r_sched.status_code == 200
    d_sched = r_sched.json()
    assert d_sched["mode"] == "consolidated_tool"
    assert d_sched["tool_used"] == "class_schedule_tool"
    assert d_sched["latency_ms"] < 15.0

    # 7. Path traversal rejection & clean deletion from index
    r_trav = client.delete("/api/v1/books/..%5Csecret", headers=headers)
    assert r_trav.status_code in (400, 404)

    r_del = client.delete("/api/v1/books/ai_textbook.md", headers=headers)
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True

    r_list_after = client.get("/api/v1/books", headers=headers)
    assert r_list_after.status_code == 200
    assert r_list_after.json() == []

    r_after_del = client.post(
        "/api/v1/ask",
        json={"query": "Trong sách giải thích khái niệm lan truyền ngược là gì?", "device_name": "BookTest_Dev"},
        headers=headers,
    )
    assert r_after_del.status_code == 200
    assert r_after_del.json()["tool_used"] == "book_qa_tool"
    assert "Không tìm thấy thông tin này trong kho sách đã nạp" in r_after_del.json()["reply"]


def test_pdf_cleaning_and_section_title_boost(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify clean_pdf_text, TOC filtering, section_title tracking, and x2.0 title boost."""
    from app.book_rag import _is_boilerplate_or_toc_page, clean_pdf_text, query_books, reindex_books

    dirty = "Na¨ive Bayes   d^2  tính \\hat{y}  nghĩa\x00\x07   trong   học   máy .\n\n\n\nDòng 2"
    cleaned = clean_pdf_text(dirty)
    assert "Naive Bayes" in cleaned
    assert "để tính ý nghĩa" in cleaned
    assert "\x00" not in cleaned
    assert "   " not in cleaned

    toc_page = (
        "Mục lục\n"
        "Chương 1. Khái niệm ......................................... 11\n"
        "Chương 2. Dữ liệu ........................................... 25\n"
        "Chương 8. Cây quyết định .................................... 132\n"
    )
    assert _is_boilerplate_or_toc_page(toc_page, 3) is True
    assert _is_boilerplate_or_toc_page("Chương 8\nCây quyết định là mô hình học máy có giám sát.", 132) is False

    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "1")
    monkeypatch.setenv("TOS_DATA_DIR", str(isolated_env))
    books_dir = isolated_env / "books"
    books_dir.mkdir(parents=True, exist_ok=True)
    (books_dir / "ml_notes.md").write_text(
        "# Chương 1: Giới thiệu chung\n"
        "Entropy được nhắc qua như một khái niệm trong lý thuyết thông tin.\n\n"
        "# Chương 8: Cây quyết định - 8.2.1. Entropy\n"
        "Entropy đo lường mức độ hỗn loạn hay độ vẩn đục của tập dữ liệu tại một nút trong cây quyết định.\n",
        encoding="utf-8",
    )
    stats = reindex_books(force=True)
    assert stats["total_books"] == 1

    res = query_books("Entropy trong cây quyết định là gì?", top_k=2, use_llm=False)
    assert res["found"] is True
    assert res["chunks"][0]["section_title"] == "Chương 8: Cây quyết định - 8.2.1. Entropy"


def test_real_pdf_books_cross_lingual_and_multiturn_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real 2 PDFs (GT Hoc may & Hands-On Data Preprocessing) VI, VI->EN, and multi-turn follow-up."""
    import app.wake_engine as wake_mod

    real_books = ROOT_DIR / "data" / "books"
    gt_pdf = real_books / "GT Hoc may.pdf"
    ho_pdfs = list(real_books.glob("Hands-On*.pdf"))
    if not gt_pdf.exists() or not ho_pdfs:
        pytest.skip("Real PDF books not present in data/books/")

    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "1")
    monkeypatch.setenv("TOS_DATA_DIR", str(ROOT_DIR / "data"))
    dev = "RealBookTest_Device"
    wake_mod.clear_session_memory(dev)

    # 1. Vietnamese query on GT Hoc may.pdf (Decision Tree & Entropy)
    r_vi = process_ask(AskRequest(query="Trong sách giải thích Cây quyết định và Entropy là gì?", device_name=dev))
    assert r_vi.mode == "consolidated_tool"
    assert r_vi.tool_used == "book_qa_tool"
    assert "GT Hoc may" in r_vi.reply
    assert "Chương 8" in r_vi.reply

    # 2. Multi-turn follow-up on the same device ("Thế còn Gini Index?")
    r_f1 = process_ask(AskRequest(query="Thế còn Gini Index?", device_name=dev))
    assert r_f1.mode == "consolidated_tool"
    assert r_f1.tool_used == "book_qa_tool"
    assert "[Memory Follow-up: book_qa_tool]" in r_f1.reply
    assert "GT Hoc may" in r_f1.reply
    assert "gini" in r_f1.reply.lower()

    # 3. Multi-turn follow-up requesting Python code ("Cho ví dụ code Python phần đó?")
    r_f2 = process_ask(AskRequest(query="Cho ví dụ code Python phần đó?", device_name=dev))
    assert r_f2.mode == "consolidated_tool"
    assert r_f2.tool_used == "book_qa_tool"
    assert "[Memory Follow-up: book_qa_tool]" in r_f2.reply

    # 4. Cross-lingual query on Hands-On Data Preprocessing in Python (.melt() / Boolean masking)
    r_melt = process_ask(AskRequest(query="Trong sách phương thức .melt() trong Pandas dùng để làm gì?", device_name=dev))
    assert r_melt.mode == "consolidated_tool"
    assert r_melt.tool_used == "book_qa_tool"
    assert "Hands-On Data Preprocessing in Python" in r_melt.reply
    assert "melt" in r_melt.reply.lower()

    # 5. Anchor Entity Guardrail: code in screenshot ("MultiplyBy2") must NOT leak into GT Hoc may.pdf
    r_anchor_miss = process_ask(AskRequest(query="Trong sách hướng dẫn hàm MultiplyBy2 như thế nào?", device_name=dev))
    assert r_anchor_miss.tool_used == "book_qa_tool"
    assert "Không tìm thấy thông tin này trong kho sách đã nạp" in r_anchor_miss.reply

    # 6. Formula & Definition Reranker: Entropy formula must hit 8.2.1. Entropy instead of 8.6. Kết luận
    from app.book_rag import query_books
    r_formula = query_books("Công thức tính Entropy trong cây quyết định", top_k=3, use_llm=False)
    assert r_formula["found"] is True
    assert "8.2.1" in r_formula["chunks"][0]["section_title"]

    # 7. Persistent SQLite Session Memory survives module reload (simulated Uvicorn restart)
    import importlib
    import sqlite3

    conn = sqlite3.connect(str(ROOT_DIR / "data" / "books_index.db"))
    ho_secs = conn.execute(
        "SELECT COUNT(DISTINCT section_title) FROM book_chunks WHERE file_name LIKE 'Hands-On%' AND section_title NOT LIKE 'Trang %'"
    ).fetchone()[0]
    conn.close()
    assert ho_secs >= 15, f"Expected >=15 real English section_titles in Packt book, got {ho_secs}"

    persist_dev = "iPhone_Shortcuts_Persist"
    wake_mod.clear_session_memory(persist_dev)
    r_p1 = wake_mod.process_ask(AskRequest(query="Trong sách giải thích Cây quyết định và Entropy là gì?", device_name=persist_dev))
    assert "GT Hoc may" in r_p1.reply
    import app.session_store as ss_mod
    importlib.reload(ss_mod)
    wake_reloaded = importlib.reload(wake_mod)
    r_p2 = wake_reloaded.process_ask(AskRequest(query="Thế còn Gini Index?", device_name=persist_dev))
    assert r_p2.tool_used == "book_qa_tool"
    assert "[Memory Follow-up: book_qa_tool]" in r_p2.reply
    assert "GT Hoc may" in r_p2.reply
    wake_reloaded.clear_session_memory(persist_dev)

    # Verify session memory stored last_book_title & last_book_topic and 0 wake_traces poisoned
    mem = wake_reloaded.get_session_memory(dev)[dev]
    assert any(t.get("last_book_title") for t in mem)
    assert any(t.get("last_book_topic") for t in mem)
    wake_reloaded.clear_session_memory(dev)
    assert len(list((ROOT_DIR / "data" / "wake_traces").glob("*.json"))) == 0


def test_sandbox_loop_timeout_and_output_cap() -> None:
    """Verify smolagents-style sandbox kills infinite loops, enforces timeout, and caps oversized outputs."""
    import time
    from app.sleep_engine import MAX_OUTPUT_CHARS, SandboxExecutionLimitError, execute_in_sandbox

    inf_loop_code = (
        "def run_inf():\n"
        "    x = 0\n"
        "    while True:\n"
        "        x += 1\n"
        "    return x\n"
    )
    t0 = time.perf_counter()
    with pytest.raises(SandboxExecutionLimitError, match="OperationLimitError"):
        execute_in_sandbox(inf_loop_code, "run_inf", {}, max_ops=5000, timeout_sec=2.0)
    assert (time.perf_counter() - t0) < 0.5

    heavy_code = (
        "def run_heavy(n: int):\n"
        "    return sum(range(n))\n"
    )
    with pytest.raises(SandboxExecutionLimitError, match="ExecutionTimeoutError"):
        execute_in_sandbox(heavy_code, "run_heavy", {"n": 250_000_000}, timeout_sec=0.08)

    big_out_code = (
        "def run_big():\n"
        "    return 'A' * 100000\n"
    )
    capped = execute_in_sandbox(big_out_code, "run_big", {})
    assert isinstance(capped, str)
    assert len(capped) <= MAX_OUTPUT_CHARS + 32
    assert capped.endswith("... [TRUNCATED_OUTPUT]")


def test_semantic_router_synonyms_and_abbreviations(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify semantic-router synonym expansion & utterances route colloquial queries in < 5ms."""
    import time
    import app.wake_engine as wake_mod

    for f in (ROOT_DIR / "data" / "tool_registry").glob("*.json"):
        shutil.copy2(f, isolated_env / "tool_registry" / f.name)
    shutil.copy2(ROOT_DIR / "data" / "schedule.json", isolated_env / "schedule.json")

    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "1")
    dev = "Synonym_Router_Test"
    wake_mod.clear_session_memory(dev)

    # Warm TF-IDF index cache
    process_ask(AskRequest(query="Xin chào", device_name=dev))
    wake_mod.retrieve_top_k_tools("hom nay")

    cases = [
        ("Bữa nay lên giảng đường ca mấy?", "class_schedule_tool"),
        ("hnay am lich bnhieu", "vn_calendar_tool"),
        ("mai hoc j", "class_schedule_tool"),
    ]
    for q, expected_tool in cases:
        t0 = time.perf_counter()
        top_k = wake_mod.retrieve_top_k_tools(q)
        route_ms = (time.perf_counter() - t0) * 1000.0
        assert route_ms < 5.0, f"Stage-1 routing took {route_ms:.2f}ms for '{q}'"

        resp = process_ask(AskRequest(query=q, device_name=dev))
        assert resp.mode == "consolidated_tool"
        assert resp.tool_used == expected_tool, f"Query '{q}' routed to {resp.tool_used} instead of {expected_tool} (top3={[t.tool_name for t, _ in top_k]})"

    wake_mod.clear_session_memory(dev)


def test_adversarial_edge_fixes_teacher_chatter_and_reranker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify all 3 adversarial edge fixes:
      1. Teacher follow-up override: 'mai hoc j' -> 'Thầy Quý dạy ở đâu?' returns Trần Quang Quý (not Hoàng Ngọc Bích).
      2. Casual book chatter ('Tôi mới mua một cuốn sách tiểu thuyết') is safely rejected without calling book_qa_tool.
      3. Book RAG reranker avoids 'Câu hỏi ôn tập' for Overfitting & maps 'dữ liệu khuyết thiếu' to Hands-On Data Preprocessing.
    """
    import app.wake_engine as wake_mod
    from app.book_rag import query_books

    real_books = ROOT_DIR / "data" / "books"
    if not (real_books / "GT Hoc may.pdf").exists() or not list(real_books.glob("Hands-On*.pdf")):
        pytest.skip("Real PDF books not present in data/books/")

    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "1")
    monkeypatch.setenv("TOS_DATA_DIR", str(ROOT_DIR / "data"))
    dev = "Adversarial_Edge_Dev"
    wake_mod.clear_session_memory(dev)

    # 1. Teacher filter must override previous schedule turn
    r1 = process_ask(AskRequest(query="mai hoc j", device_name=dev))
    assert r1.tool_used == "class_schedule_tool"
    r2 = process_ask(AskRequest(query="Thầy Quý dạy ở đâu?", device_name=dev))
    assert r2.mode == "consolidated_tool"
    assert r2.tool_used == "class_schedule_tool"
    assert "Trần Quang Quý" in r2.reply
    assert "Hoàng Ngọc Bích" not in r2.reply

    # 2. Casual book chatter rejected by intent router AND Anchor Entity Guardrail
    r_chatter = process_ask(AskRequest(query="Tôi mới mua một cuốn sách tiểu thuyết", device_name=dev))
    assert r_chatter.mode == "react_reasoning"
    assert r_chatter.tool_used is None
    assert query_books("Tôi mới mua một cuốn sách tiểu thuyết", use_llm=False)["found"] is False

    # 3. Overfitting avoids 'Câu hỏi ôn tập' & 'khuyết thiếu' hits Hands-On Data Preprocessing
    r_overfit = process_ask(AskRequest(query="Sách nói sao về việc chống học quá khớp?", device_name=dev))
    assert r_overfit.tool_used == "book_qa_tool"
    assert "GT Hoc may" in r_overfit.reply
    first_line = r_overfit.reply.splitlines()[1] if len(r_overfit.reply.splitlines()) > 1 else r_overfit.reply
    assert "Câu hỏi ôn tập" not in first_line

    r_missing = process_ask(AskRequest(query="Cách xử lý dữ liệu khuyết thiếu trong Pandas", device_name=dev))
    assert r_missing.tool_used == "book_qa_tool"
    assert "Hands-On Data Preprocessing in Python" in r_missing.reply

    # 4. Real user iPhone queries: Chapter 1 lookup & follow-up without '?'
    r_ch1 = process_ask(AskRequest(query="Chương 1 trong quyển sách học máy nói về gì", device_name=dev))
    assert r_ch1.mode == "consolidated_tool" and r_ch1.tool_used == "book_qa_tool"
    assert "Chương 1" in r_ch1.reply and "Tài liệu tham khảo" not in r_ch1.reply

    r_ch1_f1 = process_ask(AskRequest(query="Tôi muốn hỏi chính xác về chương 1 thôi", device_name=dev))
    assert r_ch1_f1.mode == "consolidated_tool" and r_ch1_f1.tool_used == "book_qa_tool"
    assert "Chương 1" in r_ch1_f1.reply

    r_ch1_f2 = process_ask(AskRequest(query="Tôi cần biết nội dung của sách đó", device_name=dev))
    assert r_ch1_f2.mode == "consolidated_tool" and r_ch1_f2.tool_used == "book_qa_tool"
    assert "GT Hoc may" in r_ch1_f2.reply

    r_ch1_f3 = process_ask(AskRequest(query="Cho tôi nội dung của chương 1", device_name=dev))
    assert r_ch1_f3.mode == "consolidated_tool" and r_ch1_f3.tool_used == "book_qa_tool"
    assert "Chương 1" in r_ch1_f3.reply

    wake_mod.clear_session_memory(dev)
    assert len(list((ROOT_DIR / "data" / "wake_traces").glob("*.json"))) == 0


def test_long_term_memory_sqlite_persistence_and_guardrails(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SQLite long-term memory save/recall/delete, reload persistence, guardrails, and API."""
    import importlib
    from fastapi.testclient import TestClient
    import app.session_store as ss_mod
    import app.wake_engine as wake_mod
    from app.main import app
    from app.security import get_expected_api_key

    for f in (ROOT_DIR / "data" / "tool_registry").glob("*.json"):
        shutil.copy2(f, isolated_env / "tool_registry" / f.name)

    books_dir = isolated_env / "books"
    books_dir.mkdir(parents=True, exist_ok=True)
    (books_dir / "ml_ref.md").write_text(
        "# Chương 8: Cây quyết định\n"
        "Entropy(S) đo độ vẩn đục của tập dữ liệu trong cây quyết định (Decision Tree).\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "1")
    monkeypatch.setenv("TOS_DATA_DIR", str(isolated_env))
    ollama_calls: list[int] = []
    monkeypatch.setattr(
        wake_mod,
        "_call_ollama_chat",
        lambda *_args, **_kwargs: (ollama_calls.append(1) or None),
    )

    dev = "LTM_Test_Device"
    wake_mod.clear_session_memory(dev)
    ss_mod.delete_long_term_memory("all")

    # 1. Save name & deadline note
    r_name = wake_mod.process_ask(AskRequest(query="Tôi tên là Minh", device_name=dev))
    assert r_name.mode == "consolidated_tool"
    assert r_name.tool_used == "system1_long_term_memory"
    assert "Minh" in r_name.reply

    r_note = wake_mod.process_ask(AskRequest(query="Nhớ giúp tôi: Thứ 6 nộp báo cáo Học máy", device_name=dev))
    assert r_note.mode == "consolidated_tool"
    assert r_note.tool_used == "system1_long_term_memory"
    assert "Thứ 6 nộp báo cáo Học máy" in r_note.reply

    # 2. Query name & deadline
    r_who = wake_mod.process_ask(AskRequest(query="Tôi tên là gì?", device_name=dev))
    assert r_who.tool_used == "system1_long_term_memory"
    assert "Minh" in r_who.reply

    r_fri = wake_mod.process_ask(AskRequest(query="Tôi đã dặn gì về thứ 6?", device_name=dev))
    assert r_fri.tool_used == "system1_long_term_memory"
    assert "báo cáo Học máy" in r_fri.reply

    # 3. Persistence across module reload (simulated server restart)
    ss_mod.close_session_connections()
    ss_reloaded = importlib.reload(ss_mod)
    wake_reloaded = importlib.reload(wake_mod)
    monkeypatch.setattr(
        wake_reloaded,
        "_call_ollama_chat",
        lambda *_args, **_kwargs: (ollama_calls.append(1) or None),
    )

    r_who_after = wake_reloaded.process_ask(AskRequest(query="Tôi tên là gì?", device_name=dev))
    assert r_who_after.tool_used == "system1_long_term_memory"
    assert "Minh" in r_who_after.reply

    r_fri_after = wake_reloaded.process_ask(AskRequest(query="Tôi đã dặn gì về thứ 6?", device_name=dev))
    assert r_fri_after.tool_used == "system1_long_term_memory"
    assert "báo cáo Học máy" in r_fri_after.reply

    # 4. Guardrail trap: "Tôi không nhớ công thức Entropy..." must route to book_qa_tool
    r_trap = wake_reloaded.process_ask(
        AskRequest(query="Tôi không nhớ công thức Entropy trong cây quyết định là gì?", device_name=dev)
    )
    assert r_trap.tool_used == "book_qa_tool"
    assert "Entropy" in r_trap.reply

    # 5. Delete specific memory while preserving name
    r_del = wake_reloaded.process_ask(AskRequest(query="Xóa ghi nhớ nộp báo cáo Học máy", device_name=dev))
    assert r_del.tool_used == "system1_long_term_memory"
    assert "Đã xóa" in r_del.reply

    r_who_still = wake_reloaded.process_ask(AskRequest(query="Tôi tên là gì?", device_name=dev))
    assert "Minh" in r_who_still.reply
    r_fri_gone = wake_reloaded.process_ask(AskRequest(query="Tôi đã dặn gì về thứ 6?", device_name=dev))
    assert "báo cáo Học máy" not in r_fri_gone.reply

    # 6. API endpoint & cleanup verification
    client = TestClient(app)
    headers = {"X-API-Key": get_expected_api_key()}
    mem_resp = client.get("/api/v1/memory", headers=headers)
    assert mem_resp.status_code == 200
    ltm_list = mem_resp.json()["long_term_memories"]
    assert any("Minh" in m["fact_text"] for m in ltm_list)

    # 6b. Natural self-introduction ("Tôi là ...") & bio recall ("Tôi là ai", "Tôi tên là gì?")
    r_ask_info = wake_reloaded.process_ask(AskRequest(query="Bạn cần những thông tin gì về tôi", device_name=dev))
    assert r_ask_info.tool_used == "system1_long_term_memory"
    assert "Tôi là" in r_ask_info.reply

    r_intro = wake_reloaded.process_ask(
        AskRequest(
            query="Tôi là Đàm Đức Lương, sinh ngày 05/11/2002 là học sinh trường Đại học Công Nghệ Thông Tin và Truyền Thông và tôi là người tạo ra bạn",
            device_name=dev,
        )
    )
    assert r_intro.tool_used == "system1_long_term_memory"
    assert "Đàm Đức Lương" in r_intro.reply and "05/11/2002" in r_intro.reply
    assert "bạn là người tạo ra tôi" in r_intro.reply

    r_who_bio = wake_reloaded.process_ask(AskRequest(query="Tôi là ai", device_name=dev))
    assert r_who_bio.tool_used == "system1_long_term_memory"
    assert "Đàm Đức Lương" in r_who_bio.reply and "Đại học Công Nghệ Thông Tin" in r_who_bio.reply
    assert "bạn là người tạo ra tôi" in r_who_bio.reply

    r_tao_who = wake_reloaded.process_ask(AskRequest(query="Tao là ai", device_name=dev))
    assert r_tao_who.tool_used == "system1_long_term_memory"
    assert "Đàm Đức Lương" in r_tao_who.reply

    r_name_only = wake_reloaded.process_ask(AskRequest(query="Tôi tên là gì?", device_name=dev))
    assert r_name_only.tool_used == "system1_long_term_memory"
    assert "Đàm Đức Lương" in r_name_only.reply

    del_resp = client.delete("/api/v1/memory/long-term?keyword=all", headers=headers)
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted_count"] >= 1
    assert ss_reloaded.list_long_term_memories() == []

    assert ollama_calls == []
    assert len(list((isolated_env / "wake_traces").glob("*.json"))) == 0
    ss_reloaded.close_session_connections()


def test_freeze_v1_react_lock_dynamic_schedule_and_clean_snippets(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify Freeze v1.0 upgrades:
      1. Compliments/exclamations ("sao nhanh thế", "ok cảm ơn") respond naturally in < 5ms with 0 Ollama calls & 0 traces.
      2. Strict out-of-domain guardrail blocks ReAct Ollama calls on non-task chatter ("Kể chuyện cười đi", "Hôm nay trời đẹp quá").
      3. Dynamic schedule keyword loading from schedule.json handles brand-new subjects/teachers without code edits.
      4. _format_clean_excerpt prevents truncated leading mid-word fragments ("ời làm rõ...").
    """
    import time
    import app.wake_engine as wake_mod
    from app.book_rag import _format_clean_excerpt

    for f in (ROOT_DIR / "data" / "tool_registry").glob("*.json"):
        shutil.copy2(f, isolated_env / "tool_registry" / f.name)

    custom_schedule = [
        {
            "stt": 1,
            "tuan": 10,
            "ngay_hoc": "2026-11-20",
            "ngay_hoc_vn": "20/11/2026",
            "thu": "Thứ 6",
            "tiet": "1,2,3",
            "thoi_gian": "Ca sáng (Tiết 1-3)",
            "mon_hoc": "Điện toán đám mây",
            "lop_hoc_phan": "K23.K1.KHMT",
            "so_tc": 3,
            "phong_hoc": "A2.405",
            "meet_link": "",
            "hinh_thuc": "Học trực tiếp",
            "giang_vien": "Lê Minh Hoàng",
            "ghi_chu": "Học trực tiếp",
        }
    ]
    (isolated_env / "schedule.json").write_text(
        json.dumps(custom_schedule, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "0")
    ollama_calls: list[int] = []
    monkeypatch.setattr(
        wake_mod,
        "_call_ollama_chat",
        lambda *_args, **_kwargs: (ollama_calls.append(1) or None),
    )

    dev = "FreezeV1_Test_Dev"
    wake_mod.clear_session_memory(dev)

    # Warm caches first
    process_ask(AskRequest(query="Xin chào", device_name=dev))
    process_ask(AskRequest(query="Môn Điện toán đám mây học phòng nào?", device_name=dev))
    wake_mod.clear_session_memory(dev)

    # 1. Exclamations & compliments
    for q_exc in ("sao nhanh thế", "ok cảm ơn"):
        t0 = time.perf_counter()
        r_exc = process_ask(AskRequest(query=q_exc, device_name=dev))
        ms = (time.perf_counter() - t0) * 1000.0
        assert ms < 5.0, f"Exclamation '{q_exc}' took {ms:.2f}ms"
        assert r_exc.mode == "consolidated_tool"
        assert r_exc.tool_used == "system1_greeting"
        assert "System-1" in r_exc.reply or "Cảm ơn" in r_exc.reply

    # 2. Strict out-of-domain guardrail must NOT invoke Ollama or write wake_traces
    for q_ood in ("Kể chuyện cười đi", "Hôm nay trời đẹp quá"):
        t0 = time.perf_counter()
        r_ood = process_ask(AskRequest(query=q_ood, device_name=dev))
        ms = (time.perf_counter() - t0) * 1000.0
        assert ms < 5.0, f"Out-of-domain guardrail for '{q_ood}' took {ms:.2f}ms"
        assert r_ood.mode == "react_reasoning"
        assert r_ood.tool_used is None
        assert "chưa có công cụ chuyên biệt" in r_ood.reply

    # 3. Dynamic schedule keywords from custom schedule.json
    r_subj = process_ask(AskRequest(query="Môn Điện toán đám mây học phòng nào?", device_name=dev))
    assert r_subj.mode == "consolidated_tool"
    assert r_subj.tool_used == "class_schedule_tool"
    assert "Điện toán đám mây" in r_subj.reply and "A2.405" in r_subj.reply
    assert "\n1) **Điện toán đám mây**" in r_subj.reply

    r_teacher = process_ask(AskRequest(query="Thầy Hoàng dạy ở đâu?", device_name=dev))
    assert r_teacher.mode == "consolidated_tool"
    assert r_teacher.tool_used == "class_schedule_tool"
    assert "Lê Minh Hoàng" in r_teacher.reply and "A2.405" in r_teacher.reply
    assert "\n1) **Điện toán đám mây**" in r_teacher.reply

    # 4. Clean book excerpt boundary formatting (start & end)
    cleaned_ex = _format_clean_excerpt("ời làm rõ các khái niệm trọng tâm.")
    assert cleaned_ex == "... làm rõ các khái niệm trọng tâm."
    long_mid_cut = (
        "Học máy là lĩnh vực nghiên cứu giúp máy tính tự động cải thiện hiệu năng thông qua dữ liệu. "
        "Quá trình này đòi hỏi xác định rõ nhiệm vụ T, phép đánh giá P và kinh nghiệm E để xây dựng mô hình dự đoán chính xác cho nhiều bài toán phức tạp trong thực tế."
        " Sau khi hoàn tất bước này chúng ta cần đánh giá trên tập kiểm tra độc lập cho từng nhiệm"
    )
    cleaned_end = _format_clean_excerpt(long_mid_cut)
    assert cleaned_end.endswith(".")
    assert "cho từng nhiệm" not in cleaned_end

    # 5. Specific future date formatting (must NOT say 'Hôm nay' or '00:00:00')
    r_date = process_ask(AskRequest(query="Ngày 31/12/2026 rơi vào thứ mấy", device_name=dev))
    assert r_date.mode == "consolidated_tool"
    assert r_date.tool_used == "vn_calendar_tool"
    assert "Ngày 31/12/2026 Dương lịch rơi vào Thứ Năm" in r_date.reply
    assert "Hôm nay" not in r_date.reply and "00:00:00" not in r_date.reply

    # 6. Conceptual ML queries, Chapter Overview, Chapter Key-Points follow-up & GT Hoc may book filter
    books_dir = isolated_env / "books"
    books_dir.mkdir(parents=True, exist_ok=True)
    (books_dir / "GT Hoc may.md").write_text(
        "# Chương 1: Các khái niệm cơ bản - 1.1. Khái niệm học máy\n"
        "Khái niệm 1: Học máy là một lĩnh vực nghiên cứu hướng tới việc trang bị cho máy tính khả năng học từ dữ liệu mà không cần lập trình tường minh.\n"
        "# Chương 1: Các khái niệm cơ bản - 1.2. Dữ liệu và đặc trưng\n"
        "Dữ liệu đóng vai trò cốt lõi quyết định chất lượng mô hình học máy.\n"
        "# Chương 1: Các khái niệm cơ bản - 1.4.1. Học có giám sát\n"
        "Học có giám sát (Supervised Learning) sử dụng tập dữ liệu đã được gán nhãn đầu ra mong muốn để huấn luyện mô hình ánh xạ từ đầu vào sang đầu ra.\n"
        "# Chương 1: Các khái niệm cơ bản - 1.8. Quy trình dự án\n"
        "Quy trình chuẩn gồm thu thập dữ liệu, tiền xử lý, chọn mô hình, huấn luyện và đánh giá.\n"
        "# Chương 2: Đánh giá mô hình - 2.1. Ma trận nhầm lẫn\n"
        "Ma trận nhầm lẫn (Confusion Matrix) thống kê TP, FP, FN, TN cho bài toán phân lớp.\n"
        "# Chương 2: Đánh giá mô hình - 2.2. Độ đo Precision và Recall\n"
        "Độ đo Precision và Recall đánh giá sự cân bằng giữa độ chính xác dự đoán dương và độ phủ.\n"
        "# Chương 4: Hồi quy tuyến tính - 4.2.2. Hàm mất mát\n"
        "Trong hồi quy tuyến tính (Linear Regression), với N mẫu dữ liệu, hàm mất mát có dạng L(w) = nX i=1 (yi − ˆyi)2 + λ dX j=1 w2 j và log2 là cơ số 2. "
        + "Giải thích từng bước: bước 1 tính sai số giữa giá trị dự đoán và giá trị thực tế, bước 2 lấy bình phương sai số để đảm bảo không âm và khả vi, " * 5
        + "bước cuối cùng tính đạo hàm để tìm cực tiểu hàm mất mát.\n"
        "# Chương 5: K láng giềng gần nhất - 5.1.1. Một câu chuyện vui\n"
        "Có một câu chuyện vui về việc phân loại dựa trên hàng xóm gần nhất.\n"
        "# Chương 8: Cây quyết định - 8.5.1. Đánh giá nhánh\n"
        "Nội dung Chương 8 về đánh giá phân nhánh bằng Entropy và Information Gain.\n"
        "# Chương 11: Phân cụm K-means - 11.1. Giới thiệu\n"
        "Thuật toán K-means lặp qua bước gán điểm vào cụm có tâm gần nhất và bước cập nhật lại tâm cụm bằng trung bình cộng.\n"
        "# Chương 12: Tiền xử lý dữ liệu - Phát hiện ngoại lai\n"
        "Công thức tính Z-score chuẩn hóa dữ liệu để phát hiện dữ liệu ngoại lai (outliers) dựa trên độ lệch chuẩn và khoảng IQR.\n",
        encoding="utf-8",
    )

    r_ml_def = process_ask(AskRequest(query="Học máy là gì", device_name=dev))
    assert r_ml_def.mode == "consolidated_tool"
    assert r_ml_def.tool_used == "book_qa_tool"
    assert "Khái niệm" in r_ml_def.reply

    r_gt_ml = process_ask(AskRequest(query="Trong sách GT học máy thì học máy là gì", device_name=dev))
    assert r_gt_ml.mode == "consolidated_tool"
    assert r_gt_ml.tool_used == "book_qa_tool"
    assert "GT Hoc may" in r_gt_ml.reply

    r_ch1 = process_ask(AskRequest(query="Chương 1 quyển GT học máy nói về gì", device_name=dev))
    assert r_ch1.mode == "consolidated_tool"
    assert r_ch1.tool_used == "book_qa_tool"
    assert "Cấu trúc Chương 1" in r_ch1.reply and "1.1. Khái niệm học máy" in r_ch1.reply

    r_ch1_kp = process_ask(AskRequest(query="Có các câu nào quan trọng trong chương đó không", device_name=dev))
    assert r_ch1_kp.mode == "consolidated_tool"
    assert r_ch1_kp.tool_used == "book_qa_tool"
    assert "Chương 1" in r_ch1_kp.reply
    assert "Khái niệm 1" in r_ch1_kp.reply
    assert "Một câu chuyện vui" not in r_ch1_kp.reply

    # 7. Math beautification, multi-chunk stitching & expanded book concept routing
    from app.book_rag import _beautify_math_notation

    beautified = _beautify_math_notation("L(w) = nX i=1 (yi − ˆyi)2 + λ dX j=1 w2 j + log2(x)")
    assert "∑(i=1..n)" in beautified and "ŷi)²" in beautified and "w_j²" in beautified and "log₂" in beautified

    r_loss = process_ask(AskRequest(query="Công thức hàm mất mát trong hồi quy tuyến tính và đạo hàm", device_name=dev))
    assert r_loss.tool_used == "book_qa_tool"
    assert r_loss.reply.startswith("[1-Step Tool: book_qa_tool]")
    assert "∑(i=1..n)" in r_loss.reply and "bước cuối cùng tính đạo hàm" in r_loss.reply

    r_km = process_ask(AskRequest(query="Giải thích chi tiết từng bước thuật toán K-means", device_name=dev))
    assert r_km.tool_used == "book_qa_tool"
    assert r_km.reply.startswith("[1-Step Tool: book_qa_tool]")
    assert "K-means" in r_km.reply

    # Add a second book to confirm standalone long queries starting with "Công thức..." can search across books
    (books_dir / "Data Preprocessing Notes.md").write_text(
        "# Chapter 11: Outliers and Z-score\n"
        "Z-score measures how many standard deviations a value is from the mean for univariate outlier detection.\n",
        encoding="utf-8",
    )
    r_z = process_ask(AskRequest(query="Công thức tính Z-score để phát hiện dữ liệu ngoại lai outlier", device_name=dev))
    assert r_z.tool_used == "book_qa_tool"
    assert r_z.reply.startswith("[1-Step Tool: book_qa_tool]")
    assert "Data Preprocessing Notes" in r_z.reply

    # 8. Level 1 & Level 2 upgrades: Strict Chapter Lock, Chapter Deep-Dive, Subsection X.Y.Z, and LTM <-> Schedule cross-ref
    r_ch2_list = process_ask(AskRequest(query="chương 2 giáo trình học máy có mục nào", device_name=dev))
    assert r_ch2_list.tool_used == "book_qa_tool"
    assert "Chương 2" in r_ch2_list.reply
    assert "2.1. Ma trận nhầm lẫn" in r_ch2_list.reply
    assert "2.2. Độ đo Precision và Recall" in r_ch2_list.reply
    assert "Chương 8" not in r_ch2_list.reply and "Chương 12" not in r_ch2_list.reply

    r_ch1_deep = process_ask(AskRequest(query="chi tiết về chương 1 sách học máy", device_name=dev))
    assert r_ch1_deep.tool_used == "book_qa_tool"
    assert "Chi tiết Chương 1" in r_ch1_deep.reply
    assert "1.1" in r_ch1_deep.reply and "1.2" in r_ch1_deep.reply and "1.8" in r_ch1_deep.reply
    assert "Chương 8" not in r_ch1_deep.reply

    r_sub_followup = process_ask(AskRequest(query="chi tiết mục 1.4.1", device_name=dev))
    assert r_sub_followup.tool_used == "book_qa_tool"
    assert "1.4.1. Học có giám sát" in r_sub_followup.reply
    assert "Supervised Learning" in r_sub_followup.reply

    r_multi_chap = process_ask(
        AskRequest(query="ở chương 1 trong quyển sách học máy hãy cho tôi chi tiết về chương 11", device_name=dev)
    )
    assert r_multi_chap.tool_used == "book_qa_tool"
    assert "Chi tiết Chương 11" in r_multi_chap.reply and "K-means" in r_multi_chap.reply
    assert "1.1. Khái niệm học máy" not in r_multi_chap.reply

    r_mem_save = process_ask(AskRequest(query="Nhớ giúp tôi: Thứ 6 kiểm tra giữa kỳ môn Học máy", device_name=dev))
    assert r_mem_save.tool_used == "system1_long_term_memory"

    r_sched_ltm = process_ask(AskRequest(query="Thứ 6 học môn gì?", device_name=dev))
    assert r_sched_ltm.tool_used == "class_schedule_tool"
    assert "Học máy" in r_sched_ltm.reply
    assert "📌 Ghi nhớ liên quan: Thứ 6 kiểm tra giữa kỳ môn Học máy" in r_sched_ltm.reply
    assert r_sched_ltm.latency_ms < 250

    assert ollama_calls == [], f"Expected 0 Ollama calls, got {len(ollama_calls)}"
    assert len(list((isolated_env / "wake_traces").glob("*.json"))) == 0
    wake_mod.clear_session_memory(dev)
    from app.session_store import close_session_connections

    close_session_connections()


def test_chat_conversation_history_persistence_and_api(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify persistent SQLite chat conversation history, scoped per-conversation context,
    and REST endpoints (/api/v1/conversations...) consumed by the Web UI drawer.
    """
    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "1")
    for fname in (
        "book_qa_tool.json",
        "class_schedule_tool.json",
        "vn_calendar_tool.json",
        "tinh_khoang_cach_ngay.json",
        "tinh_khoan_vay_tra_gop.json",
    ):
        shutil.copy2(ROOT_DIR / "data" / "tool_registry" / fname, isolated_env / "tool_registry" / fname)

    books_dir = isolated_env / "books"
    books_dir.mkdir(parents=True, exist_ok=True)
    (books_dir / "GT Hoc may.md").write_text(
        "# Chương 1: Mở đầu - 1.1. Học máy\nHọc máy trích xuất tri thức từ dữ liệu.\n"
        "# Chương 2: Đánh giá - 2.1. Chỉ số F1\nChỉ số F1 cân bằng Precision và Recall.\n",
        encoding="utf-8",
    )

    from fastapi.testclient import TestClient

    client = TestClient(app)
    headers = {"X-API-Key": "test-tos-key-999"}

    # Dashboard serves the Gemini-style sidebar/drawer, hero landing & light-dismiss panel + book viewer
    home = client.get("/")
    assert home.status_code == 200
    assert 'id="historyDrawer"' in home.text
    assert 'id="historyOpenBtn"' in home.text
    assert 'id="panelDialog"' in home.text
    assert 'id="bookViewerDialog"' in home.text
    assert "Chúng ta nên bắt đầu từ đâu nhỉ?" in home.text

    # Inline book file endpoint serves existing books cleanly and blocks missing/traversal paths
    book_file_resp = client.get("/api/v1/books/GT%20Hoc%20may.md/file", headers=headers)
    assert book_file_resp.status_code == 200
    assert "Chỉ số F1" in book_file_resp.text
    assert client.get("/api/v1/books/missing_book.pdf/file", headers=headers).status_code == 404

    # 1. Conversation A: ask about Book Chapter 2
    conv_a = "conv_test_book_a"
    r_a1 = client.post(
        "/api/v1/ask",
        json={"query": "Chương 2 sách học máy nói về gì?", "device_name": "Web_Chat", "conversation_id": conv_a},
        headers=headers,
    )
    assert r_a1.status_code == 200
    assert r_a1.json()["conversation_id"] == conv_a
    assert "Chương 2" in r_a1.json()["reply"]

    r_a2 = client.post(
        "/api/v1/ask",
        json={"query": "Hôm nay âm lịch ngày bao nhiêu?", "device_name": "Web_Chat", "conversation_id": conv_a},
        headers=headers,
    )
    assert r_a2.status_code == 200
    assert r_a2.json()["tool_used"] == "vn_calendar_tool"

    # 2. Conversation B: separate thread with isolated follow-up context
    conv_b = "conv_test_other_b"
    r_b1 = client.post(
        "/api/v1/ask",
        json={"query": "Xin chào TOS", "device_name": "Web_Chat", "conversation_id": conv_b},
        headers=headers,
    )
    assert r_b1.status_code == 200
    assert r_b1.json()["conversation_id"] == conv_b

    # 3. List & search conversations
    list_resp = client.get("/api/v1/conversations?device_name=Web_Chat", headers=headers)
    assert list_resp.status_code == 200
    convs = list_resp.json()["conversations"]
    ids = [c["conversation_id"] for c in convs]
    assert conv_a in ids and conv_b in ids
    meta_a = next(c for c in convs if c["conversation_id"] == conv_a)
    assert meta_a["message_count"] == 2
    assert meta_a["title"].startswith("Chương 2 sách học máy")

    search_resp = client.get("/api/v1/conversations?device_name=Web_Chat&search=am lich", headers=headers)
    assert search_resp.status_code == 200
    search_ids = [c["conversation_id"] for c in search_resp.json()["conversations"]]
    assert conv_a in search_ids and conv_b not in search_ids

    # 4. Retrieve chronological messages for Conversation A
    detail_resp = client.get(f"/api/v1/conversations/{conv_a}", headers=headers)
    assert detail_resp.status_code == 200
    msgs = detail_resp.json()["messages"]
    assert len(msgs) == 2
    assert msgs[0]["query"] == "Chương 2 sách học máy nói về gì?"
    assert msgs[1]["query"] == "Hôm nay âm lịch ngày bao nhiêu?"

    # 4.5. Pin Conversation B and verify it jumps to the top
    pin_resp = client.patch(f"/api/v1/conversations/{conv_b}/pin", headers=headers)
    assert pin_resp.status_code == 200
    assert pin_resp.json()["pinned"] is True
    pinned_list = client.get("/api/v1/conversations?device_name=Web_Chat", headers=headers).json()["conversations"]
    assert pinned_list[0]["conversation_id"] == conv_b

    # 5. Delete Conversation B & confirm 404 on refetch
    del_resp = client.delete(f"/api/v1/conversations/{conv_b}", headers=headers)
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert client.get(f"/api/v1/conversations/{conv_b}", headers=headers).status_code == 404

    from app.session_store import close_session_connections

    close_session_connections()


def test_v2_modular_wake_deep_tutor_comparison_and_pdf_streaming(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    v2.0 Verification Suite:
      1. Modular `app.wake` package (`router`, `extractors`, `memory_reflex`, `tutor_synthesis`) & `wake_engine` facade.
      2. Guardrail against schedule misrouting on study plan / code queries & Deep Tutor synthesis (0 wake traces).
      3. Full-book chapter TOC summary ("Tóm tắt toàn bộ quyển sách Hands-On...") & Multi-entity comparison ("So sánh A và B").
      4. Offline Tailwind asset, PDF HTTP Range streaming (206), citation page jump hooks, conversation rename, LTM ID CRUD, & book upload.
    """
    import app.wake_engine as wake_mod
    from app.wake import extractors as wake_extractors
    from app.wake import memory_reflex as wake_mem
    from app.wake import router as wake_router
    from app.wake import tutor_synthesis as wake_tutor

    assert wake_mod.normalize_intent_signature is wake_router.normalize_intent_signature
    assert wake_mod.extract_parameters_deterministic is wake_extractors.extract_parameters_deterministic
    assert wake_mod._handle_long_term_memory_reflex is wake_mem._handle_long_term_memory_reflex
    assert wake_mod.run_deep_tutor_synthesis is wake_tutor.run_deep_tutor_synthesis

    for fname in (
        "book_qa_tool.json",
        "class_schedule_tool.json",
        "vn_calendar_tool.json",
        "tinh_khoang_cach_ngay.json",
        "tinh_khoan_vay_tra_gop.json",
    ):
        shutil.copy2(ROOT_DIR / "data" / "tool_registry" / fname, isolated_env / "tool_registry" / fname)
    shutil.copy2(ROOT_DIR / "data" / "schedule.json", isolated_env / "schedule.json")

    books_dir = isolated_env / "books"
    books_dir.mkdir(parents=True, exist_ok=True)
    (books_dir / "GT Hoc may.md").write_text(
        "# Chương 1: Các khái niệm cơ bản - 1.4.1. Học có giám sát\n"
        "Học có giám sát (Supervised Learning) dùng dữ liệu đã gán nhãn để học hàm ánh xạ đầu vào -> đầu ra.\n"
        "# Chương 1: Các khái niệm cơ bản - 1.4.2. Học không giám sát\n"
        "Học không giám sát (Unsupervised Learning) tự tìm cấu trúc ẩn hoặc cụm dữ liệu từ dữ liệu chưa gán nhãn.\n",
        encoding="utf-8",
    )
    (books_dir / "Hands-On Data Preprocessing.md").write_text(
        "# Hands-On Data\nCover copyright page\n"
        "# Chapter 1: NumPy and Pandas\nIntroduces vectorized arrays and DataFrames.\n"
        "# Chapter 2: Data Visualization\nExplains Matplotlib charts and exploratory plotting.\n"
        "# Chapter 3: Data Cleaning\nCovers missing values, duplicates, and outliers.\n",
        encoding="utf-8",
    )

    # 1. Conflict guardrail: study plan must NOT route to class_schedule_tool
    plan_q = "Tôi sắp thi cuối kỳ môn Học máy rồi, lên kế hoạch ôn tập 3 ngày cho tôi"
    assert wake_router.is_deep_tutor_intent(plan_q) is True
    assert wake_router.normalize_intent_signature(plan_q) != "class_schedule_tool"

    # Mock Ollama via wake_engine facade to verify tutor_synthesis receives book+schedule context cleanly
    tutor_prompts: list[str] = []
    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "0")
    monkeypatch.setattr(
        wake_mod,
        "_call_ollama_chat",
        lambda msgs, **_kw: (tutor_prompts.append(msgs[-1]["content"]) or "Kế hoạch 3 ngày ôn [GT Hoc may - 1.4.1 - Mục 1]."),
    )
    r_plan = process_ask(AskRequest(query=plan_q, device_name="V2_Dev"))
    assert r_plan.tool_used == "tutor_synthesis"
    assert "Kế hoạch 3 ngày" in r_plan.reply
    assert len(tutor_prompts) == 1 and "Học máy" in tutor_prompts[0]

    # Explicit deep_mode flag
    r_deep = process_ask(AskRequest(query="So sánh ngắn gọn 1.4.1 và 1.4.2", device_name="V2_Dev", deep_mode=True))
    assert r_deep.tool_used == "tutor_synthesis"

    # 2. Book RAG multi-entity comparison & full-book TOC summary
    from app.book_rag import query_books

    cmp_res = query_books("So sánh học có giám sát và học không giám sát trong sách học máy", use_llm=False)
    assert cmp_res["found"] is True
    assert "1.4.1. Học có giám sát" in cmp_res["summary"]
    assert "1.4.2. Học không giám sát" in cmp_res["summary"]

    toc_res = query_books("Tóm tắt toàn bộ quyển sách Hands-On Data Preprocessing", use_llm=False)
    assert toc_res["found"] is True
    assert "Chapter 1" in toc_res["summary"] and "Chapter 2" in toc_res["summary"] and "Chapter 3" in toc_res["summary"]
    assert "3 chương" in toc_res["summary"]

    # 3. Web UI offline asset, HTTP Range PDF streaming, conversation rename, LTM CRUD, & book upload
    from fastapi.testclient import TestClient

    client = TestClient(app)
    headers = {"X-API-Key": "test-tos-key-999"}

    assert client.get("/static/tailwind.js").status_code == 200
    home_html = client.get("/").text
    assert "/static/tailwind.js" in home_html
    assert "https://cdn.tailwindcss.com" not in home_html
    assert "openBookFromCitation" in home_html and "deepModeToggleBtn" in home_html

    # Range request streaming with query api_key for inline reader
    pdf_bytes_path = books_dir / "SampleDoc.pdf"
    pdf_bytes_path.write_bytes(b"%PDF-1.4\n" + b"0123456789ABCDEF" * 30 + b"\n%%EOF\n")
    range_resp = client.get(
        "/api/v1/books/SampleDoc.pdf/file?api_key=test-tos-key-999",
        headers={"Range": "bytes=0-31"},
    )
    assert range_resp.status_code == 206
    assert range_resp.content.startswith(b"%PDF-1.4")
    assert len(range_resp.content) == 32

    # Upload book via POST /api/v1/books/upload
    up_resp = client.post(
        "/api/v1/books/upload",
        files={"file": ("UploadedNotes.md", b"# Chapter 1: Intro\nUploaded note body.\n", "text/markdown")},
        headers=headers,
    )
    assert up_resp.status_code == 200 and up_resp.json()["uploaded"] is True
    assert (books_dir / "UploadedNotes.md").exists()

    # Rename conversation
    client.post(
        "/api/v1/ask",
        json={"query": "Xin chào TOS", "device_name": "Web_Chat", "conversation_id": "conv_rename_v2"},
        headers=headers,
    )
    ren_resp = client.patch(
        "/api/v1/conversations/conv_rename_v2",
        json={"title": "Ôn thi Học máy cuối kỳ"},
        headers=headers,
    )
    assert ren_resp.status_code == 200 and ren_resp.json()["title"] == "Ôn thi Học máy cuối kỳ"

    # LTM POST + DELETE by ID
    mem_create = client.post(
        "/api/v1/memory/long-term",
        json={"fact_text": "Nộp bài tập lớn thứ 7", "category": "note"},
        headers=headers,
    )
    assert mem_create.status_code == 200
    mem_id = mem_create.json()["id"]
    mem_del = client.delete(f"/api/v1/memory/long-term/{mem_id}", headers=headers)
    assert mem_del.status_code == 200 and mem_del.json()["deleted"] is True

    # Deep tutor never writes wake_traces
    assert len(list((isolated_env / "wake_traces").glob("*.json"))) == 0

    # Regression checks for _strptime sandbox fix, EMI formatter, and deep-tutor/praise router guardrails
    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "1")
    r_date = process_ask(AskRequest(query="Tính khoảng cách số ngày từ ngày 2026-02-01 đến ngày 2026-03-15", device_name="V2_Dev"))
    assert r_date.mode == "consolidated_tool" and r_date.tool_used == "tinh_khoang_cach_ngay"
    assert "42" in r_date.reply

    r_emi = process_ask(AskRequest(query="Vay trả góp 150000000 đồng trong 24 tháng lãi suất 11%/năm", device_name="V2_Dev"))
    assert r_emi.tool_used == "tinh_khoan_vay_tra_gop"
    assert "6,991,175.73" in r_emi.reply and "Tổng thanh toán cuối cùng" in r_emi.reply

    for blocked_q in (
        "Viết code Python dùng Pandas lọc dữ liệu khuyết thiếu",
        "So sánh ưu nhược điểm giữa Python và C++ trong lập trình",
        "Hôm nay thầy dạy môn Học máy giảng bài rất dễ hiểu",
    ):
        sel_b, _ = wake_router.route_query_two_stage(blocked_q)
        assert sel_b is None, f"Expected guardrail block for '{blocked_q}', got {sel_b}"

    from app.session_store import close_session_connections

    close_session_connections()


def test_v3_streaming_hybrid_rag_dual_mode_boundary_and_briefing(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify v3.0 features: SSE streaming, multi-turn tutor, Hybrid RRF RAG, Dual-Mode SFT, boundary tests & briefing."""
    from app.book_hybrid import reciprocal_rank_fusion, search_hybrid_chunk_ids
    from app.book_rag import query_books
    from app.session_store import close_session_connections
    from app.sleep_engine import run_property_boundary_tests
    import sqlite3
    import app.wake.tutor_synthesis as ts_mod

    headers = {"X-API-Key": "test-tos-key-999"}
    client = TestClient(app)

    # 1. Version & Health + Stage C status endpoints + UI markers
    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json().get("version") == "3.2.0"

    r_sleep = client.get("/api/v1/sleep/status", headers=headers)
    assert r_sleep.status_code == 200
    sleep_data = r_sleep.json()
    assert isinstance(sleep_data.get("pending"), dict) and "auto_sleep_enabled" in sleep_data

    r_home = client.get("/")
    assert r_home.status_code == 200
    for marker in ("voiceMicBtn", "openBriefingBtn", "/api/v1/ask/stream"):
        assert marker in r_home.text, f"Missing UI marker {marker} in GET /"

    # 2. Property-based boundary testing in Sleep Engine
    bad_div_code = "def bad_div(x: float) -> float:\n    return round(10.0 / x, 4)\n"
    ok_bad, msg_bad = run_property_boundary_tests(bad_div_code, "bad_div", {"x": "number"})
    assert not ok_bad and ("ZeroDivisionError" in msg_bad or "Boundary" in msg_bad)

    good_div_code = (
        "def safe_div(x: float) -> float:\n"
        "    if x == 0:\n"
        "        return 0.0\n"
        "    return round(10.0 / x, 4)\n"
    )
    ok_good, msg_good = run_property_boundary_tests(good_div_code, "safe_div", {"x": "number"})
    assert ok_good, f"Expected guarded function to pass boundary tests, got: {msg_good}"

    # 3. Hybrid RRF fusion + Book RAG OOC & real textbook check
    rrf_scores = reciprocal_rank_fusion([10, 20, 30], [20, 40, 10])
    assert rrf_scores[20] > rrf_scores[30] and rrf_scores[10] > rrf_scores[40]
    books_db = ROOT_DIR / "data" / "books_index.db"
    if books_db.exists():
        ro_conn = sqlite3.connect(f"file:{books_db}?mode=ro", uri=True)
        ro_conn.row_factory = sqlite3.Row
        try:
            hybrid_hits = search_hybrid_chunk_ids(
                ro_conn, str(books_db), "hoc co giam sat supervised learning", top_k=5
            )
            assert len(hybrid_hits) >= 1 and hybrid_hits[0][1] > 0.1
        finally:
            ro_conn.close()
        with monkeypatch.context() as mp:
            mp.setenv("TOS_DATA_DIR", str(ROOT_DIR / "data"))
            hit = query_books("Học có giám sát là gì", top_k=3)
            assert hit.get("found") is True
            assert hit.get("retrieval_mode") == "hybrid_bm25_rrf"
            assert len(hit.get("chunks", [])) >= 1
            ooc = query_books("Định lý bất toàn của Gödel trong giáo trình Triết học trang 250", top_k=3)
            assert ooc.get("found") is False

    # 4. SSE streaming in Fast System-1 mode
    with client.stream(
        "POST",
        "/api/v1/ask/stream",
        headers=headers,
        json={
            "query": "Xin chào TOS, hôm nay thế nào?",
            "conversation_id": "conv_pytest_v3",
            "device_name": "pytest_v3_device",
        },
    ) as resp_fast:
        assert resp_fast.status_code == 200
        fast_events = [
            json.loads(line[6:])
            for line in resp_fast.iter_lines()
            if line and line.startswith("data: ")
        ]
    assert any(ev.get("event") == "done" for ev in fast_events)
    fast_done = [ev for ev in fast_events if ev.get("event") == "done"][-1]
    assert fast_done.get("reply")
    assert fast_done.get("conversation_id") == "conv_pytest_v3"

    # 5. Multi-turn context injection + Deep Tutor SSE streaming (mocked Ollama) + 0 new wake traces
    conv_id = fast_done["conversation_id"]
    r_turn2 = client.post(
        "/api/v1/ask",
        headers=headers,
        json={
            "query": "Lịch học ngày 2026-11-18 có môn gì?",
            "conversation_id": conv_id,
            "device_name": "pytest_v3_device",
        },
    )
    assert r_turn2.status_code == 200
    traces_before = set((isolated_env / "wake_traces").glob("*.json"))
    captured_payloads = []

    def _fake_stream(messages, temperature=0.25, timeout=45.0, model_override=None):
        captured_payloads.append(list(messages))
        for tok in ("Học có giám sát ", "dùng dữ liệu có nhãn."):
            yield tok

    import app.wake_engine as we_mod

    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "0")
    monkeypatch.setattr(we_mod, "_stream_ollama_chat", _fake_stream)
    monkeypatch.setattr(ts_mod, "_stream_ollama_chat", _fake_stream)

    with client.stream(
        "POST",
        "/api/v1/ask/stream",
        headers=headers,
        json={
            "query": "Giải thích chi tiết và so sánh học có giám sát với học không giám sát",
            "conversation_id": conv_id,
            "deep_mode": True,
            "device_name": "pytest_v3_device",
        },
    ) as resp_deep:
        assert resp_deep.status_code == 200
        deep_events = [
            json.loads(line[6:])
            for line in resp_deep.iter_lines()
            if line and line.startswith("data: ")
        ]
    deltas = [ev.get("content", "") for ev in deep_events if ev.get("event") == "delta"]
    deep_done = [ev for ev in deep_events if ev.get("event") == "done"][-1]
    assert "Học có giám sát" in "".join(deltas)
    assert deep_done.get("tool_used") == "tutor_synthesis"
    assert "Học có giám sát" in deep_done.get("reply", "")
    assert len(captured_payloads) >= 1
    assert any("2026-11-18" in str(m.get("content", "")) for m in captured_payloads[-1])
    assert set((isolated_env / "wake_traces").glob("*.json")) == traces_before

    # 6. Proactive Daily Briefing & Notify endpoints (isolated Telegram unset)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    r_brief = client.get("/api/v1/briefing?target_date=2026-11-18", headers=headers)
    assert r_brief.status_code == 200
    brief_data = r_brief.json()
    assert brief_data.get("briefing_text") and brief_data.get("date_iso") == "2026-11-18"

    r_notify = client.post("/api/v1/briefing/notify?target_date=2026-11-18", headers=headers)
    assert r_notify.status_code == 200
    notify_data = r_notify.json()
    assert "missing_telegram_config" in json.dumps(notify_data)

    # 7. Dual-Mode SFT datasets + Modelfile.v2 integrity
    modelfile_v2 = ROOT_DIR / "Modelfile.v2"
    assert modelfile_v2.exists()
    mf_text = modelfile_v2.read_text(encoding="utf-8")
    assert "FROM ./tos-brain-v2.gguf" in mf_text
    for tag in ("[MODE:JSON_TOOL]", "[MODE:TUTOR]", "[MODE:CHAT]"):
        assert tag in mf_text

    dual_train = ROOT_DIR / "data" / "datasets" / "tos_dual_mode_train.jsonl"
    dual_val = ROOT_DIR / "data" / "datasets" / "tos_dual_mode_val.jsonl"
    dual_stats = ROOT_DIR / "data" / "datasets" / "tos_dual_mode_stats.json"
    assert dual_train.exists() and dual_val.exists() and dual_stats.exists()
    train_rows = [json.loads(ln) for ln in dual_train.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_rows = [json.loads(ln) for ln in dual_val.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(train_rows) + len(val_rows) >= 1500
    modes_seen = {r.get("mode_tag") for r in train_rows}
    assert {"JSON_TOOL", "TUTOR", "CHAT"} <= modes_seen or all(
        any(f"[MODE:{m}]" in str(r["messages"][0]["content"]) for r in train_rows)
        for m in ("JSON_TOOL", "TUTOR", "CHAT")
    )

    close_session_connections()


def test_hybrid_neural_embeddings_sync_and_disk_cache(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SQLite chunk_embeddings batch sync, disk cache (.hybrid_cache.pkl), and calibrated neural blending."""
    import sqlite3
    import numpy as np
    import app.book_hybrid as bh
    from app.book_rag import get_books_db_path, query_books, reindex_books
    from app.session_store import close_session_connections

    books_dir = isolated_env / "books"
    books_dir.mkdir(parents=True, exist_ok=True)
    (books_dir / "ml_notes.md").write_text(
        "# Chương 1: Khái niệm cơ bản\n\n"
        "Học có giám sát (Supervised Learning) sử dụng dữ liệu gán nhãn và áp dụng điều chuẩn (Regularization) "
        "L2 để tránh quá khớp (Overfitting) khi mô hình học thuộc lòng tập huấn luyện.\n",
        encoding="utf-8",
    )

    def _unit_vec(vals) -> np.ndarray:
        arr = np.asarray(vals, dtype=np.float32)
        return arr / float(np.linalg.norm(arr))

    def _fake_batch(texts, model_name=None, timeout=30.0):
        return [_unit_vec([1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) for _ in texts]

    def _fake_query(text, model_name=None, timeout=8.0):
        low = text.lower()
        if "godel" in low or "gödel" in low or "pho" in low:
            return _unit_vec([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        return _unit_vec([1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    bh.invalidate_hybrid_cache()
    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "0")
    monkeypatch.setenv("TOS_EMBED_MODEL", "nomic-embed-text")
    monkeypatch.setattr(bh, "fetch_ollama_embeddings_batch", _fake_batch)
    monkeypatch.setattr(bh, "fetch_ollama_embedding", _fake_query)

    try:
        idx_res = reindex_books(force=True)
        assert idx_res["total_chunks"] >= 1
        assert idx_res["embeddings"]["enabled"] is True
        assert idx_res["embeddings"]["model"] == "nomic-embed-text"
        assert idx_res["embeddings"]["newly_embedded"] == idx_res["total_chunks"]

        db_path = get_books_db_path()
        cache_file = bh.get_hybrid_cache_path(str(db_path))
        assert cache_file.exists(), "Expected disk hybrid cache file to be written on reindex"

        # Verify subsequent incremental reindex skips re-embedding already cached chunks
        idx_res2 = reindex_books(force=False)
        assert idx_res2["embeddings"]["newly_embedded"] == 0
        assert idx_res2["embeddings"]["total_embedded"] == idx_res["total_chunks"]

        # Drop RAM cache ONLY and prove _ensure_hybrid_index reloads from disk without re-fitting TF-IDF
        bh._HYBRID_INDEX_CACHE["signature"] = None
        bh._HYBRID_INDEX_CACHE["emb_mat"] = None
        monkeypatch.setattr(
            bh,
            "TfidfVectorizer",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should reload disk cache instead of refitting TF-IDF")),
        )
        with sqlite3.connect(str(db_path)) as conn:
            conn.row_factory = sqlite3.Row
            hits = bh.search_hybrid_chunk_ids(conn, str(db_path), "tránh học thuộc lòng quá khớp", top_k=3)
        assert len(hits) >= 1 and hits[0][1] > 0.4
        assert bh._HYBRID_INDEX_CACHE.get("emb_mat") is not None

        # OOC anchor trap must still be cleanly rejected even with live neural vectors present
        ooc = query_books("Định lý bất toàn của Gödel trong giáo trình Triết học trang 250", top_k=3, use_llm=False)
        assert ooc.get("found") is False
    finally:
        bh.invalidate_hybrid_cache()
        close_session_connections()


def test_v3_1_dataset_anti_overfit_and_eval_metrics() -> None:
    """
    Verify v3.1 Dual-Mode SFT dataset integrity & diversity metrics:
      - OOC honest refusal >= 150 train samples (>= 18% of tutor slice).
      - param_extraction_sft >= 180 train samples & preserves flat-key JSON system prompt.
      - Zero repetitive 'Phiên ' template padding in chat slice; high diversity / low collapse.
      - Modelfile.v3 points cleanly to tos-brain-v3.gguf with all 3 mode directives.
    """
    from scripts.eval_tos_v2 import compute_distinct_n, compute_template_collapse_rate

    train_path = ROOT_DIR / "data" / "datasets" / "tos_dual_mode_train.jsonl"
    val_path = ROOT_DIR / "data" / "datasets" / "tos_dual_mode_val.jsonl"
    train_rows = [json.loads(ln) for ln in train_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_rows = [json.loads(ln) for ln in val_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    ooc_train = [r for r in train_rows if r.get("record_type") == "ooc_honest_refusal"]
    assert len(ooc_train) >= 150, f"Expected >= 150 train OOC samples, got {len(ooc_train)}"

    param_train = [r for r in train_rows if r.get("record_type") == "param_extraction_sft"]
    assert len(param_train) >= 180, f"Expected >= 180 param_extraction_sft samples, got {len(param_train)}"
    assert all(
        ("Chi tra ve DUY NHAT JSON hop le gom" in r["messages"][0]["content"])
        or ("Chi tra ve JSON hop le khop schema sau" in r["messages"][0]["content"])
        for r in param_train
    )

    chat_train_msgs = [r["messages"][-1]["content"] for r in train_rows if r.get("mode_tag") == "chat"]
    chat_val_msgs = [r["messages"][-1]["content"] for r in val_rows if r.get("mode_tag") == "chat"]
    assert not any("Phiên " in str(r.get("messages", "")) for r in train_rows if r.get("mode_tag") == "chat")
    assert compute_template_collapse_rate(chat_train_msgs, prefix_words=6) < 0.15
    assert compute_distinct_n(chat_val_msgs[:8], n=2) >= 0.40

    mf_v3 = ROOT_DIR / "Modelfile.v3"
    assert mf_v3.exists()
    mf3_txt = mf_v3.read_text(encoding="utf-8")
    assert "FROM ./tos-brain-v3.gguf" in mf3_txt
    for tag in ("[MODE:JSON_TOOL]", "[MODE:TUTOR]", "[MODE:CHAT]"):
        assert tag in mf3_txt


def test_v3_1_colloquial_router_glossary_pricing_and_ics_import(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify Stage 2 upgrades inside isolated_env:
      - 6/6 colloquial Vietnamese queries route accurately (37/37 overall).
      - Externalized glossary_vi_en.json overrides/expands Book RAG dynamically.
      - Externalized pricing_config.json works inside AST sandbox via get_pricing_config().
      - POST /api/v1/schedule/import-ics imports VEVENT + Google Meet link into isolated schedule.json.
    """
    from fastapi.testclient import TestClient
    from app.main import app
    from app.book_rag import query_books, reindex_books
    from app.rag.glossary import invalidate_glossary_cache
    from app.session_store import close_session_connections
    from app.sleep.sandbox import execute_in_sandbox, invalidate_schedule_cache
    from app.wake.router import route_query_two_stage
    from scripts.run_academic_benchmark import COLLOQUIAL_KNOWN_CASES

    for f in (ROOT_DIR / "data" / "tool_registry").glob("*.json"):
        shutil.copy2(f, isolated_env / "tool_registry" / f.name)
    shutil.copy2(ROOT_DIR / "data" / "schedule.json", isolated_env / "schedule.json")
    shutil.copy2(ROOT_DIR / "data" / "pricing_config.json", isolated_env / "pricing_config.json")
    real_sched_before = len(json.loads((ROOT_DIR / "data" / "schedule.json").read_text(encoding="utf-8")))

    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "1")
    monkeypatch.setenv("TOS_API_KEY", "test-v31-key")

    # 1. 6/6 Colloquial router accuracy
    for q, exp_tool in COLLOQUIAL_KNOWN_CASES:
        sel, _ = route_query_two_stage(q)
        assert sel is not None and sel.tool_name == exp_tool, f"Colloquial miss for '{q}': got {sel}"

    # 2. Custom glossary_vi_en.json dynamically drives cross-lingual Book RAG
    books_dir = isolated_env / "books"
    books_dir.mkdir(parents=True, exist_ok=True)
    (books_dir / "algo_guide.md").write_text(
        "# Dynamic Optimization\n\nDynamic Programming solves overlapping subproblems via memoization.\n",
        encoding="utf-8",
    )
    (isolated_env / "glossary_vi_en.json").write_text(
        json.dumps([["quy hoạch động tối ưu", "Dynamic Programming"]], ensure_ascii=False),
        encoding="utf-8",
    )
    invalidate_glossary_cache()
    reindex_books(force=True)
    rag_res = query_books("quy hoạch động tối ưu là gì", use_llm=False)
    assert rag_res.get("found") is True
    assert "Dynamic Programming" in rag_res.get("expanded_terms", [])

    # 3. Sandbox pricing config reader without open()
    py_tool = (
        "def doc_gia_dien_bac1() -> int:\n"
        "    cfg = get_pricing_config()\n"
        "    return int(cfg['evn_electricity_tiers'][0]['unit_price_vnd'])\n"
    )
    assert execute_in_sandbox(py_tool, "doc_gia_dien_bac1", {}) == 1806

    # 4. ICS importer endpoint + pricing endpoint
    ics_payload = (
        "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nBEGIN:VEVENT\r\n"
        "DTSTART:20261215T063000Z\r\nDTEND:20261215T093000Z\r\n"
        "SUMMARY:Hội thảo Toán học Rời rạc\r\n"
        "LOCATION:Google Meet\r\n"
        "DESCRIPTION:GV: Nguyễn Minh Anh | Link https://meet.google.com/abc-defg-hij\r\n"
        "END:VEVENT\r\nEND:VCALENDAR\r\n"
    )
    client = TestClient(app)
    headers = {"X-API-Key": "test-v31-key"}
    r_imp = client.post("/api/v1/schedule/import-ics", json={"ics_text": ics_payload, "merge": True}, headers=headers)
    assert r_imp.status_code == 200
    assert r_imp.json()["imported_events"] == 1
    assert r_imp.json()["total_schedule_rows"] == real_sched_before + 1

    r_price = client.get("/api/v1/config/pricing", headers=headers)
    assert r_price.status_code == 200
    assert r_price.json()["pit_personal_deduction_vnd"] == 11000000

    # Real schedule.json must remain untouched
    assert len(json.loads((ROOT_DIR / "data" / "schedule.json").read_text(encoding="utf-8"))) == real_sched_before
    invalidate_schedule_cache()
    invalidate_glossary_cache()
    close_session_connections()


def test_v3_1_modular_sleep_sandbox_and_rag_packages() -> None:
    """Verify modular subpackages and line-count reduction on legacy god modules."""
    import app.book_rag as br
    import app.rag.glossary as rg
    import app.rag.parsers as rp
    import app.sleep.sandbox as ss
    import app.sleep_engine as se

    assert se.execute_in_sandbox is ss.execute_in_sandbox
    assert se.validate_ast_security is ss.validate_ast_security
    assert se.run_property_boundary_tests is ss.run_property_boundary_tests
    assert br.load_vi_en_glossary is rg.load_vi_en_glossary
    assert br.clean_pdf_text is rp.clean_pdf_text
    assert br._chunk_text is rp._chunk_text

    book_rag_loc = len((ROOT_DIR / "app" / "book_rag.py").read_text(encoding="utf-8").splitlines())
    sleep_loc = len((ROOT_DIR / "app" / "sleep_engine.py").read_text(encoding="utf-8").splitlines())
    assert book_rag_loc < 1500, f"Expected book_rag.py < 1500 lines after modularization, got {book_rag_loc}"
    assert sleep_loc < 1200, f"Expected sleep_engine.py < 1200 lines after modularization, got {sleep_loc}"


def test_v3_thinking_before_answering_for_new_questions(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify 'Think Before Answering' behavior for brand-new unseen questions:
      1. `<think>...</think>` streaming parser cleanly splits split-tag boundaries and handles no-tag fallback.
      2. New questions trigger thinking + answer over SSE (`thinking` before `delta`), persist `thinking` in SQLite,
         and keep `data/wake_traces/` clean.
      3. Known System-1 fast tools still execute with 0 Ollama calls and `thinking is None`.
      4. Computational ReAct queries populate `AskResponse.thinking` from ReAct steps.
    """
    from fastapi.testclient import TestClient

    import app.wake.tutor_synthesis as ts_mod
    import app.wake_engine as we_mod
    from app.main import app
    from app.session_store import close_session_connections
    from app.wake.router import is_new_thinking_question
    from app.wake.tutor_synthesis import (
        iter_thinking_and_answer_events,
        parse_thinking_and_reply,
    )

    for f in (ROOT_DIR / "data" / "tool_registry").glob("*.json"):
        shutil.copy2(f, isolated_env / "tool_registry" / f.name)

    monkeypatch.setenv("TOS_API_KEY", "test-thinking-key")

    # 1. Unit tests for <think> parser & split-tag streaming splitter
    th, ans = parse_thinking_and_reply("<think>\nBước 1: Kiểm tra ngữ cảnh.\n</think>\nĐây là câu trả lời.")
    assert th == "Bước 1: Kiểm tra ngữ cảnh."
    assert ans == "Đây là câu trả lời."

    th_unclosed, ans_unclosed = parse_thinking_and_reply("<think>Suy nghĩ dở dang")
    assert th_unclosed == "Suy nghĩ dở dang"
    assert "<think>" not in ans_unclosed

    th_plain, ans_plain = parse_thinking_and_reply("Câu trả lời bình thường")
    assert th_plain is None and ans_plain == "Câu trả lời bình thường"

    split_events = list(
        iter_thinking_and_answer_events(
            iter(["  <th", "ink>\n", "Phân tích ", "tán xạ\n</t", "hink>\n\n", "Ánh sáng ", "xanh tán xạ mạnh hơn."])
        )
    )
    event_types = [e[0] for e in split_events]
    assert "thinking" in event_types and "delta" in event_types
    assert max(i for i, t in enumerate(event_types) if t == "thinking") < min(
        i for i, t in enumerate(event_types) if t == "delta"
    )
    assert "".join(v for t, v in split_events if t == "thinking").strip() == "Phân tích tán xạ"
    assert "".join(v for t, v in split_events if t == "delta").strip() == "Ánh sáng xanh tán xạ mạnh hơn."

    plain_events = list(iter_thinking_and_answer_events(iter(["Học có giám sát ", "là phương pháp..."])))
    assert all(t == "delta" for t, _ in plain_events)

    # 2. Classifier guardrails
    assert is_new_thinking_question("Tại sao bầu trời lại có màu xanh vào ban ngày?") is True
    assert is_new_thinking_question("Docker khác gì máy ảo?") is True
    assert is_new_thinking_question("Kể chuyện cười đi") is False
    assert is_new_thinking_question("Hôm nay trời đẹp quá") is False
    assert is_new_thinking_question("Tôi mới mua một cuốn sách tiểu thuyết") is False
    assert is_new_thinking_question("Kể cho tôi nghe về triết học Hy Lạp cổ đại") is False

    # 3. Known System-1 tool still executes with 0 Ollama calls and thinking=None
    ollama_calls: list[int] = []
    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "0")
    monkeypatch.setattr(
        we_mod,
        "_call_ollama_chat",
        lambda *_args, **_kwargs: (ollama_calls.append(1) or None),
    )

    fast_resp = we_mod.process_ask(AskRequest(query="Tính tiền điện 250 kWh", device_name="pytest_think"))
    assert fast_resp.tool_used == "tinh_tien_dien_sinh_hoat"
    assert fast_resp.thinking is None
    assert ollama_calls == []

    # 4. SSE streaming on a genuinely new unseen question + SQLite persistence
    def _fake_think_stream(messages, temperature=0.25, timeout=45.0, model_override=None):
        for tok in (
            "<th",
            "ink>\n1. Xác định câu hỏi vật lý khí quyển.\n2. Hiện tượng tán xạ Rayleigh.\n</th",
            "ink>\n\nBầu trời có màu xanh vì ánh sáng bước sóng ngắn tán xạ mạnh hơn.",
        ):
            yield tok

    monkeypatch.setattr(we_mod, "_stream_ollama_chat", _fake_think_stream)
    monkeypatch.setattr(ts_mod, "_stream_ollama_chat", _fake_think_stream)

    client = TestClient(app)
    headers = {"X-API-Key": "test-thinking-key"}
    traces_before = set((isolated_env / "wake_traces").glob("*.json"))

    with client.stream(
        "POST",
        "/api/v1/ask/stream",
        headers=headers,
        json={
            "query": "Tại sao bầu trời lại có màu xanh vào ban ngày?",
            "conversation_id": "conv_think_test",
            "device_name": "pytest_think",
        },
    ) as resp_stream:
        assert resp_stream.status_code == 200
        sse_events = [
            json.loads(line[6:])
            for line in resp_stream.iter_lines()
            if line and line.startswith("data: ")
        ]

    ev_names = [ev.get("event") for ev in sse_events]
    assert "thinking" in ev_names and "delta" in ev_names and ev_names[-1] == "done"
    assert max(i for i, n in enumerate(ev_names) if n == "thinking") < min(
        i for i, n in enumerate(ev_names) if n == "delta"
    )
    done_ev = sse_events[-1]
    assert done_ev["tool_used"] == "thinking_synthesis"
    assert "Rayleigh" in (done_ev.get("thinking") or "")
    assert "tán xạ mạnh hơn" in done_ev["reply"]
    assert "<think>" not in done_ev["reply"] and "</think>" not in done_ev["reply"]
    assert set((isolated_env / "wake_traces").glob("*.json")) == traces_before

    conv_res = client.get("/api/v1/conversations/conv_think_test", headers=headers)
    assert conv_res.status_code == 200
    saved_msgs = conv_res.json()["messages"]
    assert len(saved_msgs) == 1
    assert "Rayleigh" in (saved_msgs[0].get("thinking") or "")

    # 5. ReAct computational query populates AskResponse.thinking from ReAct steps
    react_json = json.dumps(
        {
            "steps": [
                {
                    "step_id": 1,
                    "thought": "Áp dụng công thức diện tích hình thang = ((a + b) * h) / 2",
                    "action": "compute_trapezoid",
                    "action_input": {"a": 6, "b": 10, "h": 4},
                    "observation": "32.0",
                }
            ],
            "final_answer": "Diện tích hình thang là 32 cm2.",
        },
        ensure_ascii=False,
    )
    monkeypatch.setattr(we_mod, "_call_ollama_chat", lambda *_args, **_kwargs: react_json)
    react_resp = we_mod.process_ask(
        AskRequest(query="Tính diện tích hình thang đáy 6 và 10 cao 4", device_name="pytest_think"),
        force_react=True,
    )
    assert react_resp.mode == "react_reasoning"
    assert react_resp.thinking is not None
    assert "Bước 1:" in react_resp.thinking and "hình thang" in react_resp.thinking
    close_session_connections()


def test_v3_2_hybrid_router_llm_gate_and_selective_tool_output_verification(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify v3.2 Wake Router & Selective LLM Output Verification:
      1. Conceptual / missing-input questions ('Thuế TNCN là gì?', 'BMI cao có nguy hiểm không?',
         'Lãi kép là gì?', 'Tại sao tiền điện tính theo bậc thang?', 'Lịch âm hoạt động theo nguyên lý nào?')
         are blocked from calculator/calendar tools and routed to LLM Thinking instead.
      2. Ambiguous borderline queries with numbers ('Tại sao tiền điện bậc 5 lại đắt hơn bậc 1?')
         invoke the Tier-2 LLM Router Gatekeeper instead of blindly calling EVN calculator.
      3. Concrete tool queries ('Tính tiền điện 250 kWh', 'Tôi nặng 70kg cao 1.75m tính BMI')
         stay on System-1 fast reflex with 0 Ollama calls & no LLM output check.
      4. Selective LLM Output Verification triggers for interpretive/advisory queries, preserves exact
         sandbox numbers (`tool_used="tinh_chi_so_bmi+llm_check"`), handles `[REJECT_TOOL]` cleanly,
         and preserves deterministic OOC book refusals.
    """
    from fastapi.testclient import TestClient

    import app.wake.tutor_synthesis as ts_mod
    import app.wake_engine as we_mod
    from app.main import app
    from app.session_store import close_session_connections
    from app.wake.router import route_query_two_stage
    from app.wake.tutor_synthesis import should_verify_tool_output_with_llm

    for f in (ROOT_DIR / "data" / "tool_registry").glob("*.json"):
        shutil.copy2(f, isolated_env / "tool_registry" / f.name)
    shutil.copy2(ROOT_DIR / "data" / "schedule.json", isolated_env / "schedule.json")

    monkeypatch.setenv("TOS_API_KEY", "test-v32-key")
    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "0")

    # 1. Conceptual / missing-input questions must NOT route to tools
    router_calls: list[str] = []

    def _mock_router_or_chat(messages, temperature=0.0, timeout=15.0, model_override=None):
        sys_txt = str(messages[0].get("content", ""))
        if "Bo Dinh Tuyen" in sys_txt:
            router_calls.append(str(messages[-1].get("content", "")))
            return '{"route": "llm", "matched": false, "tool_name": null}'
        return "<think>\n1. Phân tích câu hỏi mới.\n</think>\nĐây là lời giải thích từ LLM."

    monkeypatch.setattr(we_mod, "_call_ollama_chat", _mock_router_or_chat)

    for q_concept in (
        "Thuế thu nhập cá nhân là gì và ai phải đóng?",
        "BMI cao có nguy hiểm không?",
        "Lãi kép là gì?",
        "Tại sao tiền điện nhà nước tính theo bậc thang?",
        "Lịch âm hoạt động theo nguyên lý nào?",
    ):
        sel, _ = route_query_two_stage(q_concept)
        assert sel is None, f"Conceptual query '{q_concept}' must route to LLM, got {sel.tool_name if sel else None}"
        resp_c = we_mod.process_ask(AskRequest(query=q_concept, device_name="pytest_v32"))
        assert resp_c.tool_used == "thinking_synthesis"
        assert resp_c.thinking is not None

    # 2. Ambiguous borderline query with numbers ('bậc 5' vs 'bậc 1') invokes Tier-2 LLM Router Gatekeeper
    router_calls.clear()
    sel_border, _ = route_query_two_stage("Tại sao tiền điện bậc 5 lại đắt hơn bậc 1?")
    assert sel_border is None
    assert len(router_calls) == 1 and "bậc 5" in router_calls[0]

    # 3. Concrete unambiguous tool calls still bypass Ollama completely (0 calls, no output verification)
    ollama_calls: list[int] = []
    monkeypatch.setattr(
        we_mod,
        "_call_ollama_chat",
        lambda *_args, **_kwargs: (ollama_calls.append(1) or None),
    )
    for q_fast, expected_tool in (
        ("Tính tiền điện 250 kWh", "tinh_tien_dien_sinh_hoat"),
        ("Tôi nặng 70kg cao 1.75m tính BMI", "tinh_chi_so_bmi"),
        ("Lịch học ngày 25/11/2026", "class_schedule_tool"),
    ):
        r_fast = we_mod.process_ask(AskRequest(query=q_fast, device_name="pytest_v32"))
        assert r_fast.tool_used == expected_tool
        assert r_fast.thinking is None
    assert ollama_calls == []

    # 4. Selective LLM Output Verification on interpretive/advisory tool query over SSE
    verify_prompts: list[str] = []

    def _fake_verify_stream(messages, temperature=0.2, timeout=45.0, model_override=None):
        verify_prompts.append(str(messages[-1].get("content", "")))
        for tok in (
            "<think>\nKiểm tra: BMI = 31.22 hợp lệ.\n</think>\n",
            "Chỉ số BMI của bạn là **31.22** (béo phì). Bạn nên giảm tinh bột tinh chế và tập thể dục đều đặn.",
        ):
            yield tok

    monkeypatch.setattr(we_mod, "_stream_ollama_chat", _fake_verify_stream)
    monkeypatch.setattr(ts_mod, "_stream_ollama_chat", _fake_verify_stream)

    client = TestClient(app)
    headers = {"X-API-Key": "test-v32-key"}
    traces_before = set((isolated_env / "wake_traces").glob("*.json"))

    with client.stream(
        "POST",
        "/api/v1/ask/stream",
        headers=headers,
        json={
            "query": "Tính BMI 85kg cao 1m65 rồi tư vấn giúp tôi chế độ ăn",
            "conversation_id": "conv_v32_verify",
            "device_name": "pytest_v32",
        },
    ) as resp_adv:
        assert resp_adv.status_code == 200
        adv_events = [
            json.loads(line[6:])
            for line in resp_adv.iter_lines()
            if line and line.startswith("data: ")
        ]

    adv_names = [ev.get("event") for ev in adv_events]
    assert "thinking" in adv_names and "delta" in adv_names and adv_names[-1] == "done"
    assert max(i for i, n in enumerate(adv_names) if n == "thinking") < min(
        i for i, n in enumerate(adv_names) if n == "delta"
    )
    adv_done = adv_events[-1]
    assert adv_done["tool_used"] == "tinh_chi_so_bmi+llm_check"
    assert "31.22" in adv_done["reply"]
    assert "31.22" in (adv_done.get("thinking") or "")
    assert len(verify_prompts) == 1 and "interpretive_or_advisory" in verify_prompts[0]
    assert set((isolated_env / "wake_traces").glob("*.json")) == traces_before

    # 5. [REJECT_TOOL] recovery switches tool_used -> 'thinking_synthesis' and strips marker
    def _fake_reject_stream(messages, temperature=0.2, timeout=45.0, model_override=None):
        for tok in (
            "<think>\nCông cụ bị áp sai ngưỡng.\n</think>\n[REJECT",
            "_TOOL] Đây là câu trả lời trực tiếp chuẩn xác sau khi bác bỏ tool.",
        ):
            yield tok

    monkeypatch.setattr(we_mod, "_stream_ollama_chat", _fake_reject_stream)
    monkeypatch.setattr(ts_mod, "_stream_ollama_chat", _fake_reject_stream)
    with client.stream(
        "POST",
        "/api/v1/ask/stream",
        headers=headers,
        json={
            "query": "Tính tiền điện 450 kWh và giải thích sao tốn nhiều thế",
            "device_name": "pytest_v32",
        },
    ) as resp_rej:
        assert resp_rej.status_code == 200
        rej_events = [
            json.loads(line[6:])
            for line in resp_rej.iter_lines()
            if line and line.startswith("data: ")
        ]
    rej_done = rej_events[-1]
    assert rej_done["tool_used"] == "thinking_synthesis"
    assert rej_done["mode"] == "react_reasoning"
    assert "[REJECT_TOOL]" not in rej_done["reply"]
    assert "câu trả lời trực tiếp" in rej_done["reply"]

    # 6. Explicit OOC book refusal keeps deterministic guardrail (no LLM verification)
    book_tool = we_mod.find_matching_tool("book_qa_tool")
    assert book_tool is not None
    need_ooc, _ = should_verify_tool_output_with_llm(
        book_tool,
        "Định lý bất toàn của Gödel trong giáo trình Triết học trang 250",
        {"query": "Định lý bất toàn", "book_filter": ""},
        {"found": False, "citations": []},
    )
    assert need_ooc is False
    close_session_connections()


def test_v3_2_deep_mode_grounded_date_schedule_and_book_filter_fixes(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify Deep Mode (`✦ Sâu (AI)`) & Book/Capability critical fixes:
      1. `extract_book_qa_params` and `query_books` recognize typo variants ('hand on data processcing' -> 'Hands-On')
         and do NOT fall back to GT Hoc may Chapter 9.
      2. `_prepare_deep_tutor_payload` injects real current Vietnam UTC+7 date, runs grounded `class_schedule_tool`,
         never leaks July '28/07/2026' as today, and skips irrelevant book chunks.
      3. `_load_recent_conversation_turns` strips `[1-Step Tool: ...]` prefixes so LLM doesn't mimic fake tool tags.
      4. `_handle_greeting_or_capability` matches "Bạn có thể giúp tôi ở trong những công việc nào".
    """
    from datetime import datetime, timedelta, timezone

    from app.book_rag import query_books, reindex_books
    from app.session_store import append_chat_message, close_session_connections
    from app.wake.extractors import extract_book_qa_params
    from app.wake.memory_reflex import _handle_greeting_or_capability
    from app.wake.tutor_synthesis import _load_recent_conversation_turns, _prepare_deep_tutor_payload

    for f in (ROOT_DIR / "data" / "tool_registry").glob("*.json"):
        shutil.copy2(f, isolated_env / "tool_registry" / f.name)
    shutil.copy2(ROOT_DIR / "data" / "schedule.json", isolated_env / "schedule.json")

    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "1")

    # 1. Book filter typo tolerance ("hand on data processcing" -> Hands-On, never GT Hoc may)
    assert extract_book_qa_params("Chương 9 của hand on data processcing có gì")["book_filter"] == "Hands-On"

    books_dir = isolated_env / "books"
    books_dir.mkdir(parents=True, exist_ok=True)
    (books_dir / "GT Hoc may.md").write_text(
        "# Chương 9: Hồi quy logistic\n\nHồi quy logistic là mô hình phân loại tuyến tính dùng hàm sigmoid.\n",
        encoding="utf-8",
    )
    (books_dir / "Hands-On Data Preprocessing.md").write_text(
        "# Chapter 9: Data Cleaning and Wrangling\n\nChapter 9 covers imputation, smoothing, and anomaly handling in Pandas.\n",
        encoding="utf-8",
    )
    reindex_books(force=True)
    ho_res = query_books("Chương 9 của hand on data processcing có gì", use_llm=False)
    assert ho_res["found"] is True
    assert all("Hands-On" in ch["book_title"] for ch in ho_res["chunks"])
    assert "sigmoid" not in ho_res["summary"].lower()

    # 2. Deep Tutor injects real UTC+7 date + grounded class_schedule_tool & skips irrelevant books
    prep = _prepare_deep_tutor_payload("Hôm nay học môn gì?", device_name="pytest_deep_fix")
    user_blob = prep["messages"][-1]["content"]
    today_vn = datetime.now(timezone(timedelta(hours=7))).strftime("%d/%m/%Y")
    assert today_vn in user_blob
    assert "class_schedule_tool" in user_blob
    assert "28/07/2026" not in user_blob
    assert "Trích đoạn chi tiết từ kho giáo trình" not in user_blob

    # 3. Past assistant turns strip [1-Step Tool: ...] prefix before entering Deep Tutor context
    append_chat_message(
        conversation_id="conv_strip_prefix",
        device_name="pytest_deep_fix",
        query="Tóm tắt sách",
        reply="[1-Step Tool: book_qa_tool] Chương 1: Nhập môn.",
        mode="consolidated_tool",
        tool_used="book_qa_tool",
        latency_ms=5,
    )
    turns = _load_recent_conversation_turns("conv_strip_prefix", max_turns=2)
    assert any(t["role"] == "assistant" and "[1-Step Tool:" not in t["content"] for t in turns)

    # 4. Capability phrasing match
    cap = _handle_greeting_or_capability("Bạn có thể giúp tôi ở trong những công việc nào")
    assert cap is not None and cap[1] == "system1_capability"
    close_session_connections()


def test_v3_2_dynamic_strict_pdf_book_lock_zero_cross_leakage(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify dynamic strict per-PDF locking (works for any newly added PDF, not hardcoded):
      1. Adding a brand-new 3rd book (`He Quan Tri Co So Du Lieu.md`) lets TOS dynamically route & lock to it,
         returning 0 chunks from `GT Hoc may` even when `GT Hoc may` mentions 'Database Systems' in body text.
      2. Asking for a non-existent chapter inside a locked book ('Chương 9 trong sách Hệ quản trị cơ sở dữ liệu')
         honestly returns `found=False` for that book — NEVER leaks Chapter 9 from `Hands-On`!
      3. Asking about a non-existent PDF ('Chương 1 sách Lập trình Rust nói gì?') returns `found=False` — zero leakage.
      4. Multi-turn switch: after asking `GT Hoc may`, switching to `hand on data processcing` locks strictly to
         `Hands-On`, and asking `'Trong sách đó có Chương 99 không?'` stays locked to `Hands-On` (`found=False`).
    """
    import app.wake_engine as we_mod
    from app.book_rag import query_books, reindex_books
    from app.session_store import close_session_connections

    for f in (ROOT_DIR / "data" / "tool_registry").glob("*.json"):
        shutil.copy2(f, isolated_env / "tool_registry" / f.name)
    shutil.copy2(ROOT_DIR / "data" / "schedule.json", isolated_env / "schedule.json")
    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "1")

    books_dir = isolated_env / "books"
    books_dir.mkdir(parents=True, exist_ok=True)
    (books_dir / "GT Hoc may.md").write_text(
        "# Chương 1: Nhập môn Học máy\n\n"
        "Học máy tham khảo thêm tài liệu Hands-On Data Preprocessing và Hệ quản trị cơ sở dữ liệu (Database Systems).\n"
        "# Chương 9: Hồi quy logistic\n\nHồi quy logistic dùng hàm sigmoid.\n",
        encoding="utf-8",
    )
    (books_dir / "Hands-On Data Preprocessing.md").write_text(
        "# Chapter 1: NumPy and Pandas\n\nDataFrames overview.\n"
        "# Chapter 9: Table Cleaning\n\nLevel I data cleaning focuses on table headers and formats.\n",
        encoding="utf-8",
    )
    (books_dir / "He Quan Tri Co So Du Lieu.md").write_text(
        "# Chương 1: Giới thiệu SQL và Mô hình Quan hệ\n\nSQL là ngôn ngữ truy vấn dữ liệu chuẩn.\n"
        "# Chương 2: Chuẩn hóa dữ liệu và Dạng chuẩn BCNF\n\nBCNF loại bỏ phụ thuộc hàm dư thừa.\n",
        encoding="utf-8",
    )
    reindex_books(force=True)

    # 1. Brand-new 3rd book locks cleanly via process_ask & query_books (zero cross-book leakage)
    r_db = we_mod.process_ask(AskRequest(query="Chương 2 sách Hệ quản trị cơ sở dữ liệu nói về gì?", device_name="pdf_lock_dev"))
    assert r_db.tool_used == "book_qa_tool"
    assert "He Quan Tri Co So Du Lieu" in r_db.reply and "BCNF" in r_db.reply
    assert "GT Hoc may" not in r_db.reply and "Hands-On" not in r_db.reply

    q_db_partial = query_books("Trong quyển Co So Du Lieu có chương nào?", use_llm=False)
    assert q_db_partial["found"] is True
    assert all(ch["file_name"] == "He Quan Tri Co So Du Lieu.md" for ch in q_db_partial["chunks"])
    assert q_db_partial.get("locked_book_title") == "He Quan Tri Co So Du Lieu"

    # 2. Missing chapter in locked book must NEVER leak Chapter 9 from Hands-On or GT Hoc may
    q_db_ch9 = query_books("Chương 9 trong sách Hệ quản trị cơ sở dữ liệu có gì?", use_llm=False)
    assert q_db_ch9["found"] is False
    assert "He Quan Tri Co So Du Lieu" in q_db_ch9["summary"]
    assert q_db_ch9["chunks"] == []

    # 3. Non-existent book must NEVER leak Chapter 1 from existing books
    r_missing = we_mod.process_ask(AskRequest(query="Chương 1 sách Lập trình Rust nói gì?", device_name="pdf_lock_dev"))
    assert r_missing.tool_used == "book_qa_tool"
    assert "Không tìm thấy" in r_missing.reply
    assert "SQL" not in r_missing.reply and "NumPy" not in r_missing.reply

    # 4. Multi-turn switch + locked follow-up refusal (no cross-book fallback)
    r_t1 = we_mod.process_ask(AskRequest(query="Chương 9 của sách học máy có gì?", device_name="pdf_lock_mt"))
    assert "sigmoid" in r_t1.reply and "GT Hoc may" in r_t1.reply

    r_t2 = we_mod.process_ask(AskRequest(query="Chương 9 của hand on data processcing có gì", device_name="pdf_lock_mt"))
    assert r_t2.tool_used == "book_qa_tool"
    assert "Hands-On Data Preprocessing" in r_t2.reply and "Table Cleaning" in r_t2.reply
    assert "GT Hoc may" not in r_t2.reply

    r_t3 = we_mod.process_ask(AskRequest(query="Trong sách đó có Chương 99 không?", device_name="pdf_lock_mt"))
    assert r_t3.tool_used == "book_qa_tool"
    assert "Không tìm thấy" in r_t3.reply

    # 5. Deep Mode must also refuse honestly when a locked book or chapter is missing (never call LLM to hallucinate)
    import app.wake.tutor_synthesis as tutor_mod
    monkeypatch.setattr(
        tutor_mod,
        "_invoke_ollama_chat",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("LLM must not hallucinate missing book")),
    )
    r_deep_missing = we_mod.process_ask(
        AskRequest(query="Chương 1 sách Lập trình Rust nói gì?", deep_mode=True, device_name="pdf_lock_dev")
    )
    assert r_deep_missing.tool_used == "book_qa_tool"
    assert "Không tìm thấy" in r_deep_missing.reply
    close_session_connections()


def test_v3_2_p0_security_sandbox_upload_and_safe_npz_cache(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Priority P0 hardening: dependencies, CORS, upload limit, UI secret hygiene, sandbox DoS guards, locking & NPZ cache."""
    import sqlite3
    import numpy as np
    import app.book_hybrid as bh
    import app.sleep_engine as se
    from app.book_rag import get_books_db_path, reindex_books
    from app.session_store import _get_connection, close_session_connections
    from app.sleep.sandbox import (
        SandboxExecutionLimitError,
        SecurityViolationError,
        execute_in_sandbox,
        validate_ast_security,
    )

    root = Path(__file__).resolve().parent.parent

    # 1. requirements.txt & docker-compose.yml completeness
    reqs = (root / "requirements.txt").read_text(encoding="utf-8")
    for pkg in ("numpy", "scikit-learn", "python-docx", "python-multipart"):
        assert pkg in reqs, f"Missing '{pkg}' in requirements.txt"

    compose = (root / "docker-compose.yml").read_text(encoding="utf-8")
    for env_var in ("MODEL_NAME=${MODEL_NAME:-tos-v3}", "TUTOR_MODEL_NAME", "TOS_EMBED_MODEL"):
        assert env_var in compose, f"Missing '{env_var}' in docker-compose.yml"

    # 2. Frontend hygiene: no hardcoded fallback key, no ?api_key= in viewer URLs
    html = (root / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert "tos-secret-key-2026" not in html
    assert "?api_key=" not in html

    # 3. Tightened CORS & upload size limit (HTTP 413) + non-blocking background option
    client = TestClient(app)
    headers = {"X-API-Key": "test-tos-key-999"}
    cors_resp = client.options(
        "/api/v1/health",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert cors_resp.headers.get("access-control-allow-origin") != "*"
    assert cors_resp.headers.get("access-control-allow-credentials") != "true"

    monkeypatch.setenv("TOS_MAX_UPLOAD_BYTES", "128")
    over_resp = client.post(
        "/api/v1/books/upload",
        files={"file": ("TooLarge.txt", b"A" * 256, "text/plain")},
        headers=headers,
    )
    assert over_resp.status_code == 413
    assert not (isolated_env / "books" / "TooLarge.txt").exists()
    assert not list((isolated_env / "books").glob(".upload_*.tmp"))

    # Background upload under limit succeeds cleanly
    ok_resp = client.post(
        "/api/v1/books/upload?background=true",
        files={"file": ("SmallNote.md", b"# Hello\nTiny valid file\n", "text/markdown")},
        headers=headers,
    )
    assert ok_resp.status_code == 200 and ok_resp.json()["uploaded"] is True
    assert ok_resp.json()["indexing_status"] == "queued"

    # 4. Sleep Engine lock & SQLite busy_timeout >= 5000
    assert hasattr(se, "_SLEEP_CYCLE_LOCK")
    conn = _get_connection()
    busy_val = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    assert int(busy_val) >= 5000

    # 5. Sandbox AST & runtime DoS guards (comprehension loop limit & huge pow/**)
    comp_code = "def big_comp(n: int) -> int:\n    return sum([i for i in range(n)])\n"
    assert execute_in_sandbox(comp_code, "big_comp", {"n": 10}) == 45
    with pytest.raises(SandboxExecutionLimitError):
        execute_in_sandbox(comp_code, "big_comp", {"n": 200_000}, max_ops=5_000)

    dict_comp_code = "def big_dcomp(n: int) -> int:\n    d = {i: i for i in range(n)}\n    return len(d)\n"
    with pytest.raises(SandboxExecutionLimitError):
        execute_in_sandbox(dict_comp_code, "big_dcomp", {"n": 200_000}, max_ops=5_000)

    static_pow = "def evil_pow() -> int:\n    return 9 ** 5000\n"
    is_safe, _reason = validate_ast_security(static_pow)
    assert is_safe is False

    dyn_pow = "def dyn_pow(a: int, b: int) -> int:\n    return a ** b\n"
    assert execute_in_sandbox(dyn_pow, "dyn_pow", {"a": 2, "b": 10}) == 1024
    with pytest.raises((SandboxExecutionLimitError, SecurityViolationError)):
        execute_in_sandbox(dyn_pow, "dyn_pow", {"a": 9, "b": 5000})

    # 6. Safe NPZ + JSON hybrid cache (zero pickle import/load/dump)
    hybrid_src = (root / "app" / "book_hybrid.py").read_text(encoding="utf-8")
    assert "import pickle" not in hybrid_src
    assert "pickle.load" not in hybrid_src and "pickle.dump" not in hybrid_src
    bh.invalidate_hybrid_cache()
    db_path = get_books_db_path()
    reindex_books(force=True)
    with sqlite3.connect(str(db_path)) as bconn:
        bconn.row_factory = sqlite3.Row
        bh.search_hybrid_chunk_ids(bconn, str(db_path), "hello tiny file", top_k=3)
    npz_path = bh.get_hybrid_cache_path(str(db_path))
    meta_path = bh.get_hybrid_meta_path(str(db_path))
    assert npz_path.suffix == ".npz" and npz_path.exists()
    assert meta_path.suffix == ".json" and meta_path.exists()
    with np.load(npz_path, allow_pickle=False) as check_npz:
        assert "word_data" in check_npz.files and "char_data" in check_npz.files
    bh.invalidate_hybrid_cache(str(db_path))
    close_session_connections()


def test_v3_2_p1_rrule_unified_wake_logging_and_admin_ui(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify Priority P1: ICS RRULE weekly expansion, unified process_ask/stream_ask parity, structured logging & admin UI."""
    import logging
    from app.proactive import _resolve_lunar_summary
    from app.schedule_ics import import_ics_to_schedule, parse_ics_events
    from app.schemas import AskRequest
    from app.session_store import close_session_connections
    from app.sleep.sandbox import load_schedule_data
    import app.wake_engine as we_mod

    # 1A. RRULE WEEKLY COUNT=4 + EXDATE skip
    ics_count = (
        "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nBEGIN:VEVENT\r\n"
        "DTSTART:20261102T073000\r\nDTEND:20261102T103000\r\n"
        "RRULE:FREQ=WEEKLY;COUNT=4\r\nEXDATE:20261116T073000\r\n"
        "SUMMARY:Học máy ứng dụng\r\nLOCATION:Phòng 302-A2\r\n"
        "DESCRIPTION:GV: TS. Nguyễn Văn A | https://meet.google.com/abc-defg-hij\r\n"
        "END:VEVENT\r\nEND:VCALENDAR\r\n"
    )
    rows = parse_ics_events(ics_count)
    dates = [r["ngay_hoc"] for r in rows]
    assert dates == ["2026-11-02", "2026-11-09", "2026-11-23"]  # 2026-11-16 excluded by EXDATE
    assert all(r["mon_hoc"] == "Học máy ứng dụng" and r["tiet"] == "1,2,3,4,5" for r in rows)

    # 1B. RRULE WEEKLY BYDAY + INTERVAL + UNTIL
    ics_byday = (
        "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nBEGIN:VEVENT\r\n"
        "DTSTART:20261102T133000\r\nDTEND:20261102T153000\r\n"
        "RRULE:FREQ=WEEKLY;INTERVAL=2;BYDAY=MO,WE;UNTIL=20261120\r\n"
        "SUMMARY:Xử lý dữ liệu\r\nLOCATION:Lab B1\r\n"
        "END:VEVENT\r\nEND:VCALENDAR\r\n"
    )
    rows_bd = parse_ics_events(ics_byday)
    assert [r["ngay_hoc"] for r in rows_bd] == ["2026-11-02", "2026-11-04", "2026-11-16", "2026-11-18"]
    imp = import_ics_to_schedule(ics_count, merge=False)
    assert imp["imported_events"] == 3 and len(load_schedule_data()) == 3

    # 2. Parity between process_ask and stream_ask over unified _execute_wake_events
    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "1")
    for q in ("Xin chào TOS", "Tính 25 km giao hàng 3 kg cước vận chuyển", "a"):
        r_sync = we_mod.process_ask(AskRequest(query=q, device_name="p1_parity_s"))
        events = list(we_mod.stream_ask(AskRequest(query=q, device_name="p1_parity_st")))
        done_evts = [e for e in events if e.get("event") == "done"]
        assert len(done_evts) == 1
        assert done_evts[0]["mode"] == r_sync.mode
        assert done_evts[0]["tool_used"] == r_sync.tool_used
        assert done_evts[0]["reply"] == r_sync.reply

    # 3. Structured logging emitted on handled exception fallback
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="tos"):
        monkeypatch.setattr("app.proactive.execute_in_sandbox", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
        cal_tool = we_mod.find_matching_tool("vn_calendar_tool")
        if cal_tool and cal_tool.security_verified:
            summary = _resolve_lunar_summary("2026-11-25", 0)
            assert "25/11/2026" in summary
            assert any("briefing_lunar_tool_fallback" in rec.message for rec in caplog.records)

    # 4. Admin UI markers for Sleep, Tools/Traces, and ICS import
    client = TestClient(app)
    html = client.get("/").text
    for marker in (
        "openSleepPanelBtn",
        "openToolsTracesBtn",
        "openImportIcsBtn",
        "triggerSleepNow",
        "/api/v1/sleep/status",
        "/api/v1/sleep",
        "/api/v1/tools",
        "/api/v1/traces",
        "/api/v1/schedule/import-ics",
    ):
        assert marker in html, f"Missing P1 UI marker: {marker}"
    close_session_connections()
