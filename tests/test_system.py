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
    synthesize_tool_with_self_repair,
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


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate TOS_DATA_DIR and disable live Ollama calls for deterministic fast testing."""
    data_dir = tmp_path / "data"
    (data_dir / "wake_traces").mkdir(parents=True, exist_ok=True)
    (data_dir / "tool_registry").mkdir(parents=True, exist_ok=True)
    (data_dir / "datasets").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TOS_DATA_DIR", str(data_dir))
    monkeypatch.setenv("TOS_API_KEY", "test-tos-key-999")
    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "1")
    return data_dir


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
    assert r_health.json().get("version") == "3.0.0"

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
