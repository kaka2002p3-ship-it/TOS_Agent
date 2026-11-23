"""
TOS Agent Automated Evaluation Suite (Stage 4):
  Measures 3 core architectural & model quality metrics:
    1. JSON Format Adherence (%): Valid JSON / Tool-call schema compliance (supports live
       Ollama `tos:latest` verification or offline pipeline verification).
    2. Tool Selection Accuracy (%): Accuracy across 16 consolidated tools + rejection of
       unknown out-of-domain queries (ensuring unknown tasks route to react_reasoning).
    3. Consolidation Speedup: Average end-to-end latency before Sleep (`react_reasoning`)
       vs after Sleep (`consolidated_tool`).

Saves detailed results to data/datasets/eval_report.json.
"""

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.schemas import AskRequest  # noqa: E402
from app.wake_engine import (  # noqa: E402
    _solve_react_deterministic,
    get_ollama_config,
    load_registered_tools,
    process_ask,
    retrieve_top_k_tools,
    route_query_two_stage,
)

REPORT_PATH = BASE_DIR / "data" / "datasets" / "eval_report.json"

KNOWN_TOOL_CASES: List[Tuple[str, str]] = [
    ("Tinh tong tien cho don hang 1500000 dong giam 10% cong thue VAT 8%", "tinh_thue_vat_va_chiet_khau"),
    ("Gui ngan hang tiet kiem 80000000 dong ky han 6 thang lai suat 5.5%/nam", "tinh_lai_suat_tiet_kiem"),
    ("Kiem tra chi so BMI cho nguoi cao 1.72m can nang 68kg", "tinh_chi_so_bmi"),
    ("Tinh hoa don tien dien sinh hoat tieu thu 220 kWh", "tinh_tien_dien_sinh_hoat"),
    ("Quy doi 300 USD sang VND theo ty gia 25400", "quy_doi_ngoai_te"),
    ("Thong ke tong va trung binh day so 12, 24, 36, 48", "thong_ke_day_so"),
    ("Tinh thue TNCN cho thu nhap 32000000 dong co 1 nguoi phu thuoc", "tinh_thue_thu_nhap_ca_nhan"),
    ("Tinh lai kep dau tu 100000000 dong lai 9%/nam trong 4 nam", "tinh_lai_kep_dau_tu"),
    ("Vay tra gop 150000000 dong trong 24 thang lai suat 11%/nam", "tinh_khoan_vay_tra_gop"),
    ('Chuan hoa slug URL cho tieu de: "He thong TOS tu tien hoa 2026"', "chuan_hoa_slug_url"),
    ("Trich xuat tat ca email va link url trong chuoi: Lien he info@tos.vn tai https://tos.vn", "trich_xuat_email_va_url"),
    ('Dem so tu va ky tu trong van ban: "Tro ly AI cuc bo chay nhanh"', "dem_tu_va_ky_tu"),
    ("Tinh khoang cach ngay tu ngay 2026-02-01 den ngay 2026-03-15", "tinh_khoang_cach_ngay"),
    ("Chuyen doi nhiet do 37 do C sang do F va Kelvin", "chuyen_doi_nhiet_do"),
    ("Tinh cuoc van chuyen kien hang nang 3.5kg di quang duong 18km", "tinh_cuoc_van_chuyen"),
    ("Tinh hoa don tien nuoc sinh hoat 22 m3 trong thang", "tinh_tien_nuoc_sinh_hoat"),
    ("Hom nay la ngay may am lich va thu may?", "vn_calendar_tool"),
    ("Lich hoc ngay 25/11/2026 co mon gi va link Google Meet nao?", "class_schedule_tool"),
    ("Trong sach giao trinh giai thich khai niem lan truyen nguoc Backpropagation la gi?", "book_qa_tool"),
]

UNKNOWN_CASES: List[str] = [
    "Viet mot bai tho luc bat ngan ve mua xuan Ha Noi",
    "Thu do cua nuoc Phap la thanh pho nao?",
    "Giai thich su khac biet giua HTTP va WebSocket",
    "Hay ke mot cau chuyen cuoi ngan ve lap trinh vien",
    "Nguyen ly hoat dong cua dong co dot trong la gi?",
    "Cho biet 3 loi ich cua viec ngu du giac moi ngay",
]


def _check_json_adherence_live_ollama() -> Dict[str, Any]:
    """Query live Ollama model (`tos` or configured MODEL_NAME) for JSON format adherence."""
    base_url, model_name = get_ollama_config()
    prompts = [
        (
            "react",
            'Ban la TOS Agent. Chi tra ve DUY NHAT JSON hop le gom {"steps": [{"step_id": 1, "thought": "...", "action": "...", "action_input": {}, "observation": "..."}], "final_answer": "..."} khong kem van ban ngoai JSON.',
            "Tinh tong tien don hang 1000000 dong giam 10% va VAT 8%.",
            {"steps", "final_answer"},
        ),
        (
            "router",
            'Ban la Bo Dinh Tuyen TOS. Chi tra ve DUY NHAT JSON hop le gom {"matched": true/false, "tool_name": "..."} khong kem van ban ngoai JSON.',
            'Yeu cau: "Viet mot bai tho ve bien"\nUng vien: ["tinh_thue_vat_va_chiet_khau", "tinh_chi_so_bmi"]',
            {"matched", "tool_name"},
        ),
        (
            "router",
            'Ban la Bo Dinh Tuyen TOS. Chi tra ve DUY NHAT JSON hop le gom {"matched": true/false, "tool_name": "..."} khong kem van ban ngoai JSON.',
            'Yeu cau: "Tinh BMI cho nguoi cao 1.7m nang 65kg"\nUng vien: ["tinh_thue_vat_va_chiet_khau", "tinh_chi_so_bmi"]',
            {"matched", "tool_name"},
        ),
        (
            "params",
            'Chi tra ve DUY NHAT JSON hop le gom {"amount": number, "discount_pct": number, "vat_pct": number} khong kem van ban ngoai JSON.',
            "Don hang 500000 dong giam 20% va VAT 10%",
            {"amount", "discount_pct", "vat_pct"},
        ),
    ]

    passed = 0
    details: List[Dict[str, Any]] = []
    for kind, sys_msg, user_msg, req_keys in prompts:
        raw_text = ""
        is_valid = False
        err = ""
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(
                    f"{base_url}/chat/completions",
                    json={
                        "model": model_name,
                        "messages": [
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": user_msg},
                        ],
                        "temperature": 0.0,
                    },
                )
            if resp.status_code == 200:
                raw_text = resp.json()["choices"][0]["message"]["content"].strip()
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.IGNORECASE | re.DOTALL).strip()
                parsed = json.loads(cleaned)
                if isinstance(parsed, dict) and req_keys <= set(parsed.keys()):
                    is_valid = True
                else:
                    err = f"Missing required keys {sorted(req_keys)}"
            else:
                err = f"HTTP {resp.status_code}"
        except Exception as exc:
            err = str(exc)

        if is_valid:
            passed += 1
        details.append({"type": kind, "valid_json": is_valid, "error": err, "preview": raw_text[:120]})

    pct = round(passed / len(prompts) * 100.0, 2)
    return {
        "mode": "live_ollama",
        "model": model_name,
        "tested": len(prompts),
        "passed": passed,
        "adherence_pct": pct,
        "details": details,
    }


def _check_json_adherence_offline() -> Dict[str, Any]:
    """Validate serialized JSON schema adherence across all WakeTrace & Tool outputs offline."""
    total = 0
    passed = 0
    for q, expected_tool in KNOWN_TOOL_CASES:
        total += 1
        steps, final_ans = _solve_react_deterministic(expected_tool, q)
        payload = json.dumps(
            {"steps": [s.model_dump() for s in steps], "final_answer": final_ans},
            ensure_ascii=False,
        )
        parsed = json.loads(payload)
        if {"steps", "final_answer"} <= set(parsed.keys()) and len(parsed["steps"]) >= 1:
            passed += 1

    return {
        "mode": "offline_pipeline",
        "model": "deterministic_schema_check",
        "tested": total,
        "passed": passed,
        "adherence_pct": round(passed / total * 100.0, 2) if total else 0.0,
        "details": [],
    }


def run_benchmark(
    live_ollama: bool = False,
    save_report: bool = True,
) -> Dict[str, Any]:
    """
    Execute the complete TOS evaluation benchmark in an isolated temporary data directory
    populated with a copy of data/tool_registry/ so real traces are never altered.
    """
    prev_data_dir = os.getenv("TOS_DATA_DIR")
    prev_disable_ollama = os.getenv("TOS_DISABLE_OLLAMA")

    with tempfile.TemporaryDirectory(prefix="tos_eval_") as tmp_dir:
        tmp_data = Path(tmp_dir) / "data"
        (tmp_data / "wake_traces").mkdir(parents=True, exist_ok=True)
        (tmp_data / "tool_registry").mkdir(parents=True, exist_ok=True)
        (tmp_data / "datasets").mkdir(parents=True, exist_ok=True)

        source_registry = BASE_DIR / "data" / "tool_registry"
        if source_registry.exists():
            for f in source_registry.glob("*.json"):
                shutil.copy2(f, tmp_data / "tool_registry" / f.name)

        os.environ["TOS_DATA_DIR"] = str(tmp_data)
        if not live_ollama:
            os.environ["TOS_DISABLE_OLLAMA"] = "1"
        else:
            os.environ["TOS_DISABLE_OLLAMA"] = "0"

        try:
            tools = load_registered_tools()
            if not tools:
                raise RuntimeError(
                    "No tools found in data/tool_registry/. Run scripts/generate_vn_seed.py first."
                )

            # 1. JSON Format Adherence
            json_eval = (
                _check_json_adherence_live_ollama()
                if live_ollama
                else _check_json_adherence_offline()
            )

            # 2. Tool Selection Accuracy & Vector Retrieval Latency (Stage 3 Two-Stage Router)
            # Temporarily force offline router verification during bulk 22-case speed sweep unless live requested
            known_correct = 0
            unknown_rejected = 0
            retrieval_times_ms: List[float] = []
            failures: List[Dict[str, Any]] = []

            for query, expected_tool in KNOWN_TOOL_CASES:
                t0 = time.perf_counter()
                top_k = retrieve_top_k_tools(query, tools=tools, top_k=3)
                retrieval_times_ms.append((time.perf_counter() - t0) * 1000.0)
                selected, _ = route_query_two_stage(query)
                if selected is not None and selected.tool_name == expected_tool:
                    known_correct += 1
                else:
                    failures.append(
                        {
                            "query": query,
                            "expected": expected_tool,
                            "got": selected.tool_name if selected else None,
                            "top_3": [(t.tool_name, round(s, 3)) for t, s in top_k],
                        }
                    )

            for query in UNKNOWN_CASES:
                t0 = time.perf_counter()
                top_k = retrieve_top_k_tools(query, tools=tools, top_k=3)
                retrieval_times_ms.append((time.perf_counter() - t0) * 1000.0)
                selected, _ = route_query_two_stage(query)
                if selected is None:
                    unknown_rejected += 1
                else:
                    failures.append(
                        {
                            "query": query,
                            "expected": None,
                            "got": selected.tool_name,
                            "top_3": [(t.tool_name, round(s, 3)) for t, s in top_k],
                        }
                    )

            total_routing = len(KNOWN_TOOL_CASES) + len(UNKNOWN_CASES)
            total_correct = known_correct + unknown_rejected

            # 3. Consolidation Speedup (offline: System-1 measurement only; live: real Ollama ReAct vs System-1)
            speed_queries = [q for q, _ in (KNOWN_TOOL_CASES[:4] if live_ollama else KNOWN_TOOL_CASES[:8])]
            before_latencies_ms: List[float] = []
            after_latencies_ms: List[float] = []
            after_tool_hits = 0

            for q in speed_queries:
                if live_ollama:
                    t_b = time.perf_counter()
                    resp_before = process_ask(AskRequest(query=q, device_name="Eval_Bench"), force_react=True)
                    before_latencies_ms.append((time.perf_counter() - t_b) * 1000.0)
                    assert resp_before.mode == "react_reasoning"

                t_a = time.perf_counter()
                resp_after = process_ask(AskRequest(query=q, device_name="Eval_Bench"), force_react=False)
                after_latencies_ms.append((time.perf_counter() - t_a) * 1000.0)
                if resp_after.mode == "consolidated_tool":
                    after_tool_hits += 1

            avg_after_ms = sum(after_latencies_ms) / len(after_latencies_ms)
            if live_ollama and before_latencies_ms:
                avg_before_ms = sum(before_latencies_ms) / len(before_latencies_ms)
                speedup = round(avg_before_ms / avg_after_ms, 2) if avg_after_ms > 0 else 1.0
                consolidation_block: Dict[str, Any] = {
                    "mode": "live",
                    "samples_tested": len(speed_queries),
                    "after_sleep_tool_hits": after_tool_hits,
                    "avg_before_sleep_react_ms": round(avg_before_ms, 3),
                    "avg_after_sleep_tool_ms": round(avg_after_ms, 3),
                    "speedup_factor": speedup,
                }
            else:
                consolidation_block = {
                    "mode": "offline",
                    "samples_tested": len(speed_queries),
                    "after_sleep_tool_hits": after_tool_hits,
                    "avg_before_sleep_react_ms": None,
                    "avg_after_sleep_tool_ms": round(avg_after_ms, 3),
                    "speedup_factor": None,
                    "note": "Offline mode measures System-1 execution only; use --mode live for real Ollama ReAct speedup.",
                }

            report = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "mode": "live" if live_ollama else "offline",
                "registered_tools_count": len(tools),
                "json_format_adherence": json_eval,
                "tool_selection": {
                    "known_cases_total": len(KNOWN_TOOL_CASES),
                    "known_cases_correct": known_correct,
                    "known_accuracy_pct": round(known_correct / len(KNOWN_TOOL_CASES) * 100.0, 2),
                    "unknown_cases_total": len(UNKNOWN_CASES),
                    "unknown_cases_rejected": unknown_rejected,
                    "unknown_rejection_pct": round(unknown_rejected / len(UNKNOWN_CASES) * 100.0, 2),
                    "overall_accuracy_pct": round(total_correct / total_routing * 100.0, 2),
                    "avg_vector_retrieval_ms": round(sum(retrieval_times_ms) / len(retrieval_times_ms), 3),
                    "failures": failures,
                },
                "consolidation_speedup": consolidation_block,
            }

            if save_report:
                REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
                REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

            return report
        finally:
            from app.session_store import close_session_connections

            close_session_connections()
            if prev_data_dir is None:
                os.environ.pop("TOS_DATA_DIR", None)
            else:
                os.environ["TOS_DATA_DIR"] = prev_data_dir
            if prev_disable_ollama is None:
                os.environ.pop("TOS_DISABLE_OLLAMA", None)
            else:
                os.environ["TOS_DISABLE_OLLAMA"] = prev_disable_ollama


def main() -> None:
    parser = argparse.ArgumentParser(description="TOS Agent Automated Evaluation Suite.")
    parser.add_argument(
        "--mode",
        choices=["offline", "live"],
        default="offline",
        help="Benchmark mode: 'offline' (System-1 & retrieval without fake speedup) or 'live' (Ollama ReAct vs System-1).",
    )
    parser.add_argument(
        "--live-ollama",
        action="store_true",
        help="Deprecated alias for --mode live.",
    )
    args = parser.parse_args()
    is_live = args.mode == "live" or args.live_ollama
    report = run_benchmark(live_ollama=is_live, save_report=True)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
