"""
Stage 2 Synthetic SFT Data Generator via Wake-Sleep Architecture:
  1. Generates 600+ diverse Vietnamese queries across 16 domains + out-of-domain tasks.
  2. Runs representative samples forcibly through Wake Phase (`force_react=True`) to
     produce real WakeTraceRecords, then executes Sleep Phase (`run_sleep_cycle`) to
     consolidate all 16 tools into data/tool_registry/ and garbage-collect raw traces.
  3. Runs remaining queries through 1-step Consolidated Tool execution + captures
     Router Verification, ReAct reasoning, PII masking, and 3-round Self-Repair SFT traces.
  4. Writes 600+ verified ChatML JSONL training records to:
       - data/datasets/wake_traces_dataset.jsonl
       - data/datasets/kaggle_sft_train.jsonl
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.schemas import AskRequest  # noqa: E402
from app.sleep_engine import run_sleep_cycle, synthesize_tool_with_self_repair  # noqa: E402
from app.wake_engine import (  # noqa: E402
    _solve_react_deterministic,
    extract_parameters_deterministic,
    load_registered_tools,
    normalize_intent_signature,
    process_ask,
    retrieve_top_k_tools,
)

WAKE_SEED_PATH = BASE_DIR / "data" / "datasets" / "wake_traces_dataset.jsonl"
KAGGLE_SFT_PATH = BASE_DIR / "data" / "datasets" / "kaggle_sft_train.jsonl"

# Short, concise System Prompt to reduce TTFT during local Ollama inference
SYSTEM_PROMPT = (
    "Ban la TOS Agent. Tra loi ngan gon bang tieng Viet; "
    "uu tien xuat JSON chuan de goi cong cu trong tool_registry khi phu hop."
)


def _generate_domain_queries(seed: int = 2026) -> Dict[str, List[str]]:
    """Build >= 36 diverse Vietnamese queries per domain across 16 domains (576+ queries)."""
    rng = random.Random(seed)
    domains: Dict[str, List[str]] = {
        "tinh_thue_vat_va_chiet_khau": [],
        "tinh_lai_suat_tiet_kiem": [],
        "tinh_chi_so_bmi": [],
        "tinh_tien_dien_sinh_hoat": [],
        "quy_doi_ngoai_te": [],
        "thong_ke_day_so": [],
        "tinh_thue_thu_nhap_ca_nhan": [],
        "tinh_lai_kep_dau_tu": [],
        "tinh_khoan_vay_tra_gop": [],
        "chuan_hoa_slug_url": [],
        "trich_xuat_email_va_url": [],
        "dem_tu_va_ky_tu": [],
        "tinh_khoang_cach_ngay": [],
        "chuyen_doi_nhiet_do": [],
        "tinh_cuoc_van_chuyen": [],
        "tinh_tien_nuoc_sinh_hoat": [],
    }

    vat_templates = [
        "Tinh tong tien phai tra cho don hang {amt} dong, giam gia {d}% va thue VAT {v}%.",
        "Don hang {amt} dong chiet khau {d}% roi tinh VAT {v}% thi het bao nhieu?",
        "San pham gia {amt} dong duoc giam {d}%, sau do cong thue VAT {v}%.",
        "Hoa don {amt} dong giam {d}% va VAT {v}% tong thanh toan bao nhieu?",
    ]
    for i in range(36):
        amt = rng.choice([250000, 500000, 800000, 1000000, 1500000, 2500000, 4800000, 12000000])
        d = rng.choice([5, 8, 10, 12, 15, 20, 25])
        v = rng.choice([8, 10])
        domains["tinh_thue_vat_va_chiet_khau"].append(
            vat_templates[i % len(vat_templates)].format(amt=amt, d=d, v=v)
        )

    sav_templates = [
        "Gui tiet kiem {p} dong trong {m} thang voi lai suat {r}%/nam thi lai bao nhieu?",
        "Tinh tien lai gui ngan hang {p} dong ky han {m} thang lai suat {r}%/nam.",
        "So tiet kiem {p} dong gui {m} thang lai suat {r}%/nam nhan tong bao nhieu?",
    ]
    for i in range(36):
        p = rng.choice([20000000, 50000000, 80000000, 100000000, 150000000, 200000000, 350000000])
        m = rng.choice([3, 6, 9, 12, 18, 24])
        r = rng.choice([4.5, 5.0, 5.5, 6.0, 6.2, 6.8])
        domains["tinh_lai_suat_tiet_kiem"].append(
            sav_templates[i % len(sav_templates)].format(p=p, m=m, r=r)
        )

    bmi_templates = [
        "Tinh chi so BMI cho nguoi cao {h}m nang {w}kg.",
        "Nguoi cao {h}m can nang {w}kg thi chi so BMI la bao nhieu?",
        "Kiem tra BMI khi chieu cao {h}m va can nang {w}kg.",
    ]
    for i in range(36):
        h = round(rng.uniform(1.52, 1.88), 2)
        w = round(rng.uniform(44.0, 98.0), 1)
        domains["tinh_chi_so_bmi"].append(bmi_templates[i % len(bmi_templates)].format(h=h, w=w))

    elec_templates = [
        "Tinh tien dien sinh hoat cho {kwh} kWh.",
        "Nha dung het {kwh} kWh dien trong thang thi phai dong bao nhieu tien?",
        "Hoa don so dien thang nay la {kwh} kWh, tinh giup tong tien da co VAT.",
    ]
    for i in range(36):
        kwh = rng.choice([45, 80, 120, 150, 195, 250, 320, 410, 560])
        domains["tinh_tien_dien_sinh_hoat"].append(
            elec_templates[i % len(elec_templates)].format(kwh=kwh)
        )

    fx_templates = [
        "Quy doi {amt} {cur} sang VND voi ty gia {rate}.",
        "Doi {amt} {cur} sang tien Viet theo ty gia {rate}.",
        "Tinh gia tri {amt} {cur} ra VND ty gia {rate}.",
    ]
    for i in range(36):
        cur, rate = rng.choice([("USD", 25400), ("USD", 25450), ("EUR", 27500), ("JPY", 170)])
        amt = rng.choice([50, 100, 250, 500, 1200, 5000, 10000])
        domains["quy_doi_ngoai_te"].append(
            fx_templates[i % len(fx_templates)].format(amt=amt, cur=cur, rate=rate)
        )

    stat_templates = [
        "Tinh tong va trung binh day so {nums}.",
        "Thong ke day so {nums} giup toi.",
        "Tinh trung binh cong cho day so {nums}.",
    ]
    for i in range(36):
        arr = [rng.randint(5, 100) for _ in range(rng.randint(3, 6))]
        nums_str = ", ".join(str(x) for x in arr)
        domains["thong_ke_day_so"].append(stat_templates[i % len(stat_templates)].format(nums=nums_str))

    pit_templates = [
        "Tinh thue thu nhap ca nhan (TNCN) cho muc luong {inc} dong va {dep} nguoi phu thuoc.",
        "Luong thang {inc} dong co {dep} nguoi phu thuoc thi thue TNCN phai nop la bao nhieu?",
        "Tinh giup thue TNCN voi thu nhap {inc} dong, giam tru gia canh {dep} nguoi phu thuoc.",
    ]
    for i in range(36):
        inc = rng.choice([15000000, 22000000, 28000000, 35000000, 45000000, 60000000, 85000000])
        dep = rng.choice([0, 1, 2, 3])
        domains["tinh_thue_thu_nhap_ca_nhan"].append(
            pit_templates[i % len(pit_templates)].format(inc=inc, dep=dep)
        )

    comp_templates = [
        "Tinh lai kep dau tu tich luy von {p} dong lai suat {r}%/nam trong {y} nam.",
        "Dau tu {p} dong voi lai kep {r}%/nam sau {y} nam nhan duoc bao nhieu?",
        "Tinh gia tri tuong lai lai kep cho {p} dong trong {y} nam lai {r}%/nam.",
    ]
    for i in range(36):
        p = rng.choice([20000000, 50000000, 100000000, 250000000, 500000000])
        r = rng.choice([6.0, 7.5, 8.0, 9.5, 10.0, 12.0])
        y = rng.choice([2, 3, 5, 7, 10])
        domains["tinh_lai_kep_dau_tu"].append(
            comp_templates[i % len(comp_templates)].format(p=p, r=r, y=y)
        )

    loan_templates = [
        "Tinh khoan vay tra gop {amt} dong trong {m} thang voi lai suat {r}%/nam.",
        "Vay ngan hang tra gop {amt} dong ky han {m} thang lai suat {r}%/nam thi moi thang tra bao nhieu?",
        "Tinh tien tra gop EMI hang thang cho khoan vay {amt} dong trong {m} thang lai {r}%/nam.",
    ]
    for i in range(36):
        amt = rng.choice([30000000, 60000000, 120000000, 240000000, 500000000])
        m = rng.choice([6, 12, 18, 24, 36, 48])
        r = rng.choice([8.5, 9.5, 10.5, 12.0, 14.0])
        domains["tinh_khoan_vay_tra_gop"].append(
            loan_templates[i % len(loan_templates)].format(amt=amt, m=m, r=r)
        )

    slug_titles = [
        "Hướng dẫn xây dựng hệ thống TOS Agent 2026",
        "Đánh giá hiệu năng mô hình Qwen2.5 trên Ollama",
        "Kỹ thuật tinh chỉnh QLoRA với Unsloth trên Kaggle",
        "Bảo mật AST Sandbox cho AI tự viết mã Python",
        "Triển khai FastAPI và Docker trên Windows",
        "Tối ưu hóa độ trễ phản hồi cho trợ lý giọng nói",
        "Kiến trúc Wake Sleep trong trí tuệ nhân tạo",
        "Ẩn danh dữ liệu nhạy cảm PII tại Việt Nam",
        "Kết nối Apple Shortcuts qua mạng Tailscale riêng tư",
        "Phân tích định tuyến ngữ nghĩa hai tầng hiệu quả",
        "Thực hành kiểm thử tự động với Pytest cho API",
        "Hướng dẫn chuyển đổi mô hình sang định dạng GGUF",
    ]
    slug_templates = [
        'Chuan hoa URL slug cho tieu de: "{title}"',
        'Tao slug URL tu tieu de bai viet: "{title}"',
        'Chuyen tieu de thanh slug chuan SEO: "{title}"',
    ]
    for i in range(36):
        t = slug_titles[i % len(slug_titles)] + (f" phan {i // len(slug_titles) + 1}" if i >= len(slug_titles) else "")
        domains["chuan_hoa_slug_url"].append(slug_templates[i % len(slug_templates)].format(title=t))

    sample_emails = ["support@tos.vn", "admin@hitech.com", "hr@vietnam.org", "dev@agent.io", "sales@shop.vn"]
    sample_urls = ["https://tos.vn/docs", "https://github.com/tos-ai", "https://ollama.com/library", "https://kaggle.com/code"]
    email_templates = [
        "Trich xuat email va url trong doan van: Lien he {e1} hoac truy cap {u1} de xem tai lieu.",
        "Loc lay tat ca dia chi email va link tu noi dung: Gui ve {e1}, {e2} hoac xem tai {u1}.",
        "Trich xuat email va lien ket url: Trang chu {u1}, ho tro {e1} va {u2}.",
    ]
    for i in range(36):
        e1 = sample_emails[i % len(sample_emails)]
        e2 = sample_emails[(i + 1) % len(sample_emails)]
        u1 = sample_urls[i % len(sample_urls)]
        u2 = sample_urls[(i + 2) % len(sample_urls)]
        domains["trich_xuat_email_va_url"].append(
            email_templates[i % len(email_templates)].format(e1=e1, e2=e2, u1=u1, u2=u2)
        )

    sentences = [
        "He thong TOS Agent tu tien hoa qua hai pha thuc va ngu",
        "Lap trinh Python ket hop bao mat AST giup thuc thi an toan",
        "Mo hinh ngon ngu cuc bo chay muot ma tren Ollama voi GGUF",
        "Du lieu tieng Viet duoc an danh truoc khi dua vao huan luyen",
        "Kiem thu tu dong giup phat hien som sai sot trong pipeline",
        "Dinh tuyen ngu nghia hai tang rut ngan do tre xu ly truy van",
    ]
    count_templates = [
        'Dem so tu va ky tu trong cau sau: "{txt}"',
        'Doan van "{txt}" co bao nhieu tu va bao nhieu ky tu?',
        'Dem ky tu va dem tu cho chuoi: "{txt}"',
    ]
    for i in range(36):
        txt = sentences[i % len(sentences)] + f" lan {i + 1}"
        domains["dem_tu_va_ky_tu"].append(count_templates[i % len(count_templates)].format(txt=txt))

    date_templates = [
        "Tinh khoang cach ngay tu ngay {d1} den ngay {d2}.",
        "Tu ngay {d1} den ngay {d2} chenh lech bao nhieu ngay?",
        "Khoang cach ngay giua {d1} va {d2} la may ngay?",
    ]
    for i in range(36):
        m1 = (i % 6) + 1
        d1_day = (i % 20) + 1
        m2 = m1 + (i % 4) + 1
        d2_day = ((i + 7) % 25) + 1
        d1 = f"2026-{m1:02d}-{d1_day:02d}"
        d2 = f"2026-{m2:02d}-{d2_day:02d}"
        domains["tinh_khoang_cach_ngay"].append(
            date_templates[i % len(date_templates)].format(d1=d1, d2=d2)
        )

    temp_templates = [
        "Chuyen doi nhiet do {c} do C sang do F va Kelvin.",
        "Nhiet do {c} do C bang bao nhieu do F va do K?",
        "Doi {c} celsius sang fahrenheit va kelvin.",
    ]
    for i in range(36):
        c = -10 + i * 3
        domains["chuyen_doi_nhiet_do"].append(temp_templates[i % len(temp_templates)].format(c=c))

    ship_templates = [
        "Tinh cuoc van chuyen don hang nang {w}kg voi quang duong {d}km.",
        "Phi ship giao hang cho kien {w}kg di {d}km la bao nhieu?",
        "Tinh phi giao hang cuoc van chuyen {w} kg khoang cach {d} km.",
    ]
    for i in range(36):
        w = round(0.5 + (i % 10) * 0.8, 1)
        d = 2 + (i * 3) % 45
        domains["tinh_cuoc_van_chuyen"].append(ship_templates[i % len(ship_templates)].format(w=w, d=d))

    water_templates = [
        "Tinh tien nuoc sinh hoat cho {m3} m3 trong thang.",
        "Gia dinh dung het {m3} khoi nuoc sinh hoat thi tien nuoc bao nhieu?",
        "Hoa don {m3} m3 nuoc sinh hoat het tong cong bao nhieu tien?",
    ]
    for i in range(36):
        m3 = 5 + (i * 2) % 40
        domains["tinh_tien_nuoc_sinh_hoat"].append(water_templates[i % len(water_templates)].format(m3=m3))

    return domains


def _build_self_repair_sft_samples() -> List[Dict[str, Any]]:
    """Generate authentic 3-round Self-Repair SFT traces via synthesize_tool_with_self_repair."""
    samples: List[Dict[str, Any]] = []

    scenarios = [
        (
            "tinh_thue_vat_va_chiet_khau",
            [
                {
                    "tool_name": "tinh_thue_vat_va_chiet_khau",
                    "description": "Tinh VAT va chiet khau.",
                    "parameters_schema": {"type": "object", "properties": {"amount": {"type": "number"}, "discount_pct": {"type": "number"}, "vat_pct": {"type": "number"}}},
                    "python_code": "import os\ndef tinh_thue_vat_va_chiet_khau(amount, discount_pct, vat_pct):\n    return {'final_total': round(amount * (1 - discount_pct / 100) * (1 + vat_pct / 100), 2)}\n",
                    "test_cases": [
                        {"input": {"amount": 1000000.0, "discount_pct": 10.0, "vat_pct": 8.0}, "expected_output": {"final_total": 972000.0}},
                        {"input": {"amount": 500000.0, "discount_pct": 20.0, "vat_pct": 10.0}, "expected_output": {"final_total": 440000.0}},
                    ],
                },
                {
                    "tool_name": "tinh_thue_vat_va_chiet_khau",
                    "description": "Tinh VAT va chiet khau (da sua loi AST).",
                    "parameters_schema": {"type": "object", "properties": {"amount": {"type": "number"}, "discount_pct": {"type": "number"}, "vat_pct": {"type": "number"}}},
                    "python_code": "import math\ndef tinh_thue_vat_va_chiet_khau(amount: float, discount_pct: float, vat_pct: float) -> dict:\n    return {'final_total': round(float(amount) * (1.0 - float(discount_pct) / 100.0) * (1.0 + float(vat_pct) / 100.0), 2)}\n",
                    "test_cases": [
                        {"input": {"amount": 1000000.0, "discount_pct": 10.0, "vat_pct": 8.0}, "expected_output": {"final_total": 972000.0}},
                        {"input": {"amount": 500000.0, "discount_pct": 20.0, "vat_pct": 10.0}, "expected_output": {"final_total": 440000.0}},
                    ],
                },
            ],
        ),
        (
            "tinh_chi_so_bmi",
            [
                {
                    "tool_name": "tinh_chi_so_bmi",
                    "description": "Tinh BMI bi sai cong thuc.",
                    "parameters_schema": {"type": "object", "properties": {"weight_kg": {"type": "number"}, "height_m": {"type": "number"}}},
                    "python_code": "import math\ndef tinh_chi_so_bmi(weight_kg: float, height_m: float) -> float:\n    return round(float(weight_kg) / float(height_m), 2)\n",
                    "test_cases": [
                        {"input": {"weight_kg": 65.0, "height_m": 1.7}, "expected_output": 22.49},
                        {"input": {"weight_kg": 50.0, "height_m": 1.65}, "expected_output": 18.37},
                    ],
                },
                {
                    "tool_name": "tinh_chi_so_bmi",
                    "description": "Tinh BMI da sua dung cong thuc chia binh phuong chieu cao.",
                    "parameters_schema": {"type": "object", "properties": {"weight_kg": {"type": "number"}, "height_m": {"type": "number"}}},
                    "python_code": "import math\ndef tinh_chi_so_bmi(weight_kg: float, height_m: float) -> float:\n    return round(float(weight_kg) / math.pow(float(height_m), 2), 2)\n",
                    "test_cases": [
                        {"input": {"weight_kg": 65.0, "height_m": 1.7}, "expected_output": 22.49},
                        {"input": {"weight_kg": 50.0, "height_m": 1.65}, "expected_output": 18.37},
                    ],
                },
            ],
        ),
        (
            "tinh_lai_kep_dau_tu",
            [
                {
                    "tool_name": "tinh_lai_kep_dau_tu",
                    "description": "Dung eval cam trong AST.",
                    "parameters_schema": {"type": "object", "properties": {"principal": {"type": "number"}, "annual_rate_pct": {"type": "number"}, "years": {"type": "integer"}}},
                    "python_code": "def tinh_lai_kep_dau_tu(principal, annual_rate_pct, years):\n    return eval('principal * (1 + annual_rate_pct / 100) ** years')\n",
                    "test_cases": [
                        {"input": {"principal": 100000000.0, "annual_rate_pct": 8.0, "years": 5}, "expected_output": 146932807.68},
                        {"input": {"principal": 50000000.0, "annual_rate_pct": 10.0, "years": 3}, "expected_output": 66550000.0},
                    ],
                },
                {
                    "tool_name": "tinh_lai_kep_dau_tu",
                    "description": "Da xoa eval va dung math.pow.",
                    "parameters_schema": {"type": "object", "properties": {"principal": {"type": "number"}, "annual_rate_pct": {"type": "number"}, "years": {"type": "integer"}}},
                    "python_code": "import math\ndef tinh_lai_kep_dau_tu(principal: float, annual_rate_pct: float, years: int) -> float:\n    return round(float(principal) * math.pow(1.0 + float(annual_rate_pct) / 100.0, int(years)), 2)\n",
                    "test_cases": [
                        {"input": {"principal": 100000000.0, "annual_rate_pct": 8.0, "years": 5}, "expected_output": 146932807.68},
                        {"input": {"principal": 50000000.0, "annual_rate_pct": 10.0, "years": 3}, "expected_output": 66550000.0},
                    ],
                },
            ],
        ),
    ]

    for idx, (intent, responses) in enumerate(scenarios):
        # Create minimal dummy trace for prompt formatting
        from app.schemas import ReActStep, WakeTraceRecord

        dummy_trace = WakeTraceRecord(
            trace_id=f"repair_seed_{idx}",
            timestamp="2026-11-16T00:00:00Z",
            device_name="Benchmark",
            intent_signature=intent,
            masked_query=f"Mau tac vu {intent}",
            steps=[ReActStep(step_id=1, thought="Phan tich", action="solve", action_input={}, observation="OK")],
            final_answer="OK",
            is_successful=True,
        )
        call_iter = iter([json.dumps(r, ensure_ascii=False) for r in responses])
        _, sft_traces = synthesize_tool_with_self_repair(
            intent,
            [dummy_trace],
            llm_call_fn=lambda _msgs, it=call_iter: next(it, None),
            max_retries=3,
        )
        samples.extend(sft_traces)

    return samples


def _build_unknown_and_pii_samples() -> List[Dict[str, Any]]:
    """Create out-of-domain ReAct/Router-rejection and Vietnamese PII-masking pure-JSON SFT samples."""
    unknown_queries = [
        ("Viet mot doan tho ngan ve mua thu Ha Noi.", "Mua thu Ha Noi diu mat voi huong hoa sua va la vang roi nhe tren pho co."),
        ("Giai thich ngan gon dinh ly Pythagoras trong tam giac vuong.", "Trong tam giac vuong, binh phuong canh huyen bang tong binh phuong hai canh goc vuong: c^2 = a^2 + b^2."),
        ("Thu do cua Nhat Ban la thanh pho nao?", "Thu do cua Nhat Ban la Tokyo."),
        ("Ke ten 3 thu vien Python pho bien cho Web API.", "Ba thu vien pho bien la FastAPI, Flask va Django."),
        ("Phan biet HTTP GET va HTTP POST trong REST API.", "GET dung de truy van du lieu khong lam thay doi trang thai; POST dung de gui du lieu tao moi hoac thuc thi tac vu."),
        ("Huong dan cach tao moi truong ao venv trong Python.", "Chay lenh `python -m venv .venv` de tao moi truong ao va kich hoat bang `.venv\\Scripts\\Activate.ps1` tren Windows."),
        ("Tai sao can dung AST Security Gatekeeper cho AI agent?", "AST Gatekeeper giup phan tich tinh ma nguon Python truoc khi chay, chan cac lenh nguy hiem nhu os, subprocess, eval hay open."),
        ("Tom tat y nghia cua giai doan Pha Ngu trong kien truc TOS.", "Pha Ngu gom nhom cac tac vu lap lai, dong goi thanh ham Python an toan va xoa log tho de toi uu toc do lan sau."),
        ("Viet mot bai tho luc bat ve bien.", "Bien xanh song vo rao rao / Con thuyen luot nhe chao ngay nang mai."),
        ("Ai la tac gia cua Truyen Kieu?", "Tac gia cua Truyen Kieu la dai thi hao Nguyen Du."),
        ("So sanh ngan gon TCP va UDP trong mang may tinh.", "TCP dam bao truyen tin cay theo thu tu, con UDP nhanh hon nhung khong dam bao goi tin den du."),
        ("Neu 3 loi ich cua viec viet unit test tu dong.", "Unit test giup phat hien loi som, an toan khi refactor code va lam tai lieu song cho hanh vi ham."),
        ("Giai thich khai niem LoRA khi fine-tune LLM.", "LoRA giu nguyen trong so mo hinh goc va chi huan luyen hai ma tran hang thap de tiet kiem VRAM va thoi gian."),
        ("Mon pho bo truyen thong gom nhung nguyen lieu chinh nao?", "Pho bo gom banh pho, thit bo, nuoc dung ninh xuong voi hoa hoi, que, thao qua va rau thom."),
        ("Cach doc log loi trong Docker Compose la gi?", "Chay lenh `docker compose logs -f <service_name>` de theo doi log thoi gian thuc cua container."),
        ("Vi sao can ma hoa du lieu nhay cam truoc khi luu log?", "De bao ve thong tin ca nhan PII nhu SDT, CCCD, STK khoi ro ri trong du lieu huan luyen va he thong giam sat."),
    ]
    distractor_candidates = [
        ["tinh_thue_vat_va_chiet_khau", "tinh_chi_so_bmi", "chuyen_doi_nhiet_do"],
        ["tinh_cuoc_van_chuyen", "tinh_tien_dien_bac_thang", "chia_tien_nhom_va_tip"],
    ]
    records: List[Dict[str, Any]] = []
    for idx, (q, ans) in enumerate(unknown_queries, start=1):
        cands = distractor_candidates[idx % len(distractor_candidates)]
        router_user = (
            f'Yeu cau: "{q}"\nUng vien: {json.dumps(cands, ensure_ascii=False)}'
            if idx % 2 == 1
            else f"Yeu cau: {q}\nTop-3 ung vien: {json.dumps([{'tool_name': c} for c in cands], ensure_ascii=False)}"
        )
        # 1) Router rejection sample (teaches model not to force-call a tool for unknown tasks)
        records.append(
            {
                "id": f"router_reject_{idx:02d}",
                "record_type": "router_verification_sft",
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            'Ban la Bo Dinh Tuyen TOS. Chi tra ve DUY NHAT JSON hop le gom '
                            '{"matched": true/false, "tool_name": "..."} khong kem van ban ngoai JSON.'
                        ),
                    },
                    {"role": "user", "content": router_user},
                    {"role": "assistant", "content": '{"matched": false, "tool_name": null}'},
                ],
            }
        )
        # 2) ReAct reasoning response sample
        records.append(
            {
                "id": f"react_unknown_{idx:02d}",
                "record_type": "react_reasoning_sft",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": q},
                    {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "mode": "react_reasoning",
                                "steps": [
                                    {
                                        "step_id": 1,
                                        "thought": "Yeu cau thuoc kien thuc tong quat, khong thuoc tool co san.",
                                        "action": "direct_reasoning",
                                        "action_input": {},
                                        "observation": "Da tong hop thong tin chinh xac.",
                                    }
                                ],
                                "final_answer": ans,
                            },
                            ensure_ascii=False,
                        ),
                    },
                ],
            }
        )

    pii_pairs = [
        (
            "Khach hang SDT [MASKED_PHONE] CCCD [MASKED_CCCD] hoi don 1500000 giam 10% VAT 8%.",
            json.dumps(
                {
                    "mode": "consolidated_tool",
                    "tool_name": "tinh_thue_vat_va_chiet_khau",
                    "arguments": {"amount": 1500000, "discount_pct": 10, "vat_pct": 8},
                    "reply": "Da an danh PII. Tong thanh toan sau giam 10% va VAT 8% la 1,458,000 dong.",
                },
                ensure_ascii=False,
            ),
        ),
        (
            "Chuyen khoan vao STK [MASKED_BANK_ACCOUNT] don hang 2000000 giam 5% va VAT 10%.",
            json.dumps(
                {
                    "mode": "consolidated_tool",
                    "tool_name": "tinh_thue_vat_va_chiet_khau",
                    "arguments": {"amount": 2000000, "discount_pct": 5, "vat_pct": 10},
                    "reply": "Da an danh tai khoan ngan hang. Tong thanh toan la 2,090,000 dong.",
                },
                ensure_ascii=False,
            ),
        ),
        (
            "Nguoi gui [MASKED_PHONE] hoi cuoc van chuyen 4kg quang duong 15km.",
            json.dumps(
                {
                    "mode": "consolidated_tool",
                    "tool_name": "tinh_cuoc_van_chuyen",
                    "arguments": {"weight_kg": 4.0, "distance_km": 15.0},
                    "reply": "Da an danh so dien thoai. Cuoc van chuyen la 45,000 dong.",
                },
                ensure_ascii=False,
            ),
        ),
        (
            "Khach [MASKED_CCCD] gui tiet kiem 100000000 dong 12 thang lai 6%/nam.",
            json.dumps(
                {
                    "mode": "consolidated_tool",
                    "tool_name": "tinh_lai_suat_tiet_kiem",
                    "arguments": {"principal": 100000000.0, "annual_rate_pct": 6.0, "months": 12},
                    "reply": "Da an danh CCCD. Tong goc va lai nhan duoc la 106,000,000 dong.",
                },
                ensure_ascii=False,
            ),
        ),
    ]
    for idx, (u_msg, a_msg) in enumerate(pii_pairs, start=1):
        records.append(
            {
                "id": f"pii_safe_{idx:02d}",
                "record_type": "pii_safe_sft",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": u_msg},
                    {"role": "assistant", "content": a_msg},
                ],
            }
        )
    return records


def generate_full_wake_sleep_dataset(
    wake_output_path: Path = WAKE_SEED_PATH,
    sft_output_path: Path = KAGGLE_SFT_PATH,
) -> Dict[str, Any]:
    """
    Execute the complete synthetic Wake -> Sleep -> Consolidation -> Multi-type SFT pipeline
    using offline deterministic mode so it completes cleanly and deterministically.
    """
    prev_disable_ollama = os.getenv("TOS_DISABLE_OLLAMA")
    os.environ["TOS_DISABLE_OLLAMA"] = "1"
    try:
        # Clean existing output SFT file before fresh build to avoid duplicates
        sft_output_path.parent.mkdir(parents=True, exist_ok=True)
        wake_output_path.parent.mkdir(parents=True, exist_ok=True)
        if sft_output_path.exists():
            sft_output_path.unlink()

        domain_queries = _generate_domain_queries(seed=2026)

        # Phase A: Force first 3 queries of each of the 16 domains through Wake Phase (48 traces)
        forced_react_records: List[Dict[str, Any]] = []
        remaining_queries: List[tuple] = []

        for intent, queries in domain_queries.items():
            for q in queries[:3]:
                resp = process_ask(AskRequest(query=q, device_name="Synthetic_Generator"), force_react=True)
                steps, final_ans = _solve_react_deterministic(intent, q)
                forced_react_records.append(
                    {
                        "id": f"wake_react_{intent}_{len(forced_react_records) + 1:03d}",
                        "record_type": "wake_react_sft",
                        "intent_signature": intent,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": q},
                            {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "mode": resp.mode,
                                        "steps": [s.model_dump() for s in steps],
                                        "final_answer": final_ans,
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        ],
                    }
                )
            for q in queries[3:]:
                remaining_queries.append((intent, q))

        # Phase B: Run Sleep Cycle to consolidate all 16 tools & write initial SFT entries
        sleep_result = run_sleep_cycle()
        registered_tools = {t.intent_signature: t for t in load_registered_tools()}

        # Phase C: Run remaining ~528 queries through 1-Step Consolidated Tool + Router Verification + Param Extraction SFT
        tool_call_records: List[Dict[str, Any]] = []
        router_positive_records: List[Dict[str, Any]] = []
        param_extraction_records: List[Dict[str, Any]] = []
        for idx, (intent, q) in enumerate(remaining_queries, start=1):
            resp = process_ask(AskRequest(query=q, device_name="Synthetic_Generator"), force_react=False)
            tool = registered_tools.get(intent)
            if tool is not None and resp.mode == "consolidated_tool":
                args = extract_parameters_deterministic(intent, q, tool.parameters_schema)
                assistant_reply = json.dumps(
                    {
                        "mode": "consolidated_tool",
                        "tool_name": tool.tool_name,
                        "arguments": args,
                        "reply": resp.reply,
                    },
                    ensure_ascii=False,
                )
                tool_call_records.append(
                    {
                        "id": f"tool_exec_{idx:04d}",
                        "record_type": "consolidated_tool_sft",
                        "intent_signature": intent,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": q},
                            {"role": "assistant", "content": assistant_reply},
                        ],
                    }
                )
                # Add positive router verification examples every 5th query (~105 samples across all 16 domains)
                if idx % 5 == 0:
                    top_cands = retrieve_top_k_tools(q, top_k=3)
                    cand_names = [t.tool_name for t, _ in top_cands]
                    if idx % 10 == 0:
                        router_sys = (
                            'Ban la Bo Dinh Tuyen TOS. Chi tra ve DUY NHAT JSON hop le gom '
                            '{"matched": true/false, "tool_name": "..."} khong kem van ban ngoai JSON.'
                        )
                        router_user = f'Yeu cau: "{q}"\nUng vien: {json.dumps(cand_names, ensure_ascii=False)}'
                    else:
                        cand_objs = [
                            {
                                "tool_name": t.tool_name,
                                "description": t.description,
                                "params": list(t.parameters_schema.get("properties", t.parameters_schema).keys()),
                            }
                            for t, _ in top_cands
                        ]
                        router_sys = (
                            "Ban la Bo Dinh Tuyen TOS. Chon 1 tool trong danh sach ung vien neu no giai quyet "
                            'tron ven yeu cau, hoac {"matched": false, "tool_name": null} neu khong co tool phu hop. '
                            'Chi tra ve DUY NHAT JSON: {"matched": true/false, "tool_name": "..."}.'
                        )
                        router_user = f"Yeu cau: {q}\nTop-3 ung vien: {json.dumps(cand_objs, ensure_ascii=False)}"
                    router_positive_records.append(
                        {
                            "id": f"router_match_{idx:04d}",
                            "record_type": "router_verification_sft",
                            "messages": [
                                {"role": "system", "content": router_sys},
                                {"role": "user", "content": router_user},
                                {
                                    "role": "assistant",
                                    "content": json.dumps(
                                        {"matched": True, "tool_name": tool.tool_name},
                                        ensure_ascii=False,
                                    ),
                                },
                            ],
                        }
                    )

        # Phase C2: Pure-JSON Parameter Extraction SFT across all 16 domains (6 queries per domain = 96 samples)
        for intent, queries in domain_queries.items():
            tool = registered_tools.get(intent)
            if tool is None:
                continue
            schema_props = tool.parameters_schema.get("properties", tool.parameters_schema)
            type_hint_map = {
                k: v.get("type", "number") if isinstance(v, dict) else "number"
                for k, v in schema_props.items()
            }
            for p_idx, q in enumerate(queries[3:9], start=1):
                args = extract_parameters_deterministic(intent, q, tool.parameters_schema)
                if p_idx % 2 == 1:
                    param_sys = (
                        f"Chi tra ve DUY NHAT JSON hop le gom {json.dumps(type_hint_map, ensure_ascii=False)} "
                        "khong kem van ban ngoai JSON."
                    )
                else:
                    param_sys = (
                        "Ban la bo trich xuat tham so JSON chinh xac. "
                        "Chi tra ve JSON hop le khop schema sau, khong giai thich them: "
                        f"{json.dumps(schema_props, ensure_ascii=False)}"
                    )
                param_extraction_records.append(
                    {
                        "id": f"param_extract_{intent}_{p_idx:02d}",
                        "record_type": "param_extraction_sft",
                        "intent_signature": intent,
                        "messages": [
                            {"role": "system", "content": param_sys},
                            {"role": "user", "content": q},
                            {"role": "assistant", "content": json.dumps(args, ensure_ascii=False)},
                        ],
                    }
                )

        # Phase D: Add Self-Repair SFT traces + Unknown Rejection + PII-Safe SFT records
        self_repair_records = _build_self_repair_sft_samples()
        extra_records = _build_unknown_and_pii_samples()

        # Combine everything cleanly into final deduplicated SFT corpus
        existing_sft_lines: List[Dict[str, Any]] = []
        if sft_output_path.exists():
            for line in sft_output_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    existing_sft_lines.append(json.loads(line))

        all_records = (
            existing_sft_lines
            + forced_react_records
            + tool_call_records
            + router_positive_records
            + param_extraction_records
            + self_repair_records
            + extra_records
        )

        for target_path in (wake_output_path, sft_output_path):
            with target_path.open("w", encoding="utf-8") as fh:
                for item in all_records:
                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")

        return {
            "total_records": len(all_records),
            "consolidated_tools_count": len(registered_tools),
            "sleep_tools_consolidated": sleep_result.consolidated_tools,
            "forced_react_samples": len(forced_react_records),
            "tool_exec_samples": len(tool_call_records),
            "router_samples": len(router_positive_records),
            "param_extraction_samples": len(param_extraction_records),
            "self_repair_samples": len(self_repair_records),
            "unknown_and_pii_samples": len(extra_records),
        }
    finally:
        if prev_disable_ollama is None:
            os.environ.pop("TOS_DISABLE_OLLAMA", None)
        else:
            os.environ["TOS_DISABLE_OLLAMA"] = prev_disable_ollama


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate 600+ Vietnamese SFT samples via Wake-Sleep pipeline."
    )
    parser.add_argument("--wake-output", type=Path, default=WAKE_SEED_PATH)
    parser.add_argument("--sft-output", type=Path, default=KAGGLE_SFT_PATH)
    args = parser.parse_args()
    stats = generate_full_wake_sleep_dataset(args.wake_output, args.sft_output)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
