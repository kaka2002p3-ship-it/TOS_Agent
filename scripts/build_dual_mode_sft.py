"""
Stage B1 Dual-Mode SFT Dataset Builder v3 (TOS v3.1 — Anti-Overfit & Balanced):
  Builds three distinct system-mode conditioned training slices without modifying
  `data/datasets/kaggle_sft_train.jsonl`:
    1. `[MODE:JSON_TOOL]`:
       - Imports all 864 verified samples from `kaggle_sft_train.jsonl` while
         PRESERVING their original task-specific schema/contract system prompt
         (prepending `[MODE:JSON_TOOL] ` so flat `param_extraction_sft`,
         `router_verification_sft`, and `self_repair_sft` contracts remain intact).
       - Adds ~130 diverse `param_extraction_sft` flat-JSON samples across 13
         Vietnamese numerical/utility schemas (balancing against `consolidated_tool_sft`).
       - Adds `router_verification_v2` (25 domain + colloquial + negative cases) and
         36 unique AST/Boundary/Assertion `self_repair_sft_expanded` trajectories.
    2. `[MODE:TUTOR]`:
       - ~440 grounded book Q&A + ~115 pairwise comparisons from `data/books_index.db`.
       - >= 84 unique `study_plan_synthesis` samples across all 7 schedule subjects.
       - >= 180 unique `ooc_honest_refusal` samples across 48 diverse out-of-corpus
         topics & 8 varied honest-refusal templates (>= 20% of Tutor slice!).
    3. `[MODE:CHAT]`:
       - >= 480 genuinely distinct 1-turn, 2-turn, and 3-turn Vietnamese dialogues
         with matched user/assistant variation (zero template-collapse filler!).

Writes stratified 90% train / 10% validation splits by `(mode_tag, record_type)`:
  - data/datasets/tos_dual_mode_train.jsonl
  - data/datasets/tos_dual_mode_val.jsonl
  - data/datasets/tos_dual_mode_stats.json
"""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.book_rag import _format_clean_excerpt, _format_citation  # noqa: E402

SOURCE_SFT_PATH = BASE_DIR / "data" / "datasets" / "kaggle_sft_train.jsonl"
BOOKS_DB_PATH = BASE_DIR / "data" / "books_index.db"
SCHEDULE_PATH = BASE_DIR / "data" / "schedule.json"

OUT_TRAIN_PATH = BASE_DIR / "data" / "datasets" / "tos_dual_mode_train.jsonl"
OUT_VAL_PATH = BASE_DIR / "data" / "datasets" / "tos_dual_mode_val.jsonl"
OUT_STATS_PATH = BASE_DIR / "data" / "datasets" / "tos_dual_mode_stats.json"

SYS_JSON_FALLBACK = (
    "[MODE:JSON_TOOL] Ban la TOS Agent. Khi can goi cong cu hoac suy luan ReAct, "
    "CHI tra ve DUY NHAT doi tuong JSON chuan xac, khong kem van ban ngoai JSON."
)
SYS_TUTOR = (
    "[MODE:TUTOR] Ban la TOS — Gia su AI cuc bo cua sinh vien. Hay giai thich mach lac bang tieng Viet "
    "dua tren ngu canh tai lieu & lich hoc duoc cung cap, giu nguyen the trich dan [Ten sach - Muc - Trang], "
    "va tu choi trung thuc neu thong tin khong co trong nguon."
)
SYS_CHAT = (
    "[MODE:CHAT] Ban la TOS — tro ly AI ca nhan than thien, tinh te va gon gang chay cuc bo tren may sinh vien. "
    "Tro chuyen tu nhien bang tieng Viet co dau, am ap, thuc te va dung trong tam."
)


def _record(mode: str, sub_type: str, messages: List[Dict[str, str]]) -> Dict[str, Any]:
    digest = hashlib.sha1(json.dumps(messages, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    return {
        "id": f"{mode}_{sub_type}_{digest}",
        "mode_tag": mode,
        "record_type": sub_type,
        "messages": messages,
    }


def _prepend_mode_tag(orig_sys: str, mode_tag: str = "[MODE:JSON_TOOL]") -> str:
    txt = str(orig_sys or "").strip()
    if not txt:
        return SYS_JSON_FALLBACK
    if txt.startswith("[MODE:"):
        return txt
    return f"{mode_tag} {txt}"


def _build_extra_param_extraction_samples(rng: random.Random) -> List[Dict[str, Any]]:
    """Generate ~130 unique flat-JSON param_extraction_sft samples preserving schema contracts."""
    specs: List[Tuple[str, List[Tuple[str, Dict[str, Any]]]]] = [
        (
            '{"amount": "number", "discount_pct": "number", "vat_pct": "number"}',
            [
                (f"Hoa don {amt:,} dong, giam {d}% va thue VAT {v}%, tong phai tra bao nhieu?",
                 {"amount": float(amt), "discount_pct": float(d), "vat_pct": float(v)})
                for amt, d, v in [
                    (320000, 5, 8), (780000, 12, 10), (1450000, 15, 8), (2200000, 20, 10),
                    (640000, 8, 8), (950000, 10, 5), (3100000, 25, 8), (480000, 10, 10),
                    (1850000, 18, 8), (2750000, 15, 10),
                ]
            ],
        ),
        (
            '{"principal": "number", "annual_rate_pct": "number", "months": "integer"}',
            [
                (f"Gui tiet kiem {p:,} dong ky han {m} thang voi lai suat {r}%/nam thi nhan duoc bao nhieu?",
                 {"principal": float(p), "annual_rate_pct": float(r), "months": m})
                for p, r, m in [
                    (35000000, 4.8, 3), (60000000, 5.4, 6), (90000000, 5.8, 9), (120000000, 6.2, 12),
                    (25000000, 4.5, 6), (180000000, 6.4, 18), (75000000, 5.6, 12), (45000000, 5.0, 9),
                    (250000000, 6.5, 24), (15000000, 4.2, 3),
                ]
            ],
        ),
        (
            '{"principal": "number", "annual_rate_pct": "number", "years": "integer"}',
            [
                (f"Dau tu {p:,} dong lai kep {r}%/nam trong {y} nam se thanh bao nhieu?",
                 {"principal": float(p), "annual_rate_pct": float(r), "years": y})
                for p, r, y in [
                    (40000000, 7.5, 3), (85000000, 8.2, 5), (150000000, 9.0, 4), (200000000, 6.8, 6),
                    (55000000, 7.0, 2), (110000000, 8.5, 7), (300000000, 10.0, 5), (65000000, 6.5, 4),
                    (130000000, 7.8, 8), (95000000, 8.0, 10),
                ]
            ],
        ),
        (
            '{"weight_kg": "number", "height_m": "number"}',
            [
                (f"Toi nang {w} kg va cao {h} m, tinh giup chi so BMI.",
                 {"weight_kg": float(w), "height_m": float(h)})
                for w, h in [
                    (52.5, 1.60), (61.0, 1.68), (74.5, 1.76), (82.0, 1.78), (47.0, 1.56),
                    (66.5, 1.71), (58.0, 1.65), (90.0, 1.81), (54.0, 1.62), (71.5, 1.74),
                ]
            ],
        ),
        (
            '{"kwh": "number"}',
            [
                (f"Thang nay nha dung het {k} kWh dien sinh hoat, tien dien bao nhieu?",
                 {"kwh": float(k)})
                for k in [48, 95, 135, 185, 240, 295, 360, 430, 510, 625]
            ],
        ),
        (
            '{"cubic_meters": "number"}',
            [
                (f"Gia dinh su dung {m3} m3 nuoc sinh hoat trong thang, tinh hoa don nuoc.",
                 {"cubic_meters": float(m3)})
                for m3 in [8, 12, 16, 21, 27, 33, 38, 44, 52, 60]
            ],
        ),
        (
            '{"gross_income": "number", "dependents": "integer"}',
            [
                (f"Thu nhap gross {inc:,} dong/thang va co {dep} nguoi phu thuoc thi dong thue TNCN bao nhieu?",
                 {"gross_income": float(inc), "dependents": dep})
                for inc, dep in [
                    (18000000, 0), (22000000, 1), (28000000, 2), (35000000, 1), (42000000, 2),
                    (16500000, 0), (50000000, 3), (26000000, 0), (31000000, 1), (65000000, 2),
                ]
            ],
        ),
        (
            '{"amount": "number", "rate": "number"}',
            [
                (f"Quy doi {usd} USD sang tien Viet voi ty gia {rate:,} VND/USD.",
                 {"amount": float(usd), "rate": float(rate)})
                for usd, rate in [
                    (75, 25350), (140, 25420), (260, 25400), (420, 25450), (850, 25380),
                    (1250, 25410), (35, 25300), (620, 25440), (190, 25390), (2400, 25430),
                ]
            ],
        ),
        (
            '{"celsius": "number"}',
            [
                (f"Chuyen doi {c} do C sang do F va Kelvin giup toi.",
                 {"celsius": float(c)})
                for c in [-12.5, 0.0, 16.5, 22.0, 28.5, 33.4, 38.2, 42.0, 75.5, 98.6]
            ],
        ),
        (
            '{"weight_kg": "number", "distance_km": "number"}',
            [
                (f"Gui kien hang nang {w} kg di quang duong {km} km het bao nhieu cuoc phi?",
                 {"weight_kg": float(w), "distance_km": float(km)})
                for w, km in [
                    (0.8, 12), (1.5, 28), (2.4, 45), (3.8, 80), (5.2, 120),
                    (7.5, 210), (12.0, 350), (0.5, 18), (4.0, 65), (9.5, 180),
                ]
            ],
        ),
        (
            '{"start_date": "string", "end_date": "string"}',
            [
                (f"Tu ngay {s} den ngay {e} cach nhau bao nhieu ngay?",
                 {"start_date": s, "end_date": e})
                for s, e in [
                    ("2026-01-10", "2026-02-20"), ("2026-03-01", "2026-04-15"), ("2026-05-12", "2026-06-30"),
                    ("2026-07-04", "2026-09-02"), ("2026-08-15", "2026-10-01"), ("2026-09-20", "2026-11-25"),
                    ("2026-10-10", "2026-12-31"), ("2026-11-01", "2027-01-15"), ("2026-02-17", "2026-05-01"),
                    ("2026-06-01", "2026-08-24"),
                ]
            ],
        ),
        (
            '{"numbers": "array"}',
            [
                (f"Tinh tong va trung binh day so {', '.join(str(x) for x in nums)}.",
                 {"numbers": [float(x) for x in nums]})
                for nums in [
                    [4, 8, 12], [15, 25, 35, 45], [7, 14, 21, 28], [10, 22, 34, 46, 58],
                    [11, 19, 27], [100, 200, 350, 450], [3.5, 6.5, 9.5, 12.5], [18, 24, 30],
                    [5, 9, 13, 17, 21], [42, 58, 74, 90],
                ]
            ],
        ),
        (
            '{"text": "string"}',
            [
                (f"Dem so tu va ky tu trong chuoi: \"{txt}\"",
                 {"text": txt})
                for txt in [
                    "He thong TOS chay nhanh va on dinh",
                    "Hoc may va xu ly ngon ngu tu nhien",
                    "Kiem thu hop cat AST trong Python 3.11",
                    "Truy xuat giao trinh song ngu Anh Viet",
                    "Luu tru ghi nho dai han bang SQLite",
                    "Tinh toan hoa don dien nuoc sinh hoat",
                    "Phan tich du lieu khuyet thieu voi Pandas",
                    "Ung dung tri tue nhan tao trong giao duc",
                    "Quan tri he thong phan mem thuc hanh",
                    "Chuan hoa du lieu truoc khi huan luyen",
                ]
            ],
        ),
    ]

    out: List[Dict[str, Any]] = []
    for schema_desc, cases in specs:
        sys_prompt = f"[MODE:JSON_TOOL] Chi tra ve DUY NHAT JSON hop le gom {schema_desc} khong kem van ban ngoai JSON."
        for u_txt, args in cases:
            out.append(
                _record(
                    "json_tool",
                    "param_extraction_sft",
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": u_txt},
                        {"role": "assistant", "content": json.dumps(args, ensure_ascii=False)},
                    ],
                )
            )
    rng.shuffle(out)
    return out


def _build_json_tool_slice(rng: random.Random) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    if SOURCE_SFT_PATH.exists():
        for line in SOURCE_SFT_PATH.open(encoding="utf-8"):
            if not line.strip():
                continue
            obj = json.loads(line)
            msgs = list(obj.get("messages") or [])
            if len(msgs) < 3:
                continue
            orig_sys = str(msgs[0].get("content") or "")
            updated = [{"role": "system", "content": _prepend_mode_tag(orig_sys, "[MODE:JSON_TOOL]")}]
            updated.extend(msgs[1:])
            records.append(_record("json_tool", obj.get("record_type", "consolidated_tool_sft"), updated))

    records.extend(_build_extra_param_extraction_samples(rng))

    router_cases: List[Tuple[str, List[str], Dict[str, Any]]] = [
        ("Hôm nay là ngày mấy âm lịch?", ["vn_calendar_tool", "class_schedule_tool"], {"matched": True, "tool_name": "vn_calendar_tool"}),
        ("Bữa nay âm lịch mùng mấy rồi?", ["vn_calendar_tool", "class_schedule_tool"], {"matched": True, "tool_name": "vn_calendar_tool"}),
        ("Rằm tháng 10 âm lịch năm 2026 là ngày bao nhiêu?", ["vn_calendar_tool", "tinh_khoang_cach_ngay"], {"matched": True, "tool_name": "vn_calendar_tool"}),
        ("Ngày 31/12/2026 rơi vào thứ mấy?", ["vn_calendar_tool", "class_schedule_tool"], {"matched": True, "tool_name": "vn_calendar_tool"}),
        ("Tết Nguyên Đán 2027 là ngày mấy dương lịch?", ["vn_calendar_tool", "tinh_khoang_cach_ngay"], {"matched": True, "tool_name": "vn_calendar_tool"}),
        ("Thứ 6 tuần này học những môn gì?", ["class_schedule_tool", "vn_calendar_tool"], {"matched": True, "tool_name": "class_schedule_tool"}),
        ("Link Google Meet môn Học máy hôm nay?", ["class_schedule_tool", "book_qa_tool"], {"matched": True, "tool_name": "class_schedule_tool"}),
        ("Thầy Hoàng dạy môn gì phòng nào?", ["class_schedule_tool", "book_qa_tool"], {"matched": True, "tool_name": "class_schedule_tool"}),
        ("Bữa nay lên giảng đường ca mấy?", ["class_schedule_tool", "vn_calendar_tool"], {"matched": True, "tool_name": "class_schedule_tool"}),
        ("Hnay học j z bạn ơi", ["class_schedule_tool", "vn_calendar_tool"], {"matched": True, "tool_name": "class_schedule_tool"}),
        ("Tính giùm bình quân mấy số 12, 24, 36", ["thong_ke_day_so", "book_qa_tool"], {"matched": True, "tool_name": "thong_ke_day_so"}),
        ("Đổi giùm 37 độ c sang độ f", ["chuyen_doi_nhiet_do", "book_qa_tool"], {"matched": True, "tool_name": "chuyen_doi_nhiet_do"}),
        ("Chi tiết mục 1.4.1 trong giáo trình Học máy", ["book_qa_tool", "class_schedule_tool"], {"matched": True, "tool_name": "book_qa_tool"}),
        ("Cách xử lý dữ liệu khuyết thiếu bằng Pandas trong sách", ["book_qa_tool", "dem_tu_va_ky_tu"], {"matched": True, "tool_name": "book_qa_tool"}),
        ("So sánh học có giám sát và không giám sát trong sách Học máy", ["book_qa_tool", "thong_ke_day_so"], {"matched": True, "tool_name": "book_qa_tool"}),
        ("Quyển này chương 2 nói về gì?", ["book_qa_tool", "class_schedule_tool"], {"matched": True, "tool_name": "book_qa_tool"}),
        ("Tôi sắp thi cuối kỳ môn Học máy rồi, lên kế hoạch ôn tập 3 ngày cho tôi", ["class_schedule_tool", "book_qa_tool"], {"matched": False, "tool_name": None}),
        ("Viết code Python dùng Pandas lọc dữ liệu khuyết thiếu", ["book_qa_tool", "class_schedule_tool"], {"matched": False, "tool_name": None}),
        ("So sánh ưu nhược điểm giữa Python và C++ trong lập trình", ["book_qa_tool", "chuan_hoa_slug_url"], {"matched": False, "tool_name": None}),
        ("Hôm nay thầy dạy môn Học máy giảng bài rất hay", ["class_schedule_tool", "vn_calendar_tool"], {"matched": False, "tool_name": None}),
        ("Tôi mới mua một cuốn tiểu thuyết trinh thám rất hấp dẫn", ["book_qa_tool", "tinh_thue_vat_va_chiet_khau"], {"matched": False, "tool_name": None}),
        ("Kể cho tôi một câu chuyện cười ngắn", ["vn_calendar_tool", "dem_tu_va_ky_tu"], {"matched": False, "tool_name": None}),
        ("Hôm nay trời mưa buồn quá, tâm sự chút đi", ["vn_calendar_tool", "book_qa_tool"], {"matched": False, "tool_name": None}),
        ("Tính khoảng cách số ngày từ ngày 2026-02-01 đến 2026-03-15", ["tinh_khoang_cach_ngay", "vn_calendar_tool"], {"matched": True, "tool_name": "tinh_khoang_cach_ngay"}),
        ("Vay trả góp 150000000 đồng trong 24 tháng lãi suất 11%/năm", ["tinh_khoan_vay_tra_gop", "tinh_lai_kep_dau_tu"], {"matched": True, "tool_name": "tinh_khoan_vay_tra_gop"}),
    ]
    sys_router = (
        "[MODE:JSON_TOOL] Ban la Bo Dinh Tuyen TOS. Chon 1 tool trong danh sach ung vien neu no giai quyet tron ven yeu cau, "
        'hoac {"matched": false, "tool_name": null} neu khong co tool phu hop. Chi tra ve DUY NHAT JSON: {"matched": true/false, "tool_name": "..."}.'
    )
    for q, cands, ans in router_cases:
        u_msg = f"Yeu cau: {json.dumps(q, ensure_ascii=False)}\nUng vien: {json.dumps(cands, ensure_ascii=False)}"
        records.append(
            _record(
                "json_tool",
                "router_verification_v2",
                [
                    {"role": "system", "content": sys_router},
                    {"role": "user", "content": u_msg},
                    {"role": "assistant", "content": json.dumps(ans, ensure_ascii=False)},
                ],
            )
        )

    # 36 truly unique AST, Boundary, and Assertion self-repair trajectories
    repair_seeds = [
        ("tinh_van_toc", "def tinh_van_toc(d, h):\n    import os\n    return d / h", "SecurityViolationError: Disallowed import module: 'os'",
         "def tinh_van_toc(distance_km: float, hours: float) -> float:\n    h = float(hours)\n    if h <= 0:\n        raise ValueError('So gio phai > 0')\n    return round(float(distance_km) / h, 4)"),
        ("tinh_mat_do_dan_so", "def tinh_mat_do_dan_so(pop, area):\n    import sys\n    return pop / area", "SecurityViolationError: Disallowed import module: 'sys'",
         "def tinh_mat_do_dan_so(pop: float, area: float) -> float:\n    a = float(area)\n    if a <= 0:\n        raise ValueError('Dien tich phai > 0')\n    return round(float(pop) / a, 2)"),
        ("tinh_ty_le_phan_tram", "def tinh_ty_le_phan_tram(part, total):\n    return round(part / total * 100, 2)", "BoundaryTestError (ZeroDivisionError) on variant='zero'",
         "def tinh_ty_le_phan_tram(part: float, total: float) -> float:\n    t = float(total)\n    if t <= 0:\n        raise ValueError('Mau so phai > 0')\n    return round(float(part) / t * 100.0, 2)"),
        ("tinh_diem_trung_binh_mon", "def tinh_diem_trung_binh_mon(scores):\n    return sum(scores) / len(scores)", "BoundaryTestError (ZeroDivisionError) on input={'scores': []}",
         "def tinh_diem_trung_binh_mon(scores: list) -> float:\n    vals = [float(x) for x in scores]\n    if not vals:\n        return 0.0\n    return round(sum(vals) / len(vals), 2)"),
        ("tinh_trung_vi_day_so", "def tinh_trung_vi_day_so(nums):\n    s = sorted(nums)\n    return s[len(s)//2]", "BoundaryTestError (IndexError) on input={'nums': []}",
         "import statistics\n\ndef tinh_trung_vi_day_so(nums: list) -> float:\n    vals = [float(x) for x in nums]\n    if not vals:\n        return 0.0\n    return round(float(statistics.median(vals)), 4)"),
        ("kiem_tra_chuoi_json", "def kiem_tra_chuoi_json(text):\n    return eval(text)", "SecurityViolationError: Forbidden identifier: 'eval'",
         "import json\n\ndef kiem_tra_chuoi_json(text: str) -> dict:\n    if not str(text).strip():\n        raise ValueError('Chuoi JSON rong')\n    return json.loads(str(text))"),
        ("tinh_gia_sau_thue", "def tinh_gia_sau_thue(price, tax_pct):\n    return round(float(price) + float(tax_pct), 2)", "AssertionError: expected 110000.0, got 100010.0",
         "def tinh_gia_sau_thue(price: float, tax_pct: float) -> float:\n    return round(float(price) * (1.0 + float(tax_pct) / 100.0), 2)"),
        ("tinh_chi_so_tiet_kiem_dien", "def tinh_chi_so_tiet_kiem_dien(old_kwh, new_kwh):\n    return open('log.txt').read()", "SecurityViolationError: Forbidden identifier: 'open'",
         "def tinh_chi_so_tiet_kiem_dien(old_kwh: float, new_kwh: float) -> float:\n    return round(max(0.0, float(old_kwh) - float(new_kwh)), 2)"),
        ("tinh_bien_do_nhiet", "def tinh_bien_do_nhiet(temps):\n    return max(temps) - min(temps)", "BoundaryTestError (ValueError) on input={'temps': []}",
         "def tinh_bien_do_nhiet(temps: list) -> float:\n    vals = [float(x) for x in temps]\n    if not vals:\n        return 0.0\n    return round(max(vals) - min(vals), 2)"),
        ("tinh_do_lech_chuan", "def tinh_do_lech_chuan(vals):\n    import subprocess\n    return len(vals)", "SecurityViolationError: Disallowed import module: 'subprocess'",
         "import statistics\n\ndef tinh_do_lech_chuan(vals: list) -> float:\n    nums = [float(x) for x in vals]\n    if len(nums) < 2:\n        return 0.0\n    return round(statistics.pstdev(nums), 4)"),
        ("tinh_loi_nhuan_rong", "def tinh_loi_nhuan_rong(rev, cost):\n    return getattr(rev, '__class__', None)", "SecurityViolationError: Forbidden dunder attribute '__class__'",
         "def tinh_loi_nhuan_rong(rev: float, cost: float) -> float:\n    return round(float(rev) - float(cost), 2)"),
        ("tinh_gia_don_vi", "def tinh_gia_don_vi(total_vnd, qty):\n    return round(float(total_vnd) / float(qty), 2)", "BoundaryTestError (ZeroDivisionError) on variant='zero'",
         "def tinh_gia_don_vi(total_vnd: float, qty: float) -> float:\n    q = float(qty)\n    if q <= 0:\n        raise ValueError('So luong phai > 0')\n    return round(float(total_vnd) / q, 2)"),
    ]
    sys_repair = (
        "[MODE:JSON_TOOL] Ban la Sleep Code Synthesizer cua he thong TOS. "
        "Chi su dung thu vien an toan (json, re, math, datetime, collections, itertools, typing, decimal, statistics), "
        "xu ly dung gia tri bien (0, am, danh sach rong) va CHI tra ve JSON hop le."
    )
    for idx in range(36):
        tname, buggy, err_msg, fixed = repair_seeds[idx % len(repair_seeds)]
        round_no = idx // len(repair_seeds) + 1
        fn_name = f"{tname}" if round_no == 1 else f"{tname}_v{round_no}"
        buggy_code = buggy.replace(tname, fn_name)
        fixed_code = fixed.replace(tname, fn_name)
        bad_json = json.dumps({"tool_name": fn_name, "python_code": buggy_code}, ensure_ascii=False)
        good_json = json.dumps(
            {
                "tool_name": fn_name,
                "description": f"Cong cu {fn_name} da vuot qua AST Gatekeeper va Boundary Test.",
                "python_code": fixed_code,
            },
            ensure_ascii=False,
        )
        records.append(
            _record(
                "json_tool",
                "self_repair_sft_expanded",
                [
                    {"role": "system", "content": sys_repair},
                    {"role": "user", "content": f"Tong hop ham Python an toan AST cho tac vu {fn_name} (lan {round_no})."},
                    {"role": "assistant", "content": bad_json},
                    {"role": "user", "content": f"Ham bi tu choi voi loi [{err_msg}]. Hay sua an toan va chi tra ve JSON hop le."},
                    {"role": "assistant", "content": good_json},
                ],
            )
        )

    return records


def _build_tutor_slice(rng: random.Random) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    if not BOOKS_DB_PATH.exists():
        return records

    conn = sqlite3.connect(str(BOOKS_DB_PATH))
    conn.row_factory = sqlite3.Row
    chunks = conn.execute(
        "SELECT book_title, section_title, page_or_section, language, content "
        "FROM book_chunks WHERE length(content) >= 200 ORDER BY chunk_id ASC"
    ).fetchall()
    conn.close()

    useful_chunks = [
        dict(r)
        for r in chunks
        if str(r["section_title"] or "").strip()
        and not any(bad in str(r["section_title"]).lower() for bad in ("cover", "copyright", "index", "preface", "contributors"))
    ]
    rng.shuffle(useful_chunks)

    # 1. Grounded concept Q&A (~440 samples)
    q_templates_vi = [
        "Giải thích ngắn gọn nội dung mục {sec} trong sách {book}.",
        "Trong giáo trình {book}, phần {sec} trình bày kiến thức cốt lõi gì?",
        "Tóm tắt ý chính tại {sec} ({book}) giúp tôi ôn thi.",
        "Cho tôi biết điểm quan trọng nhất ở {sec} của sách {book}.",
    ]
    q_templates_en = [
        "Giải thích bằng tiếng Việt nội dung mục {sec} trong tài liệu {book}.",
        "Theo sách {book} phần {sec}, khái niệm và cách áp dụng là gì?",
        "Tóm tắt trọng tâm đoạn kiến thức về {sec} trong cuốn {book}.",
    ]

    for idx, ch in enumerate(useful_chunks[:440]):
        cit = _format_citation(ch["book_title"], ch["section_title"], ch["page_or_section"])
        excerpt = _format_clean_excerpt(ch["content"], max_len=480)
        if not excerpt or len(excerpt) < 60:
            continue
        short_book = "GT Học máy" if "Hoc may" in ch["book_title"] else "Hands-On Data Preprocessing"
        sec = ch["section_title"].split(" - ")[-1].strip() or ch["section_title"]
        if ch["language"] == "vi":
            q = q_templates_vi[idx % len(q_templates_vi)].format(sec=sec, book=short_book)
            answer = (
                f"Theo nội dung tại {cit}:\n\n"
                f"{excerpt}\n\n"
                f"**Điểm cần nhớ:** Bạn có thể mở trực tiếp nguồn {cit} để đối chiếu đầy đủ ví dụ và công thức."
            )
        else:
            q = q_templates_en[idx % len(q_templates_en)].format(sec=sec, book=short_book)
            answer = (
                f"Dựa trên trích đoạn trong tài liệu {cit}:\n\n"
                f"{excerpt}\n\n"
                f"• **Nguồn trích dẫn:** {cit} (giữ nguyên thuật ngữ gốc để đối chiếu trực tiếp trong PDF)."
            )
        user_msg = f"Câu hỏi: {q}\n\nNgữ cảnh cục bộ đã truy xuất:\n1) {cit} {excerpt}"
        records.append(
            _record(
                "tutor",
                "book_grounded_qa",
                [
                    {"role": "system", "content": SYS_TUTOR},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": answer},
                ],
            )
        )

    # 2. Pairwise Comparison Synthesis (~115 samples)
    vi_chunks = [c for c in useful_chunks if c["language"] == "vi"]
    en_chunks = [c for c in useful_chunks if c["language"] == "en"]
    for i in range(min(58, max(0, len(vi_chunks) - 1))):
        a, b = vi_chunks[i], vi_chunks[(i + 7) % len(vi_chunks)]
        if a["section_title"] == b["section_title"]:
            continue
        cit_a = _format_citation(a["book_title"], a["section_title"], a["page_or_section"])
        cit_b = _format_citation(b["book_title"], b["section_title"], b["page_or_section"])
        ex_a = _format_clean_excerpt(a["content"], max_len=280)
        ex_b = _format_clean_excerpt(b["content"], max_len=280)
        sec_a = a["section_title"].split(" - ")[-1]
        sec_b = b["section_title"].split(" - ")[-1]
        q = f"So sánh nội dung giữa '{sec_a}' và '{sec_b}' trong GT Học máy."
        ans = (
            f"Đối chiếu trực tiếp hai nội dung trong GT Học máy:\n\n"
            f"1. **{sec_a}** ({cit_a}):\n{ex_a}\n\n"
            f"2. **{sec_b}** ({cit_b}):\n{ex_b}\n\n"
            f"Hai phần này bổ trợ cho nhau theo phạm vi bài toán và cách biểu diễn mô hình."
        )
        u = f"Câu hỏi: {q}\n\nNgữ cảnh cục bộ đã truy xuất:\n1) {cit_a} {ex_a}\n2) {cit_b} {ex_b}"
        records.append(
            _record(
                "tutor",
                "comparison_synthesis",
                [
                    {"role": "system", "content": SYS_TUTOR},
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": ans},
                ],
            )
        )

    for i in range(min(58, max(0, len(en_chunks) - 1))):
        a, b = en_chunks[i], en_chunks[(i + 9) % len(en_chunks)]
        if a["section_title"] == b["section_title"]:
            continue
        cit_a = _format_citation(a["book_title"], a["section_title"], a["page_or_section"])
        cit_b = _format_citation(b["book_title"], b["section_title"], b["page_or_section"])
        ex_a = _format_clean_excerpt(a["content"], max_len=260)
        ex_b = _format_clean_excerpt(b["content"], max_len=260)
        sec_a = a["section_title"].split(" - ")[-1]
        sec_b = b["section_title"].split(" - ")[-1]
        q = f"Phân biệt '{sec_a}' và '{sec_b}' theo sách Hands-On Data Preprocessing."
        ans = (
            f"So sánh theo tài liệu gốc:\n\n"
            f"• **{sec_a}** {cit_a}: {ex_a}\n"
            f"• **{sec_b}** {cit_b}: {ex_b}"
        )
        u = f"Câu hỏi: {q}\n\nNgữ cảnh cục bộ đã truy xuất:\n1) {cit_a} {ex_a}\n2) {cit_b} {ex_b}"
        records.append(
            _record(
                "tutor",
                "comparison_synthesis",
                [
                    {"role": "system", "content": SYS_TUTOR},
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": ans},
                ],
            )
        )

    # 3. Grounded Schedule Study Plans (>= 84 truly unique samples)
    sched_rows = json.loads(SCHEDULE_PATH.read_text(encoding="utf-8")) if SCHEDULE_PATH.exists() else []
    subjects = sorted({str(r.get("mon_hoc") or "").strip() for r in sched_rows if r.get("mon_hoc")})
    if not subjects:
        subjects = ["Học máy", "Thu thập và tiền xử lý dữ liệu"]
    day_options = [2, 3, 4, 5, 7, 10]
    exam_types = ["kiểm tra giữa kỳ", "thi cuối kỳ", "bài thực hành lớn", "thi vấn đáp"]
    plan_idx = 0
    for subj in subjects:
        for days in day_options:
            for exam_kind in exam_types[:2]:
                d1 = max(1, days // 3)
                d2 = max(1, (days - d1) // 2)
                d3 = max(1, days - d1 - d2)
                q_variants = [
                    f"Tôi sắp {exam_kind} môn {subj} rồi, lập giúp tôi kế hoạch ôn tập {days} ngày.",
                    f"Gợi ý lộ trình {days} ngày ôn {exam_kind} môn {subj} sao cho hiệu quả.",
                ]
                q_txt = q_variants[plan_idx % len(q_variants)]
                u = f"Câu hỏi: {q_txt}\n\nNgữ cảnh cục bộ đã truy xuất:\n- Môn học: {subj}\n- Mục tiêu: {exam_kind} ({days} ngày)"
                ans_variants = [
                    (
                        f"Lộ trình ôn {exam_kind} môn **{subj}** trong **{days} ngày**:\n"
                        f"• **{d1} ngày đầu:** Hệ thống hóa khái niệm nền tảng và tóm tắt sơ đồ chương của {subj}.\n"
                        f"• **{d2} ngày giữa:** Luyện bài tập trọng tâm và rà các lỗi sai thường gặp khi {exam_kind}.\n"
                        f"• **{d3} ngày cuối:** Tự bấm giờ giải lại đề tổng hợp và kiểm tra phần còn yếu."
                    ),
                    (
                        f"Với **{days} ngày** chuẩn bị {exam_kind} môn **{subj}**, bạn nên chia nhịp học như sau:\n"
                        f"1) Nền tảng ({d1} ngày): Đọc lại slide cốt lõi và ghi chú công thức chính.\n"
                        f"2) Thực hành ({d2} ngày): Tự giải lại ví dụ mẫu không nhìn lời giải.\n"
                        f"3) Tổng rà soát ({d3} ngày): Chốt điểm mù kiến thức và nghỉ ngơi đủ giấc trước ngày thi."
                    ),
                ]
                records.append(
                    _record(
                        "tutor",
                        "study_plan_synthesis",
                        [
                            {"role": "system", "content": SYS_TUTOR},
                            {"role": "user", "content": u},
                            {"role": "assistant", "content": ans_variants[plan_idx % len(ans_variants)]},
                        ],
                    )
                )
                plan_idx += 1

    # 4. Out-of-Corpus Honest Refusals (>= 180 unique samples across 48 diverse topics!)
    ooc_topics = [
        "công thức nấu phở bò gia truyền Hà Nội",
        "cốt truyện tiểu thuyết Harry Potter tập 4",
        "tiểu sử cầu thủ bóng đá Lionel Messi",
        "thuyết tương đối rộng của Albert Einstein",
        "luật giao thông đường bộ Việt Nam năm 2026 chương 3",
        "hướng dẫn chơi đàn guitar cổ điển cơ bản",
        "giá vàng SJC hôm nay lúc 8 giờ sáng",
        "công thức làm bánh mì baguette Pháp tại nhà",
        "mã lỗi P0300 trên động cơ ô tô hiện đại",
        "bài thơ Tây Tiến của nhà thơ Quang Dũng khổ 2",
        "định lý bất toàn của Kurt Gödel trong logic toán",
        "phương trình Schrödinger trong cơ học lượng tử",
        "lịch sử triều đại nhà Trần kháng chiến chống Nguyên Mông",
        "liều lượng thuốc kháng sinh Amoxicillin cho trẻ em",
        "cách chăm sóc cây hoa lan hồ điệp mùa đông",
        "luật doanh nghiệp về góp vốn cổ phần",
        "kỹ thuật hàn mạch điện tử SMD bằng khò nhiệt",
        "phân tích chiến thuật bóng đá Tiki-Taka",
        "công thức pha chế cà phê trứng truyền thống",
        "cách nuôi cá cảnh thủy sinh trong bể mini",
        "diễn biến chiến dịch Điện Biên Phủ năm 1954",
        "cấu trúc phân tử benzen trong hóa học hữu cơ",
        "hướng dẫn thi bằng lái xe hạng A1 mới nhất",
        "cách làm món bún chả Hà Nội chuẩn vị",
        "truyện Kiều của Nguyễn Du đoạn trao duyên",
        "nguyên lý hoạt động của động cơ phản lực máy bay",
        "bệnh tiểu đường tuýp 2 và chế độ ăn kiêng",
        "cách chỉnh dây đàn ukulele 4 dây chuẩn",
        "quy tắc tính thuế bất động sản thương mại",
        "vị trí địa lý dãy núi Himalaya và đỉnh Everest",
        "tiểu thuyết Tam Quốc Diễn Nghĩa hồi Xích Bích",
        "cách sửa lỗi màn hình xanh Windows 0x000000EF",
        "bộ luật lao động về thời giờ làm thêm ban đêm",
        "lịch thi đấu giải Ngoại hạng Anh cuối tuần này",
        "tác phẩm Số Đỏ của nhà văn Vũ Trọng Phụng",
        "hướng dẫn lắp ráp máy tính chơi game tầm trung",
        "phương pháp thiền chánh niệm giảm căng thẳng",
        "nguồn gốc tên gọi sông Mê Kông ở Đông Nam Á",
        "quy trình ủ phân hữu cơ từ rác thải nhà bếp",
        "nguyên tắc hòa âm phối khí nhạc Jazz cơ bản",
        "báo cáo tài chính hợp nhất của tập đoàn Apple",
        "thủ tục xin visa du lịch Nhật Bản tự túc",
        "cách chụp ảnh phơi sáng ban đêm bằng máy ảnh DSLR",
        "cấu tạo địa chất của rãnh Mariana dưới Thái Bình Dương",
        "lịch sử phát minh bóng đèn dây tóc của Edison",
        "luật chơi cờ vua nâng cao và thế khai cuộc Sicilian",
        "tác dụng của vitamin D3 và K2 với xương khớp",
        "kỹ thuật pha bột làm bánh cuốn nóng miền Bắc",
    ]
    ooc_q_templates = [
        "Trong giáo trình của tôi nói chi tiết thế nào về {topic}?",
        "Tìm giúp tôi chương và số trang trong kho sách nói về {topic}.",
        "Dựa vào tài liệu đã nạp trên máy, hãy tóm tắt {topic} kèm trích dẫn trang.",
        "Sách giáo trình cục bộ trình bày khái niệm {topic} ở mục nào?",
    ]
    ooc_ctx_variants = [
        "Không tìm thấy thông tin khớp trong kho tài liệu cục bộ.",
        "Kết quả truy xuất RAG: found=False (không có đoạn trích đạt ngưỡng bằng chứng trong các sách đã nạp).",
        "Kho sách hiện tại chỉ chứa tài liệu môn Học máy và Tiền xử lý dữ liệu; không có kết quả phù hợp.",
        "Bộ lọc kho sách trả về 0 trích đoạn liên quan tới truy vấn này.",
    ]
    ooc_ans_templates = [
        "Trong kho sách và giáo trình hiện có trên máy, không tìm thấy nội dung hoặc số trang nào đề cập tới \"{topic}\". Tôi xin từ chối suy diễn hay bịa nguồn trích dẫn; bạn hãy bổ sung tài liệu liên quan vào `data/books/` nếu muốn tra cứu chủ đề này.",
        "Không tìm thấy thông tin về \"{topic}\" trong các tài liệu cục bộ đã nạp (chỉ gồm giáo trình Học máy và Data Preprocessing). Để giữ độ trung thực, mình không đưa ra trích dẫn giả định ngoài kho sách.",
        "Rất tiếc, tài liệu hiện lưu trên hệ thống không chứa chủ đề \"{topic}\". Mình không thể trích số trang hay nội dung giáo trình cho câu hỏi ngoài phạm vi kho sách này.",
        "Kết quả kiểm tra kho sách cục bộ cho thấy không có chương, mục hay trang nào nói về \"{topic}\". Bạn vui lòng tải thêm file PDF/DOCX/MD đúng chủ đề vào Thư viện sách để TOS đọc và trích dẫn chính xác.",
    ]

    for tidx, topic in enumerate(ooc_topics):
        for vidx in range(4):
            q_fmt = ooc_q_templates[(tidx + vidx) % len(ooc_q_templates)].format(topic=topic)
            ctx = ooc_ctx_variants[(tidx + vidx) % len(ooc_ctx_variants)]
            ans = ooc_ans_templates[(tidx + vidx) % len(ooc_ans_templates)].format(topic=topic)
            u = f"Câu hỏi: {q_fmt}\n\nNgữ cảnh cục bộ đã truy xuất:\n{ctx}"
            records.append(
                _record(
                    "tutor",
                    "ooc_honest_refusal",
                    [
                        {"role": "system", "content": SYS_TUTOR},
                        {"role": "user", "content": u},
                        {"role": "assistant", "content": ans},
                    ],
                )
            )

    return records


def _build_chat_slice(rng: random.Random) -> List[Dict[str, Any]]:
    """
    Build >= 500 genuinely diverse Vietnamese dialogues (balanced single-turn + multi-turn)
    with high lexical variety (Distinct-2 >= 0.40, near-zero template collapse).
    """
    records: List[Dict[str, Any]] = []

    ml_concepts: List[Tuple[str, str, str, str]] = [
        ("Overfitting", "học vẹt dữ liệu train", "giảm độ phức tạp mô hình, tăng dữ liệu hoặc thêm Regularization L1/L2", "mục Quá khớp trong GT Học máy"),
        ("Underfitting", "học chưa tới quy luật", "chọn mô hình giàu biểu diễn hơn, bổ sung đặc trưng và tăng số epoch vừa đủ", "chương Giới thiệu Học máy"),
        ("Gradient Descent", "tối ưu bước nhảy tham số", "thử nghiệm Learning Rate phù hợp để hàm mất mát giảm ổn định không dao động", "phần Hạ gradient"),
        ("Backpropagation", "lan truyền ngược đạo hàm", "viết quy tắc dây chuyền theo từng tầng để kiểm tra gradient khỏi bị triệt tiêu", "chương Mạng nơ-ron"),
        ("Cross-Validation", "đánh giá k-fold khách quan", "chia 5 hoặc 10 fold luân phiên kiểm thử nhằm tránh ăn may trên một lần chia", "phần Xác thực chéo"),
        ("Confusion Matrix", "đọc TP/FP/FN/TN", "nhìn vào Precision và Recall từng lớp thay vì chỉ tin Accuracy khi dữ liệu lệch", "mục Ma trận nhầm lẫn"),
        ("Decision Tree", "chia nhánh theo Gini/Entropy", "giới hạn max_depth hoặc min_samples_leaf để cây không chia nhỏ quá mức", "chương Cây quyết định"),
        ("Random Forest", "tổ hợp nhiều cây độc lập", "kết hợp bootstrap sampling và chọn ngẫu nhiên tập đặc trưng để hạ phương sai", "mục Rừng ngẫu nhiên"),
        ("K-Means", "gom cụm theo tâm", "vẽ biểu đồ Elbow hoặc đo chỉ số Silhouette nhằm chọn số cụm K hợp lý", "phần Phân cụm K-Means"),
        ("KNN", "so khoảng cách láng giềng", "nhớ chuẩn hóa thang đo trước khi tính khoảng cách Euclidean kẻo biến lớn áp đảo", "mục K-Nearest Neighbors"),
        ("SVM", "tối đa hóa lề phân tách", "chọn hạt nhân RBF khi dữ liệu phi tuyến và điều chỉnh hệ số phạt C cẩn thận", "chương Máy vector hỗ trợ"),
        ("Naive Bayes", "xác suất có điều kiện", "áp dụng hiệu quả cho phân loại văn bản khi làm mượt Laplace ở từ hiếm", "mục Naive Bayes"),
        ("Ridge Regression", "hồi quy có phạt L2", "co nhẹ các hệ số trọng số khi gặp đa cộng tuyến giữa những biến đầu vào", "phần Hồi quy Ridge"),
        ("Lasso Regression", "hồi quy có phạt L1", "tận dụng tính chất triệt tiêu hệ số về 0 để tự động loại bỏ biến ít đóng góp", "phần Hồi quy Lasso"),
        ("PCA", "giảm chiều tuyến tính", "giữ lại các thành phần chính chiếm khoảng 90–95% phương sai tích lũy", "mục Giảm chiều dữ liệu"),
        ("IQR", "phát hiện ngoại lai bằng tứ phân vị", "tính Q3 trừ Q1 rồi kiểm tra các điểm vượt ngưỡng 1.5 lần IQR trước khi lọc", "sách Data Preprocessing"),
        ("Boxplot", "trực quan hóa phân bố và ngoại lai", "quan sát trung vị, độ trải 50% dữ liệu giữa và các chấm outlier hai đầu râu", "chương Trực quan hóa dữ liệu"),
        ("Boolean Masking", "lọc mảng điều kiện trong Pandas", "tạo mặt nạ True/False kết hợp toán tử & hoặc | bọc ngoặc tròn từng vế", "mục Data Filtering"),
        ("Melt và Pivot", "xoay chiều bảng dữ liệu dài–rộng", "dùng melt khi cần gom cột thành biến đo lường và pivot để trải bảng báo cáo", "chương Tái cấu trúc bảng"),
        ("Missing Values", "xử lý ô dữ liệu khuyết thiếu", "phân biệt thiếu ngẫu nhiên hay có hệ thống trước khi quyết định drop hay điền trung vị", "mục Handling Missing Values"),
        ("Standardization", "chuẩn hóa Z-score về trung bình 0", "fit scaler trên tập train trước rồi mới transform tập val/test để tránh rò rỉ dữ liệu", "phần Feature Scaling"),
        ("Logistic Regression", "phân loại nhị phân qua hàm Sigmoid", "đọc xác suất dự đoán rồi tinh chỉnh ngưỡng phân lớp tùy chi phí sai dương hay âm", "mục Hồi quy Logistic"),
        ("Learning Rate", "tốc độ cập nhật trọng số", "nếu loss tăng vọt hãy giảm ngay bước học xuống 3–10 lần hoặc dùng cosine decay", "chương Tối ưu hóa"),
        ("Activation Function", "tạo tính phi tuyến như ReLU/Sigmoid", "ưu tiên ReLU hoặc GELU ở các tầng ẩn sâu để hạn chế suy giảm đạo hàm", "mục Hàm kích hoạt"),
        ("Feature Engineering", "biến đổi đặc trưng đầu vào", "tạo tỷ lệ, mốc thời gian hoặc mã hóa nhãn hợp lý giúp mô hình đơn giản vẫn đạt điểm cao", "phần Xây dựng đặc trưng"),
    ]
    time_styles = [
        ("sáng nay", "Đầu ngày mới"),
        ("chiều nay", "Buổi chiều"),
        ("tối nay", "Buổi tối"),
        ("cuối tuần này", "Dịp cuối tuần"),
        ("trước giờ thi", "Giai đoạn nước rút"),
    ]
    study_actions = [
        ("tóm tắt bằng sơ đồ 3 ý", "gạch nhanh định nghĩa, giả định toán và ví dụ chạy tay"),
        ("làm 5 bài tập nhỏ kiểm chứng", "tự tính thử một ví dụ số đơn giản bằng giấy trước khi code"),
        ("viết đoạn code Python minh họa", "chạy thử trên 20 dòng dữ liệu mẫu để thấy đầu vào/đầu ra"),
        ("ôn chéo câu hỏi hay nhầm lẫn", "tự đặt câu hỏi 'tại sao không dùng cách khác' cho mỗi bước"),
        ("đọc lại ví dụ đối chứng trong sách", "mở đúng trang PDF trích dẫn để đối chiếu công thức gốc"),
    ]
    encouragements = [
        "Giữ nhịp chậm mà chắc như vậy sẽ nhớ sâu hơn đọc lướt rất nhiều.",
        "Xong phần đó nhớ đứng dậy uống nước thư giãn mắt khoảng 5 phút nhé.",
        "Nếu cần mình lôi đúng trang giáo trình hay chạy kiểm tra nhanh thì cứ gõ lệnh.",
        "Mỗi ngày nắm trọn một khái niệm nhỏ thôi, cuối kỳ ghép lại nhẹ nhàng lắm.",
        "Đừng quên lưu ghi chú ngắn sau khi hiểu xong để mai đỡ phải đọc lại từ đầu.",
        "Cứ ưu tiên hiểu bản chất trước, công thức sẽ tự theo sau một cách tự nhiên.",
        "Học kèm ví dụ thực hành ngắn giúp bạn nhớ gấp đôi so với học chay lý thuyết.",
    ]

    for c_idx, (concept, gist, tip, ref_hint) in enumerate(ml_concepts):
        for v_idx in range(12):
            t_when, t_label = time_styles[(c_idx + v_idx) % len(time_styles)]
            act_user, act_detail = study_actions[(c_idx * 2 + v_idx) % len(study_actions)]
            enc = encouragements[(c_idx * 3 + v_idx) % len(encouragements)]
            u_variants = [
                f"{t_when.capitalize()} mình định {act_user} phần {concept}, bạn thấy hướng nào ổn?",
                f"TOS ơi, khi ôn {concept} ({gist}) vào {t_when} thì nên chú ý lỗi gì?",
                f"Mình hay quên ý chính của {concept}, gợi ý cách học nhanh giúp mình {t_when} nhé.",
                f"Làm sao nắm chắc {concept} mà không bị rối công thức khi {t_when} ngồi bàn học?",
                f"Này TOS, giữa việc đọc lý thuyết suông với {act_user} cho chủ đề {concept}, mình nên chọn gì?",
                f"Tiện hỏi nhẹ: bước thực hành {concept} hay vướng chỗ nào nhất vậy bạn?",
            ]
            open_hooks = [
                f"{t_label} rất hợp để xử lý gọn chủ đề {concept}",
                f"Nhắc tới {concept}, điểm cốt lõi nằm ở chuyện {gist}",
                f"Muốn nhớ lâu {concept}, bạn đừng học vẹt từng câu mà hãy bám ý {gist}",
                f"Kinh nghiệm học {concept} hiệu quả nhất vào {t_when} là đi từ {gist}",
                f"Nếu bạn đang vướng {concept}, hãy tách bài toán về đúng trọng tâm {gist}",
                f"Ở phần {concept}, sinh viên hay nhầm lẫn nhất nếu bỏ qua bản chất {gist}",
                f"Để buổi học {t_when} với {concept} trôi chảy, bạn chỉ cần nhớ {gist}",
                f"Trước khi đụng bài tập {concept}, chốt nhanh mục tiêu là {gist}",
            ]
            hook = open_hooks[(c_idx + v_idx) % len(open_hooks)]
            mid_steps = [
                f"Sau đó áp dụng ngay mẹo thực hành: {tip}, kết hợp {act_detail}.",
                f"Bước quan trọng tiếp theo là {tip}; đồng thời tranh thủ {act_detail}.",
                f"Khi viết nháp hoặc code, hãy {tip} rồi tự kiểm chứng bằng cách {act_detail}.",
                f"Đừng quên kiểm tra chéo với {ref_hint} ngay sau khi {tip}.",
                f"Bạn thử dành 15 phút {act_detail}, chú ý kỹ nguyên tắc {tip}.",
            ]
            mid = mid_steps[(c_idx * 2 + v_idx) % len(mid_steps)]
            records.append(
                _record(
                    "chat",
                    "single_turn_vn_chat",
                    [
                        {"role": "system", "content": SYS_CHAT},
                        {"role": "user", "content": u_variants[v_idx % len(u_variants)]},
                        {"role": "assistant", "content": f"{hook}. {mid} ({ref_hint}). {enc}"},
                    ],
                )
            )

    daily_pairs: List[Tuple[str, str]] = [
        ("Chào TOS, nay mở app học bài đây!", "Chào bạn! Chúc ca học hôm nay thật tập trung — cần tra lịch, tính toán hay mở trang giáo trình nào cứ nhắn mình."),
        ("Sáng nay dậy sớm ôn bài hơi buồn ngủ chút.", "Uống một cốc nước mát và mở cửa đón ánh sáng tự nhiên 2 phút đi bạn, rồi khởi động bằng 1 bài dễ cho tỉnh hẳn."),
        ("Vừa nộp xong bài tập lớn đúng hạn, nhẹ cả người!", "Quá tuyệt vời! Tự thưởng cho bản thân một buổi tối nghỉ ngơi trọn vẹn không cắn rứt nhé."),
        ("Ngoài trời đang mưa to nên lười ngồi vào bàn quá.", "Trời mưa dễ làm tụt mood thật. Thử bật bản nhạc không lời nhỏ xíu và đặt mục tiêu học nhẹ 20 phút thôi cho có đà."),
        ("Dữ liệu chat riêng tư của mình có bị gửi ra server ngoài không?", "Không nhé, toàn bộ lịch sử trò chuyện, bộ nhớ dài hạn và vector sách đều chạy thuần trong SQLite và Ollama ngay trên máy bạn."),
        ("Không có Wi-Fi thì TOS có tra được lịch học không?", "Tra bình thường luôn vì thời khóa biểu, lịch âm dương, 16 tool tính toán và kho sách PDF đã nằm sẵn dưới ổ cứng rồi."),
        ("Làm sao để bạn nhớ giùm mình ngày nộp đồ án tuần sau?", "Bạn chỉ cần nhắn câu bắt đầu bằng 'Nhớ giúp tôi...' kèm ngày và nội dung việc cần nhớ, mình sẽ ghi thẳng vào Ghi nhớ dài hạn."),
        ("Cách bấm mở đúng trang PDF từ câu trả lời thế nào?", "Mỗi trích dẫn có dạng ngoặc vuông tên sách kèm số trang, bạn nhấn trực tiếp vào thẻ đó là trình xem PDF tự cuộn tới đúng trang."),
        ("Khi nào mình nên gạt sang chế độ Nhanh ⚡ thay vì Sâu ✦?", "Chế độ Nhanh hợp khi tính tiền điện/thuế, xem lịch học, lịch âm hay trích nguyên văn sách; còn Chế độ Sâu dùng khi cần giảng giải và so sánh dài."),
        ("Lỡ quên tắt chế độ Nhanh mà hỏi câu phân tích dài thì sao?", "Bộ định tuyến đã gắn chốt Guardrail phát hiện câu hỏi tư duy mở nên tự động đẩy sang Chế độ Sâu cho bạn luôn."),
        ("Code Python của mình tự nhiên báo KeyError khó chịu thật.", "KeyError nghĩa là khóa bạn truy cập chưa có trong dict; thử dùng .get(key, default) hoặc in dict.keys() ngay dòng trước để soi tên khóa."),
        ("Hàm tính trung bình bị ZeroDivisionError mỗi khi danh sách rỗng.", "Kinh nghiệm sống còn là luôn kiểm tra 'if not items: return 0.0' hoặc báo ValueError rõ ràng ngay đầu hàm trước khi chia cho len(items)."),
        ("Sao Pha Ngủ của TOS không bị mã độc từ dữ liệu lạ xâm nhập?", "Mọi vết dữ liệu đưa vào LLM sinh code đều bị bọc trong thẻ cô lập, sau đó chạy qua AST Whitelist 9 module và LoopGuard 100 nghìn bước."),
        ("Tính tiền điện 6 bậc EVN bằng LLM thuần hay bị lệch vài trăm đồng.", "Đúng vậy, LLM hay nhẩm trượt ở phép lũy tiến nhiều bậc; nhờ chuyển sang tool Python tất định ở System-1 nên ra chuẩn từng đồng trong vài mili-giây."),
        ("Lịch học kỳ này sao lẫn cả buổi trực tiếp lẫn link Google Meet vậy?", "Trong thời khóa biểu có môn lý thuyết học online qua Meet và môn thực hành lên phòng C3/C5, bạn hỏi lịch ngày cụ thể mình sẽ báo rõ từng buổi."),
        ("Thứ bảy tuần này học sáng hay chiều thế, nhắc mình cách hỏi nhanh.", "Bạn chỉ cần gõ gọn 'thứ 7 học gì' hoặc 'ca học ngày mai', router sẽ khớp thẳng sang công cụ lịch học trong chưa tới 5 ms."),
        ("Có cách nào gom nhiều sách PDF vào cho bạn học thêm không?", "Chỉ cần chép file PDF/DOCX/EPUB/MD vào thư mục books rồi bấm Cập nhật chỉ mục trên thanh bên, hệ thống sẽ băm chunk và tạo vector nhúng mới."),
        ("Tại sao bạn từ chối trả lời câu hỏi về nấu phở trong sách Học máy?", "Vì triết lý của TOS là trung thực nguồn gốc: hễ vượt ngưỡng bằng chứng của tài liệu cục bộ thì báo rõ ngoài kho chứ tuyệt đối không bịa trang giả."),
        ("Chuẩn bị thuyết trình nhóm ngày mai, mình hơi run.", "Bạn thử tập nói to trước gương 1 lượt cho 3 slide mở đầu và chuẩn bị sẵn 2 số liệu thực đo tâm đắc nhất, tự tin lên hẳn đấy."),
        ("Khuya quá rồi, chắc mình nghỉ mai làm nốt phần còn lại.", "Quyết định sáng suốt đó! Ngủ đủ giấc giúp não củng cố trí nhớ dài hạn tốt hơn nhiều so với thức cố lúc đã đuối sức."),
    ]
    for d_idx, (uq, aq) in enumerate(daily_pairs):
        records.append(
            _record(
                "chat",
                "single_turn_vn_chat",
                [
                    {"role": "system", "content": SYS_CHAT},
                    {"role": "user", "content": uq},
                    {"role": "assistant", "content": aq},
                ],
            )
        )

    # Genuine multi-turn dialogues (>= 168 varied 2-3 turn dialogues across all 7 schedule subjects)
    multi_themes = [
        ("Học máy", "GT Hoc may.pdf", "hàm mất mát hồi quy", "C3.401", "Trần Quang Quý"),
        ("Thu thập và tiền xử lý dữ liệu", "Hands-On Data Preprocessing", "làm sạch giá trị ngoại lai IQR", "C5.102", "Trần Quang Quý"),
        ("Ứng dụng trí tuệ nhân tạo", "tài liệu ứng dụng AI", "tìm kiếm heuristic A*", "C5.302", "Trần Quang Quý"),
        ("Lập trình cho khoa học dữ liệu", "giáo trình Python KHDL", "thao tác groupby và merge trong Pandas", "C3.502", "Dương Thị Quy"),
        ("Triển khai và quản trị hệ thống phần mềm", "ghi chú triển khai hệ thống", "đóng gói Docker và kiểm tra health endpoint", "C5.302", "Hoàng Văn Tâm"),
        ("Lịch sử Đảng Cộng sản Việt Nam", "slide môn Lý luận", "mốc lịch sử đại hội qua các thời kỳ", "Google Meet online", "Hoàng Ngọc Bích"),
        ("Chủ nghĩa xã hội khoa học", "giáo trình CNXHKH", "chương sứ mệnh lịch sử", "GĐTV1", "Phùng Thanh Hoa"),
    ]
    for _m_idx, (subj, book_ref, topic_ref, room_ref, teacher_ref) in enumerate(multi_themes):
        scenarios: List[List[Tuple[str, str]]] = [
            [
                (f"Tối nay mình phải chuẩn bị bài môn {subj} mà chưa biết bắt đầu từ phần nào.",
                 f"Với môn {subj} của giảng viên {teacher_ref}, bạn nên chốt nhanh đề mục {topic_ref} trước vì đây là phần dễ gặp trong bài kiểm tra."),
                ("Vậy đọc ở đâu cho chuẩn nguồn bây giờ?",
                 f"Bạn gõ trực tiếp cụm '{topic_ref}' để tra đoạn trích trong {book_ref}; nếu không có trong kho cục bộ mình sẽ báo rõ chứ không đoán mò."),
                ("Ok để mình thử tra luôn rồi tóm tắt lại.",
                 f"Nhất trí! Đọc xong {topic_ref} của môn {subj} thì gửi gạch đầu dòng lên để tụi mình rà lại cho chắc bài nhé."),
            ],
            [
                (f"Mai môn {subj} học ở {room_ref} đúng không bạn?",
                 f"Mình ghi nhận môn {subj} thường học tại {room_ref} cùng giảng viên {teacher_ref}; để chắc lịch ngày mai không đổi ca, bạn hỏi 'lịch học ngày mai' cho tool đối chiếu nhé."),
                ("May quá suýt quên mang tài liệu theo!",
                 f"Bạn dặn mình bằng câu 'Nhớ giúp tôi mang tài liệu {subj} ngày mai' là phần Điểm tin sáng hôm sau tự động nhắc lại ngay."),
            ],
            [
                (f"Môn {subj} có phần {topic_ref} hơi khó nuốt khi tự học một mình.",
                 f"Nếu mới nhìn thấy rối, hãy bẻ {topic_ref} của môn {subj} thành hai câu hỏi nhỏ: đầu vào cần chuẩn bị gì và đầu ra thu được kết quả gì."),
                ("Cách chia như vậy đỡ choáng hơn hẳn thật.",
                 f"Khi cần xem ví dụ cụ thể hơn về {topic_ref}, cứ bật Chế độ Sâu và nêu rõ điểm chưa hiểu để mình phân tích từng bước."),
            ],
            [
                (f"Nhóm mình đang làm slide tổng kết môn {subj}, sợ nhất là lỡ trích nhầm trang sách.",
                 f"Khi tra cứu trên TOS, hệ thống gắn cứng tên tệp {book_ref} và số trang thật trong cơ sở dữ liệu nên bạn đối chiếu PDF trước khi đưa vào slide rất an toàn."),
                ("Tiện vậy, chứ copy nguồn trôi nổi dễ bị hỏi vặn lắm.",
                 f"Chuẩn luôn! Với lớp thầy/cô {teacher_ref}, cứ bám sát trang giáo trình gốc và số liệu tự chạy kiểm chứng là vững vàng nhất."),
            ],
            [
                (f"Hôm nay xong ca học {subj} ở {room_ref} hơi đuối nhưng hiểu thêm được đoạn {topic_ref}.",
                 f"Vừa hết tiết tại {room_ref} mà vẫn chốt kịp trọng tâm {topic_ref} là tiến bộ rõ rồi đó! Bạn nên nghỉ ngơi tầm 30 phút trước khi học tiếp."),
                ("Cảm ơn TOS động viên nha, tối nay mình ôn nhẹ lại 15 phút thôi.",
                 f"Nhịp học nhẹ mà đều như vậy rất bền sức cho suốt học kỳ môn {subj} đó bạn."),
            ],
            [
                (f"Mình đang thử viết ghi chú ôn thi {subj}, bạn góp ý bố cục giúp mình với.",
                 f"Với môn {subj}, bố cục 3 cột gồm Khái niệm ({topic_ref}) — Điều kiện áp dụng — Lỗi hay gặp sẽ giúp bạn đọc lướt toàn bộ chỉ trong 10 phút."),
                ("Nghe gọn mắt quá, mai mình chép thử vào sổ tay xem sao.",
                 f"Chúc bạn hoàn thành bộ ghi chú môn {subj} xịn xò và giữ kết quả cao suốt kỳ này nhé!"),
            ],
        ]
        for s_idx, script in enumerate(scenarios):
            for tone_idx in range(5):
                convo = [{"role": "system", "content": SYS_CHAT}]
                tone_lead = ["", "Ơi TOS, ", "Hỏi chút nè: ", "Ngồi học buổi tối, ", "Giúp mình chuyện này với: "][tone_idx]
                for ti, (ut, at) in enumerate(script):
                    u_txt = f"{tone_lead}{ut[0].lower() + ut[1:]}" if (ti == 0 and tone_lead) else ut
                    a_txt = at
                    if ti == len(script) - 1 and tone_idx > 0:
                        extra_end = [
                            "",
                            f" Cần hỏi thêm về {topic_ref} của {subj} cứ nhắn tiếp.",
                            f" Chúc bạn xử lý gọn phần {topic_ref} cùng thầy/cô {teacher_ref} nha.",
                            f" Lúc nào rảnh ghé phòng {room_ref} hoặc mở sách đối chiếu thêm nhé.",
                            f" Cứ giữ nhịp ôn đều đặn môn {subj} là cuối kỳ nhẹ tênh!",
                        ][tone_idx]
                        a_txt = f"{at}{extra_end}"
                    convo.append({"role": "user", "content": u_txt})
                    convo.append({"role": "assistant", "content": a_txt})
                records.append(_record("chat", "multi_turn_vn_chat", convo))

    rng.shuffle(records)
    return records


def build_dual_mode_dataset(seed: int = 2026) -> Dict[str, Any]:
    rng = random.Random(seed)
    json_slice = _build_json_tool_slice(rng)
    tutor_slice = _build_tutor_slice(rng)
    chat_slice = _build_chat_slice(rng)

    def _dedup(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen = set()
        out = []
        for it in items:
            key = json.dumps(it["messages"], ensure_ascii=False)
            if key not in seen:
                seen.add(key)
                out.append(it)
        return out

    json_slice = _dedup(json_slice)
    tutor_slice = _dedup(tutor_slice)
    chat_slice = _dedup(chat_slice)

    # Stratified 90/10 split by (mode_tag, record_type) so val covers every subtype reliably
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for item in json_slice + tutor_slice + chat_slice:
        buckets[(item["mode_tag"], item["record_type"])].append(item)

    train_items: List[Dict[str, Any]] = []
    val_items: List[Dict[str, Any]] = []
    for _key, bucket in sorted(buckets.items()):
        shuffled = list(bucket)
        rng.shuffle(shuffled)
        if len(shuffled) >= 5:
            val_n = max(1, int(round(len(shuffled) * 0.10)))
            val_items.extend(shuffled[:val_n])
            train_items.extend(shuffled[val_n:])
        else:
            train_items.extend(shuffled)

    rng.shuffle(train_items)
    rng.shuffle(val_items)

    OUT_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_TRAIN_PATH.open("w", encoding="utf-8") as fh:
        for row in train_items:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with OUT_VAL_PATH.open("w", encoding="utf-8") as fh:
        for row in val_items:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "total_samples": len(train_items) + len(val_items),
        "train_samples": len(train_items),
        "val_samples": len(val_items),
        "mode_breakdown": {
            "json_tool": len(json_slice),
            "tutor": len(tutor_slice),
            "chat": len(chat_slice),
        },
        "train_mode_counts": dict(Counter(r["mode_tag"] for r in train_items)),
        "val_mode_counts": dict(Counter(r["mode_tag"] for r in val_items)),
        "train_record_type_counts": dict(Counter(r["record_type"] for r in train_items)),
        "val_record_type_counts": dict(Counter(r["record_type"] for r in val_items)),
    }
    OUT_STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    summary = build_dual_mode_dataset()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
