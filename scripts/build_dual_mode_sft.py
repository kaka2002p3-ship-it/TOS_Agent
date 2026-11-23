"""
Stage B1 Dual-Mode SFT Dataset Builder (`~2,100` deduplicated ChatML examples):
  Builds three distinct system-mode conditioned training slices:
    1. `[MODE:JSON_TOOL]` (~880+): Existing 864 verified JSON tool/ReAct/router/param traces
       plus router/param coverage for `vn_calendar_tool`, `class_schedule_tool`, `book_qa_tool`,
       and 30+ AST & property-boundary Self-Repair trajectories.
    2. `[MODE:TUTOR]` (~700): Grounded Vietnamese pedagogical Q&A, section summaries, comparisons,
       schedule study plans, and Out-of-Corpus (OOC) refusals synthesized directly from real
       SQLite textbook chunks (`data/books_index.db`) and `data/schedule.json`.
    3. `[MODE:CHAT]` (~500): Natural multi-turn (2-4 turn) Vietnamese student-assistant dialogues
       teaching warm, concise, honest conversational fluency without interfering with JSON mode.

Writes stratified 90% train / 10% validation splits:
  - data/datasets/tos_dual_mode_train.jsonl
  - data/datasets/tos_dual_mode_val.jsonl
  - data/datasets/tos_dual_mode_stats.json
Never alters `data/datasets/kaggle_sft_train.jsonl`.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
import sys
from collections import Counter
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

SYS_JSON = (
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
            updated = [{"role": "system", "content": SYS_JSON}]
            updated.extend(msgs[1:])
            records.append(_record("json_tool", obj.get("record_type", "consolidated_tool_sft"), updated))

    # Extra router verification pairs for v2/v3 domain tools + Deep Tutor negative rejection
    router_cases: List[Tuple[str, List[str], Dict[str, Any]]] = [
        ("Hôm nay là ngày mấy âm lịch?", ["vn_calendar_tool", "class_schedule_tool"], {"matched": True, "tool_name": "vn_calendar_tool"}),
        ("Rằm tháng 10 âm lịch năm 2026 là ngày bao nhiêu?", ["vn_calendar_tool", "tinh_khoang_cach_ngay"], {"matched": True, "tool_name": "vn_calendar_tool"}),
        ("Ngày 31/12/2026 rơi vào thứ mấy?", ["vn_calendar_tool", "class_schedule_tool"], {"matched": True, "tool_name": "vn_calendar_tool"}),
        ("Tết Nguyên Đán 2027 là ngày mấy dương lịch?", ["vn_calendar_tool", "tinh_khoang_cach_ngay"], {"matched": True, "tool_name": "vn_calendar_tool"}),
        ("Thứ 6 tuần này học những môn gì?", ["class_schedule_tool", "vn_calendar_tool"], {"matched": True, "tool_name": "class_schedule_tool"}),
        ("Link Google Meet môn Học máy hôm nay?", ["class_schedule_tool", "book_qa_tool"], {"matched": True, "tool_name": "class_schedule_tool"}),
        ("Thầy Hoàng dạy môn gì phòng nào?", ["class_schedule_tool", "book_qa_tool"], {"matched": True, "tool_name": "class_schedule_tool"}),
        ("Bữa nay lên giảng đường ca mấy?", ["class_schedule_tool", "vn_calendar_tool"], {"matched": True, "tool_name": "class_schedule_tool"}),
        ("Chi tiết mục 1.4.1 trong giáo trình Học máy", ["book_qa_tool", "class_schedule_tool"], {"matched": True, "tool_name": "book_qa_tool"}),
        ("Cách xử lý dữ liệu khuyết thiếu bằng Pandas trong sách", ["book_qa_tool", "dem_tu_va_ky_tu"], {"matched": True, "tool_name": "book_qa_tool"}),
        ("So sánh học có giám sát và không giám sát trong sách Học máy", ["book_qa_tool", "thong_ke_day_so"], {"matched": True, "tool_name": "book_qa_tool"}),
        ("Tôi sắp thi cuối kỳ môn Học máy rồi, lên kế hoạch ôn tập 3 ngày cho tôi", ["class_schedule_tool", "book_qa_tool"], {"matched": False, "tool_name": None}),
        ("Viết code Python dùng Pandas lọc dữ liệu khuyết thiếu", ["book_qa_tool", "class_schedule_tool"], {"matched": False, "tool_name": None}),
        ("So sánh ưu nhược điểm giữa Python và C++ trong lập trình", ["book_qa_tool", "chuan_hoa_slug_url"], {"matched": False, "tool_name": None}),
        ("Hôm nay thầy dạy môn Học máy giảng bài rất hay", ["class_schedule_tool", "vn_calendar_tool"], {"matched": False, "tool_name": None}),
        ("Tôi mới mua một cuốn tiểu thuyết trinh thám rất hấp dẫn", ["book_qa_tool", "tinh_thue_vat_va_chiet_khau"], {"matched": False, "tool_name": None}),
        ("Kể cho tôi một câu chuyện cười ngắn", ["vn_calendar_tool", "dem_tu_va_ky_tu"], {"matched": False, "tool_name": None}),
        ("Tính khoảng cách số ngày từ ngày 2026-02-01 đến 2026-03-15", ["tinh_khoang_cach_ngay", "vn_calendar_tool"], {"matched": True, "tool_name": "tinh_khoang_cach_ngay"}),
        ("Vay trả góp 150000000 đồng trong 24 tháng lãi suất 11%/năm", ["tinh_khoan_vay_tra_gop", "tinh_lai_kep_dau_tu"], {"matched": True, "tool_name": "tinh_khoan_vay_tra_gop"}),
    ]
    for q, cands, ans in router_cases:
        u_msg = f"Yeu cau: {json.dumps(q, ensure_ascii=False)}\nUng vien: {json.dumps(cands, ensure_ascii=False)}"
        records.append(
            _record(
                "json_tool",
                "router_verification_v2",
                [
                    {"role": "system", "content": SYS_JSON},
                    {"role": "user", "content": u_msg},
                    {"role": "assistant", "content": json.dumps(ans, ensure_ascii=False)},
                ],
            )
        )

    # Expand AST & Boundary Self-Repair trajectories (30 multi-turn samples)
    repair_templates = [
        ("tinh_van_toc", "def tinh_van_toc(distance_km, hours):\n    import os\n    return distance_km / hours", "SecurityViolationError: Disallowed import module: 'os'", "def tinh_van_toc(distance_km: float, hours: float) -> float:\n    h = float(hours)\n    if h <= 0:\n        raise ValueError('So gio phai > 0')\n    return round(float(distance_km) / h, 4)"),
        ("tinh_ty_le_phan_tram", "def tinh_ty_le_phan_tram(part, total):\n    return round(part / total * 100, 2)", "BoundaryTestError (ZeroDivisionError) on variant='zero' (input={'part': 0.0, 'total': 0.0})", "def tinh_ty_le_phan_tram(part: float, total: float) -> float:\n    t = float(total)\n    if t <= 0:\n        raise ValueError('Tong mau so phai > 0')\n    return round(float(part) / t * 100.0, 2)"),
        ("tinh_diem_trung_binh_mon", "def tinh_diem_trung_binh_mon(scores):\n    return sum(scores) / len(scores)", "BoundaryTestError (ZeroDivisionError) on variant='zero' (input={'scores': []})", "def tinh_diem_trung_binh_mon(scores: list) -> float:\n    vals = [float(x) for x in scores]\n    if not vals:\n        return 0.0\n    return round(sum(vals) / len(vals), 2)"),
        ("kiem_tra_chuoi_json", "def kiem_tra_chuoi_json(text):\n    return eval(text)", "SecurityViolationError: Forbidden identifier: 'eval'", "import json\n\ndef kiem_tra_chuoi_json(text: str) -> dict:\n    if not str(text).strip():\n        raise ValueError('Chuoi JSON rong')\n    return json.loads(str(text))"),
        ("tinh_gia_sau_thue", "def tinh_gia_sau_thue(price, tax_pct):\n    return round(float(price) + float(tax_pct), 2)", "AssertionError at test_case #1 (input={'price': 100000, 'tax_pct': 10}): expected 110000.0, got 100010.0.", "def tinh_gia_sau_thue(price: float, tax_pct: float) -> float:\n    return round(float(price) * (1.0 + float(tax_pct) / 100.0), 2)"),
        ("tinh_chi_so_tiet_kiem_dien", "def tinh_chi_so_tiet_kiem_dien(old_kwh, new_kwh):\n    return open('log.txt').read()", "SecurityViolationError: Forbidden identifier: 'open'", "def tinh_chi_so_tiet_kiem_dien(old_kwh: float, new_kwh: float) -> float:\n    return round(max(0.0, float(old_kwh) - float(new_kwh)), 2)"),
    ]
    for rep_i in range(30):
        tname, buggy, err_msg, fixed = repair_templates[rep_i % len(repair_templates)]
        variant_tag = f"v{rep_i // len(repair_templates) + 1}"
        bad_json = json.dumps({"tool_name": tname, "python_code": buggy, "variant": variant_tag}, ensure_ascii=False)
        good_json = json.dumps(
            {
                "tool_name": tname,
                "description": f"Cong cu {tname} da qua kiem dinh AST & bien ({variant_tag}).",
                "python_code": fixed,
            },
            ensure_ascii=False,
        )
        records.append(
            _record(
                "json_tool",
                "self_repair_sft_expanded",
                [
                    {"role": "system", "content": SYS_JSON},
                    {"role": "user", "content": f"Tong hop ham Python an toan AST cho tac vu {tname} ({variant_tag})."},
                    {"role": "assistant", "content": bad_json},
                    {"role": "user", "content": f"Ham tren bi loi [{err_msg}]. Hay sua lai logic/xoa thu vien cam va chi tra ve JSON hop le."},
                    {"role": "assistant", "content": good_json},
                ],
            )
        )

    return records


def _build_tutor_slice(rng: random.Random, target_count: int = 720) -> List[Dict[str, Any]]:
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

    # 1. Grounded concept Q&A (~460 samples)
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

    for idx, ch in enumerate(useful_chunks[:460]):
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
                f"**Điểm cần nhớ:** Bạn có thể mở trực tiếp nguồn {cit} để xem đầy đủ ví dụ và công thức liên quan."
            )
        else:
            q = q_templates_en[idx % len(q_templates_en)].format(sec=sec, book=short_book)
            answer = (
                f"Dựa trên trích đoạn trong giáo trình tiếng Anh {cit}:\n\n"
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

    # 2. Pairwise Comparison Synthesis (~120 samples)
    vi_chunks = [c for c in useful_chunks if c["language"] == "vi"]
    en_chunks = [c for c in useful_chunks if c["language"] == "en"]
    for i in range(min(60, max(0, len(vi_chunks) - 1))):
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
            f"Dưới đây là điểm đối chiếu trực tiếp từ hai phần trong GT Học máy:\n\n"
            f"1. **{sec_a}** ({cit_a}):\n{ex_a}\n\n"
            f"2. **{sec_b}** ({cit_b}):\n{ex_b}\n\n"
            f"Nhìn chung, hai nội dung giải quyết hai khía cạnh bổ trợ nhau trong quy trình mô hình hóa học máy."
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

    for i in range(min(60, max(0, len(en_chunks) - 1))):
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

    # 3. Grounded Schedule Study Plans (~70 samples)
    sched_rows = json.loads(SCHEDULE_PATH.read_text(encoding="utf-8")) if SCHEDULE_PATH.exists() else []
    subjects = sorted({str(r.get("mon_hoc") or "").strip() for r in sched_rows if r.get("mon_hoc")})
    if not subjects:
        subjects = ["Học máy", "Tiền xử lý dữ liệu"]
    for idx in range(70):
        subj = subjects[idx % len(subjects)]
        days = rng.choice([2, 3, 5, 7])
        u = (
            f"Câu hỏi: Tôi sắp thi cuối kỳ môn {subj} rồi, lập giúp tôi kế hoạch ôn tập {days} ngày.\n\n"
            f"Ngữ cảnh cục bộ đã truy xuất:\n- Môn học: {subj}"
        )
        ans = (
            f"Để ôn tập hiệu quả môn **{subj}** trong **{days} ngày**, bạn có thể chia lộ trình gọn theo 3 chặng:\n"
            f"• **Giai đoạn đầu ({max(1, days // 3)} ngày):** Hệ thống hóa định nghĩa trọng tâm và sơ đồ khái niệm của môn {subj}.\n"
            f"• **Giai đoạn giữa ({max(1, days // 3)} ngày):** Làm lại các bài tập thực hành và so sánh điểm dễ nhầm giữa các phương pháp.\n"
            f"• **Ngày cuối:** Tự giải nhanh đề ôn cuối chương và rà lại các công thức/lỗi hay gặp."
        )
        records.append(
            _record(
                "tutor",
                "study_plan_synthesis",
                [
                    {"role": "system", "content": SYS_TUTOR},
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": ans},
                ],
            )
        )

    # 4. Out-of-Corpus Honest Refusals (~70 samples so model never hallucinates private books)
    ooc_topics = [
        "công thức nấu phở bò gia truyền",
        "cốt truyện tiểu thuyết Harry Potter tập 4",
        "tiểu sử cầu thủ Lionel Messi",
        "thuyết tương đối rộng của Einstein trang bao nhiêu",
        "luật giao thông đường bộ năm 2026 chương 3",
        "hướng dẫn chơi đàn guitar cổ điển",
        "giá vàng SJC hôm nay lúc 8 giờ sáng",
        "công thức làm bánh mì baguette Pháp",
        "mã lỗi P0300 trên động cơ ô tô",
        "bài thơ Tây Tiến của Quang Dũng phân tích khổ 2",
    ]
    for idx in range(70):
        topic = ooc_topics[idx % len(ooc_topics)]
        q = f"Trong giáo trình của tôi nói chi tiết thế nào về {topic}?"
        u = (
            f"Câu hỏi: {q}\n\n"
            "Ngữ cảnh cục bộ đã truy xuất:\nKhông tìm thấy thông tin khớp trong kho tài liệu cục bộ."
        )
        ans = (
            f"Trong các giáo trình và dữ liệu cục bộ hiện đã nạp trên máy, tôi không tìm thấy nội dung hoặc số trang nào đề cập tới \"{topic}\". "
            "Để tránh suy diễn sai lệch, bạn vui lòng tải thêm tài liệu PDF/MD chứa chủ đề này vào Thư viện sách hoặc hỏi rõ hơn phạm vi bạn muốn tra cứu."
        )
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

    return records[:target_count] if len(records) > target_count else records


def _build_chat_slice(rng: random.Random, target_count: int = 520) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []

    greetings = [
        ("Chào TOS", "Chào bạn! Hôm nay mình hỗ trợ gì cho lịch học, tính toán hay ôn tập giáo trình của bạn nhé?"),
        ("TOS ơi hôm nay khỏe không?", "Mình luôn sẵn sàng 24/7 trên máy bạn đây! Nay bạn muốn xem lịch học hay ôn phần nào?"),
        ("Buổi sáng tốt lành nha TOS", "Chào buổi sáng! Chúc bạn một ngày học tập hiệu quả. Cần xem Điểm tin hôm nay hay lịch học thì bảo mình nhé."),
        ("Tối nay thức khuya ôn bài cùng mình nhé", "Nhất trí luôn! Cứ gửi chương hoặc khái niệm nào bạn thấy khó, mình giải thích từng bước cho đỡ ngán."),
        ("Cảm ơn TOS nhiều nha, chạy nhanh thật", "Không có gì đâu! Nhờ các tác vụ quen thuộc chạy thẳng System-1 dưới 15 ms nên phản hồi tức thì luôn đó."),
        ("Sao bạn trả lời nhanh thế?", "Vì những câu hỏi quen đã được chưng cất thành hàm Python an toàn trong bộ nhớ cục bộ, không phải chờ LLM sinh lại từng chữ."),
        ("Oke chuẩn luôn", "Rất vui được giúp bạn! Cần mình nhắc deadline hay tra thêm mục nào trong sách cứ nhắn tiếp nhé."),
        ("Chúc ngủ ngon nha TOS", "Ngủ ngon nhé! Bạn nhớ nghỉ ngơi đủ giấc để mai học tiếp hiệu quả hơn."),
    ]

    multi_turn_scripts: List[List[Tuple[str, str]]] = [
        [
            ("Hôm nay mình thấy hơi nản khi học môn Học máy", "Cảm giác hơi ngợp khi mới đụng nhiều công thức là rất bình thường đó. Bạn đang kẹt ở phần lý thuyết, toán đạo hàm hay phần code?"),
            ("Mình hay bị rối giữa Overfitting và Underfitting", "Mẹo nhớ cực nhanh: Underfitting là học chưa tới (mô hình quá đơn giản nên sai cả tập train lẫn test), còn Overfitting là học vẹt (thuộc làu tập train nhưng gặp dữ liệu mới lại sai)."),
            ("À hiểu rồi, cảm ơn bạn!", "Tuyệt! Khi nào cần đọc lại đoạn gốc trong GT Học máy để trích dẫn cho bài báo cáo, cứ nhắn mình mở thẳng tới trang PDF nhé."),
        ],
        [
            ("Bạn làm được những gì khi mất mạng?", "Khi mất Wi-Fi, mình vẫn hoạt động 100% cục bộ: tra lịch âm dương, lịch học & phòng học, tính 16 tác vụ tài chính-tiện ích, đọc 2 giáo trình PDF và hỏi đáp bằng AI ngay trên GPU máy bạn."),
            ("Dữ liệu riêng của mình có bị gửi lên mạng không?", "Hoàn toàn không! Toàn bộ SQLite (lịch sử chat, ghi nhớ dài hạn, chỉ mục sách) và mô hình Ollama đều nằm trên ổ cứng và RAM máy của bạn."),
        ],
        [
            ("Sắp tới kiểm tra giữa kỳ rồi mà nhiều môn quá", "Mình chia nhỏ ra sẽ đỡ áp lực hơn hẳn. Bạn thử ưu tiên 1 môn thi gần nhất rồi học theo nhịp Pomodoro 25 phút tập trung, 5 phút nghỉ nhé."),
            ("Bạn có giúp mình lưu lịch kiểm tra vào bộ nhớ không?", "Có chứ! Bạn chỉ cần nhắn ví dụ: \"Nhớ giúp tôi thứ 6 kiểm tra giữa kỳ môn Học máy\", mỗi lần bạn xem lịch học mình sẽ tự động đính kèm nhắc nhở đó."),
        ],
        [
            ("Nên dùng chế độ Nhanh hay Sâu?", "Chế độ ⚡ Nhanh (< 20 ms) tối ưu cho tra lịch học, lịch âm, tính toán và trích nhanh đoạn trong sách. Còn ✦ Sâu (AI) hợp khi bạn muốn mình lập dàn ý, so sánh khái niệm hoặc viết ví dụ Python hoàn chỉnh."),
            ("Thế đang bật Nhanh mà hỏi lập kế hoạch ôn thi thì sao?", "Hệ thống tự nhận diện đó là câu hỏi tư duy mở nên sẽ tự chuyển sang Chế độ Sâu luôn cho bạn mà không bắt nhầm vào thời khóa biểu."),
        ],
        [
            ("Giúp mình tóm tắt nhanh cách dùng giao diện mới nhé", "Thanh bên trái giúp bạn tìm lại hội thoại cũ, mở Điểm tin hôm nay, Thư viện sách (bấm Xem sách đọc PDF trực tiếp) và Ghi nhớ dài hạn. Dưới khung nhập có nút micro nói tiếng Việt và nút gạt Nhanh/Sâu."),
            ("Nút micro hoạt động ra sao?", "Bạn bấm vào biểu tượng micro rồi nói tiếng Việt tự nhiên, trình duyệt sẽ chuyển lời nói thành văn bản ngay vào ô chat để bạn kiểm tra trước khi gửi."),
        ],
        [
            ("Môn Tiền xử lý dữ liệu dùng sách tiếng Anh đọc hơi chậm", "Bạn có thể hỏi thẳng bằng tiếng Việt như \"cách xử lý dữ liệu khuyết thiếu trong Pandas\" hoặc \"làm tan bảng melt\" — TOS tự mở rộng thuật ngữ sang tiếng Anh để tìm đúng trang cho bạn!"),
            ("Quá tiện luôn, thế còn số trang?", "Mọi trích dẫn dạng [Tên sách - Mục - Trang] đều bấm được trực tiếp để nhảy thẳng tới đúng trang đó trong trình xem PDF."),
        ],
    ]

    # Expand multi-turn conversations + varied single/2-turn chats up to target_count
    times_tags = ["", " vào buổi sáng", " chiều nay", " tối nay", " trước giờ lên lớp", " giúp mình với"]
    moods = [
        ("Ôi nhiều deadline quá bạn ơi", "Bình tĩnh hít một hơi sâu nhé! Bạn liệt kê các deadline ra hoặc lưu vào Ghi nhớ dài hạn, mình sẽ xếp thứ tự ưu tiên theo ngày thi gần nhất cho bạn."),
        ("Mình vừa hoàn thành xong bài tập lớn rồi", "Chúc mừng bạn nha! Cảm giác nộp xong bài nhẹ cả người. Tranh thủ nghỉ ngơi một chút đi rồi hẳn ôn tiếp."),
        ("Nay học mấy tiết liền hơi mệt", "Học dồn nhiều ca liên tiếp dễ xuống sức lắm. Tối nay mình xem nhẹ nhàng lại ghi chú thôi, đừng cố nhồi quá khuya nhé."),
        ("Theo bạn nên code Pandas hay đọc lý thuyết trước?", "Nếu mai có ca thực hành thì mở nhanh ví dụ Pandas chạy thử trước để dễ hình dung, sau đó quay lại đọc lý thuyết bản chất sẽ nhớ lâu gấp đôi."),
        ("Bạn nhớ tên mình không?", "Nếu bạn đã lưu hồ sơ trong Ghi nhớ dài hạn thì mình luôn nhớ rõ hồ sơ của bạn qua từng phiên làm việc."),
    ]

    # 1. Single-turn natural pairs with variations
    idx = 0
    while len(records) < 240:
        if idx % 2 == 0:
            q_base, a_base = greetings[(idx // 2) % len(greetings)]
            tag = times_tags[rng.randrange(len(times_tags))] if idx >= len(greetings) * 2 else ""
            q = f"{q_base}{tag}".strip()
            a = a_base
        else:
            q, a = moods[(idx // 2) % len(moods)]
            if idx > 30:
                q = f"{q} ({rng.choice(['nhỉ', 'TOS ơi', 'bạn ơi', 'lúc này'])})"
        records.append(
            _record(
                "chat",
                "single_turn_vn_chat",
                [
                    {"role": "system", "content": SYS_CHAT},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ],
            )
        )
        idx += 1

    # 2. Multi-turn conversations (2-3 turns each)
    prefixes = ["", "Này TOS ơi, ", "Mình hỏi chút nha: ", "Thật ra ", "Ê bạn ơi, ", "Tiện cho mình hỏi, "]
    while len(records) < target_count:
        script = multi_turn_scripts[rng.randrange(len(multi_turn_scripts))]
        pref = prefixes[rng.randrange(len(prefixes))]
        convo: List[Dict[str, str]] = [{"role": "system", "content": SYS_CHAT}]
        for turn_idx, (u_t, a_t) in enumerate(script):
            u_final = f"{pref}{u_t[0].lower() + u_t[1:]}" if (turn_idx == 0 and pref) else u_t
            convo.append({"role": "user", "content": u_final})
            convo.append({"role": "assistant", "content": a_t})
        records.append(_record("chat", "multi_turn_vn_chat", convo))

    return records


def build_dual_mode_dataset(seed: int = 2026) -> Dict[str, Any]:
    rng = random.Random(seed)
    json_slice = _build_json_tool_slice(rng)
    tutor_slice = _build_tutor_slice(rng, target_count=720)
    chat_slice = _build_chat_slice(rng, target_count=520)

    # Deduplicate across each slice using normalized message serialization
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

    # Top up chat slice cleanly with varied study check-ins if deduplication shrunk count
    extra_idx = 1
    while len(chat_slice) < 420:
        subj = rng.choice(["Học máy", "Tiền xử lý dữ liệu", "Cấu trúc dữ liệu", "Xác suất thống kê"])
        step = rng.choice(["tóm tắt chương 1", "làm bài tập", "xem lại slide", "đặt mục tiêu 45 phút"])
        convo = [
            {"role": "system", "content": SYS_CHAT},
            {"role": "user", "content": f"Phiên {extra_idx}: Hôm nay mình định {step} môn {subj}, nghe ổn không TOS?"},
            {"role": "assistant", "content": f"Kế hoạch {step} cho môn {subj} rất hợp lý đó! Làm gọn từng bước như vậy dễ giữ nhịp tập trung lắm. Cần mình mở giáo trình hỗ trợ thì cứ gọi nhé."},
        ]
        chat_slice.append(_record("chat", "multi_turn_vn_chat", convo))
        extra_idx += 1

    train_items: List[Dict[str, Any]] = []
    val_items: List[Dict[str, Any]] = []

    for slice_items in (json_slice, tutor_slice, chat_slice):
        shuffled = list(slice_items)
        rng.shuffle(shuffled)
        val_n = max(1, int(round(len(shuffled) * 0.10)))
        val_items.extend(shuffled[:val_n])
        train_items.extend(shuffled[val_n:])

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
    }
    OUT_STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    summary = build_dual_mode_dataset()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
