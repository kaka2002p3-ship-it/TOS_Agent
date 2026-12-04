"""
Short-term session context memory, permanent Long-Term Memory (SQLite),
Schedule <-> Long-Term Memory cross-referencing, conversational System-1 reflexes,
and multi-turn anaphora/follow-up resolution.
"""

import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.schemas import AskResponse
from app.session_store import (
    MAX_SESSION_HISTORY,
    append_session_turn,
    clear_session_history,
    delete_long_term_memory,
    list_long_term_memories,
    load_session_history,
    save_long_term_memory,
    search_long_term_memories,
)
from app.wake.config import _VN_DOMAIN_HINT_TOKENS, strip_vietnamese_accents
from app.wake.extractors import (
    _format_tool_output,
    extract_parameters_deterministic,
    get_schedule_filter_keywords,
)
from app.wake.router import load_registered_tools, normalize_intent_signature

_MAX_SESSION_HISTORY = MAX_SESSION_HISTORY

_WEEKDAY_ALIAS_MAP: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("thu 2", ("thu 2", "thu hai", "t2")),
    ("thu 3", ("thu 3", "thu ba", "t3")),
    ("thu 4", ("thu 4", "thu tu", "t4")),
    ("thu 5", ("thu 5", "thu nam", "t5")),
    ("thu 6", ("thu 6", "thu sau", "t6")),
    ("thu 7", ("thu 7", "thu bay", "t7")),
    ("chu nhat", ("chu nhat", "cn")),
)


def _extract_weekday_keys(norm_text: str) -> set[str]:
    """Return canonical weekday keys ('thu 2'..'thu 7', 'chu nhat') found in normalized text."""
    found: set[str] = set()
    for canon, aliases in _WEEKDAY_ALIAS_MAP:
        if any(re.search(rf"\b{re.escape(al)}\b", norm_text) for al in aliases):
            found.add(canon)
    return found


def _find_related_schedule_memories(result: Any) -> List[str]:
    """
    Cross-reference class_schedule_tool result with cached SQLite long_term_memories
    by active subject names, weekdays/dates, and academic event keywords (< 0.5ms).
    """
    if not isinstance(result, dict):
        return []
    memories = list_long_term_memories(limit=50)
    if not memories:
        return []

    classes = result.get("classes") or []
    weekday_label = str(result.get("weekday") or "").strip()
    target_date_raw = str(result.get("target_date") or "").strip()

    subject_norms: set[str] = set()
    active_weekdays: set[str] = set()
    active_dates: set[str] = set()

    wd_norm = strip_vietnamese_accents(weekday_label)
    active_weekdays.update(_extract_weekday_keys(wd_norm))

    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", target_date_raw):
        parts = target_date_raw.split("-")
        active_dates.add(f"{parts[2]}/{parts[1]}/{parts[0]}")
        active_dates.add(f"{parts[2]}/{parts[1]}")
        active_dates.add(f"{int(parts[2])}/{int(parts[1])}")

    for c in classes:
        if not isinstance(c, dict):
            continue
        subj = strip_vietnamese_accents(str(c.get("mon_hoc") or "")).strip()
        if len(subj) >= 4:
            subject_norms.add(subj)
        thu_n = strip_vietnamese_accents(str(c.get("thu") or "")).strip()
        active_weekdays.update(_extract_weekday_keys(thu_n))
        ngay_vn = str(c.get("ngay_hoc_vn") or "").strip()
        if ngay_vn:
            active_dates.add(ngay_vn)
            dm_parts = ngay_vn.split("/")
            if len(dm_parts) >= 2:
                active_dates.add(f"{dm_parts[0]}/{dm_parts[1]}")
                active_dates.add(f"{int(dm_parts[0])}/{int(dm_parts[1])}")

    is_single_day_view = weekday_label in {"Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật"}

    scored: List[Tuple[int, int, str]] = []
    for m in memories:
        if m.get("category") == "profile" or m.get("fact_key") in {"user_name", "user_profile"}:
            continue
        fact_text = str(m.get("fact_text") or "").strip()
        if not fact_text:
            continue
        m_norm = str(m.get("norm_text") or strip_vietnamese_accents(fact_text))

        note_weekdays = _extract_weekday_keys(m_norm)
        if is_single_day_view and note_weekdays and active_weekdays and not (note_weekdays & active_weekdays):
            continue

        matched_subject = any(re.search(rf"\b{re.escape(s)}\b", m_norm) for s in subject_norms)
        matched_weekday = bool(note_weekdays & active_weekdays)
        matched_date = any(re.search(rf"(?<!\d){re.escape(d)}(?!\d)", m_norm) for d in active_dates)
        has_event_kw = bool(
            re.search(
                r"\b(?:thi|kiem tra|nop|bao cao|deadline|bai tap|thuyet trinh|giua ky|cuoi ky|do an|on tap|van dap)\b",
                m_norm,
            )
        )

        score = 0
        if matched_date:
            score += 4
        if matched_weekday:
            score += 3
        if matched_subject:
            score += 3
        if score == 0:
            continue
        if has_event_kw:
            score += 2
        scored.append((score, int(m.get("id") or 0), fact_text))

    if not scored:
        return []
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    out: List[str] = []
    seen_texts: set[str] = set()
    for _, _, txt in scored:
        if txt not in seen_texts:
            seen_texts.add(txt)
            out.append(txt)
        if len(out) >= 3:
            break
    return out


def _append_schedule_long_term_memories(text: str, result: Any) -> str:
    """Append highlighted related long-term reminders to schedule outputs when matched."""
    notes = _find_related_schedule_memories(result)
    if not notes:
        return text
    if len(notes) == 1:
        return f"{text}\n📌 Ghi nhớ liên quan: {notes[0]}"
    return f"{text}\n📌 Ghi nhớ liên quan:\n" + "\n".join(f"• {n}" for n in notes)


def get_session_memory(device_name: Optional[str] = None) -> Dict[str, List[Dict[str, Any]]]:
    """Return a snapshot of persistent SQLite short-term session history (all devices or one device)."""
    return load_session_history(device_name)


def clear_session_memory(device_name: Optional[str] = None) -> None:
    """Clear persisted session turns (useful in tests or explicit reset)."""
    clear_session_history(device_name)


def _record_session_turn(
    device_name: str,
    query: str,
    mode: str,
    tool_used: Optional[str],
    args: Optional[Dict[str, Any]],
    result: Any,
    reply: str,
) -> None:
    """Persist up to 5 recent turns per device_name into SQLite for cross-restart follow-up resolution."""
    last_book_title = ""
    last_book_topic = ""
    last_subject = ""
    last_date = ""

    if tool_used == "book_qa_tool":
        if isinstance(result, dict):
            chunks = result.get("chunks") or []
            if chunks and isinstance(chunks[0], dict):
                last_book_title = str(chunks[0].get("book_title") or "").strip()
        if not last_book_title and isinstance(args, dict):
            last_book_title = str(args.get("book_filter") or "").strip()
        last_book_topic = str(args.get("query") or query).strip() if isinstance(args, dict) else query.strip()

    if tool_used == "class_schedule_tool":
        if isinstance(args, dict):
            last_subject = str(args.get("subject_filter") or "").strip()
            last_date = str(args.get("target_date") or "").strip()
        if isinstance(result, dict):
            classes = result.get("classes") or []
            if not last_subject and classes and isinstance(classes[0], dict):
                last_subject = str(classes[0].get("mon_hoc") or "").strip()
            if not last_date:
                last_date = str(result.get("target_date") or "").strip()

    if tool_used == "vn_calendar_tool" and isinstance(result, dict):
        last_date = str(result.get("solar_date") or result.get("date") or "").strip()

    append_session_turn(
        device_name,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "query": query,
            "mode": mode,
            "tool_used": tool_used,
            "args": dict(args) if isinstance(args, dict) else {},
            "result": result if isinstance(result, dict) else None,
            "reply": reply,
            "last_tool": tool_used or "",
            "last_book_title": last_book_title,
            "last_book_topic": last_book_topic,
            "last_subject": last_subject,
            "last_date": last_date,
        },
        max_history=_MAX_SESSION_HISTORY,
    )


def _handle_greeting_or_capability(query: str) -> Optional[Tuple[str, str]]:
    """
    System-1 Reflex for natural Vietnamese greetings and dynamic capability help (< 1ms).
    Prevents 7B SFT model from overfitting and hallucinating math answers on chat queries.
    """
    stripped = query.strip()
    norm = re.sub(r"[!?.,:;\"']+", " ", strip_vietnamese_accents(stripped))
    norm = re.sub(r"\s+", " ", norm).strip()

    if re.fullmatch(
        r"(?:xin chao|chao|chao ban|chao tos|chao ad|chao bot|hello|hi|hey|alo|tos|tos oi|chao buoi sang|chao buoi trua|chao buoi chieu|chao buoi toi)",
        norm,
    ):
        return (
            "Chào bạn! Tôi là TOS — trợ lý AI cá nhân chạy cục bộ của bạn. "
            "Tôi có thể tra cứu lịch học & link Google Meet, xem lịch Dương ↔ Âm lịch Việt Nam, "
            "tính thuế/lãi suất/điện nước/BMI và xử lý văn bản. Bạn cần hỗ trợ gì hôm nay?",
            "system1_greeting",
        )

    if re.fullmatch(
        r"(?:sao nhanh the|nhanh the|nhanh qua|nhanh vay|gioi qua|hay qua|hay nhi|tuyet voi|xin qua|dinh qua|tot lam|chuan luon|ok|oke|okay|ok cam on|cam on|cam on ban|cam on tos|cam on nhe|thanks|thank you|good job)",
        norm,
    ) or re.search(
        r"^(?:sao\s+nhanh\s+the|nhanh\s+the\s+nhi|cam\s+on\s+tos|cam\s+on\s+ban|gioi\s+qua\s+ta)\b",
        norm,
    ):
        return (
            "Cảm ơn bạn! Nhờ cơ chế System-1 Fast Reflex chạy trực tiếp trên máy nên các tác vụ quen thuộc chỉ mất vài mili-giây. Bạn cần tôi tra cứu hay tính toán gì tiếp không?",
            "system1_greeting",
        )

    if re.search(
        r"\b(?:ban lam duoc gi|lam duoc nhung gi|ho tro toi|ho tro nhung muc nao|ho tro gi|ho tro duoc gi|co nhung cong cu nao|danh sach cong cu|chuc nang cua ban|ban la ai|gioi thieu ban than|tos la gi|co the giup gi|co the giup toi|giup toi.*cong viec|giup duoc gi|giup toi nhung gi)\b",
        norm,
    ):
        tools = load_registered_tools()
        has_sched = any(t.tool_name == "class_schedule_tool" for t in tools)
        has_cal = any(t.tool_name == "vn_calendar_tool" for t in tools)
        has_book = any(t.tool_name == "book_qa_tool" for t in tools)
        extra_calc = [
            t.tool_name
            for t in tools
            if t.tool_name not in {"class_schedule_tool", "vn_calendar_tool", "book_qa_tool"}
        ]
        bullets = []
        if has_sched:
            bullets.append("• Thời khóa biểu cá nhân (`class_schedule_tool`): tra theo ngày, hôm nay/ngày mai, cả tuần, theo môn học, giảng viên và link Google Meet.")
        if has_cal:
            bullets.append("• Lịch Việt Nam 2 chiều (`vn_calendar_tool`): xem ngày/thứ/giờ hiện tại và đổi Dương ↔ Âm lịch Can Chi.")
        if has_book:
            bullets.append("• Đọc & Hỏi đáp Sách/Tài liệu cục bộ (`book_qa_tool`): tìm kiếm xuyên ngôn ngữ Anh ↔ Việt trên PDF, DOCX, TXT, MD, EPUB kèm trích dẫn nguồn.")
        if extra_calc:
            bullets.append(
                f"• {len(extra_calc)} công cụ tiện ích & tính toán đã học: thuế VAT & chiết khấu, lãi suất/lãi kép/trả góp, thuế TNCN, tiền điện/nước, cước ship, ngoại tệ, BMI, thống kê, khoảng cách ngày, nhiệt độ, slug/email/đếm từ."
            )
        bullets.append("• Chế độ Sâu (AI): tổng hợp mạch lạc so sánh khái niệm, lập kế hoạch ôn tập và viết code từ ngữ cảnh giáo trình.")
        return (
            f"Hiện tôi đang có sẵn {len(tools)} công cụ đã xác thực AST trong hệ thống:\n" + "\n".join(bullets),
            "system1_capability",
        )

    return None


def _handle_long_term_memory_reflex(query: str, device_name: str) -> Optional[Tuple[str, str]]:
    """
    System-1 Fast Reflex for permanent SQLite Long-Term Memory (< 2ms):
      - Save profile facts ("Tôi tên là ...") & reminders/notes ("Nhớ giúp tôi: ...")
      - Recall profile / specific or all stored memories ("Tôi tên là gì?", "Tôi đã dặn gì?")
      - Delete specific or all memories ("Xóa ghi nhớ ...", "Quên tất cả ghi nhớ")
    Guardrail: ignores negative-recall / book queries ("Tôi không nhớ công thức...", "trong sách").
    """
    stripped = query.strip()
    norm = re.sub(r"[!?.,:;\"']+", " ", strip_vietnamese_accents(stripped))
    norm = re.sub(r"\s+", " ", norm).strip()

    if re.search(
        r"\b(?:khong nho|chua nho|quen mat cong thuc|trong sach|giao trinh|tai lieu)\b",
        norm,
    ):
        return None

    # 1. Delete / Forget commands
    if re.search(
        r"^(?:hay\s+)?(?:xoa|quen)\s+(?:tat\s+ca|het|toan\s+bo)\s+(?:ghi\s+nho|bo\s+nho|nhac\s+nho)\b",
        norm,
    ):
        count = delete_long_term_memory("all")
        return (
            f"Đã xóa toàn bộ {count} mục trong bộ nhớ dài hạn."
            if count > 0
            else "Bộ nhớ dài hạn hiện đang trống.",
            "system1_long_term_memory",
        )

    m_del = re.match(
        r"^\s*(?:hãy\s+|hay\s+)?(?:xóa\s+ghi\s+nhớ|xoa\s+ghi\s+nho|xóa\s+nhắc\s+nhở|xoa\s+nhac\s+nho|"
        r"quên\s+ghi\s+nhớ|quen\s+ghi\s+nho|quên\s+việc|quen\s+viec)\s*[:,-]?\s*(.+?)(?:\s+đi|\s+di)?\s*[.?!]*$",
        stripped,
        flags=re.IGNORECASE,
    )
    if m_del:
        target_kw = m_del.group(1).strip()
        count = delete_long_term_memory(target_kw)
        if count > 0:
            return (
                f"Đã xóa {count} ghi nhớ khớp với \"{target_kw}\" khỏi bộ nhớ dài hạn.",
                "system1_long_term_memory",
            )
        return (
            f"Không tìm thấy ghi nhớ nào khớp với \"{target_kw}\" trong bộ nhớ dài hạn.",
            "system1_long_term_memory",
        )

    # 2. Recall commands (check before Save so questions never save themselves)
    if re.search(
        r"\b(?:can\s+(?:nhung\s+)?thong\s+tin\s+gi\s+ve\s+toi|luu\s+thong\s+tin\s+gi\s+ve\s+toi|lam\s+sao\s+de\s+ban\s+nho\s+toi)\b",
        norm,
    ):
        return (
            "Bạn có thể giới thiệu trực tiếp (ví dụ: 'Tôi là Đàm Đức Lương, sinh ngày ..., học trường ...') "
            "hoặc dặn 'Nhớ giúp tôi: ...' để tôi lưu vĩnh viễn vào bộ nhớ dài hạn.",
            "system1_long_term_memory",
        )

    if re.search(
        r"\b(?:(?:toi|tao|minh|to|anh|em)\s+(?:la\s+ai|ten\s+gi|ten\s+la\s+gi)|ten\s+(?:cua\s+)?(?:toi|tao|minh|to)\s+la\s+gi|"
        r"ban\s+co\s+nho\s+ten\s+(?:toi|tao|minh)|ban\s+co\s+biet\s+(?:toi|tao|minh)\s+la\s+ai|ban\s+biet\s+gi\s+ve\s+(?:toi|tao|minh)|"
        r"thong\s+tin\s+(?:ca\s+nhan\s+)?cua\s+(?:toi|tao|minh)|(?:toi|tao|minh)\s+sinh\s+ngay\s+(?:nao|may|bao\s+nhieu)|ngay\s+sinh\s+cua\s+(?:toi|tao|minh)|"
        r"(?:toi|tao|minh)\s+hoc\s+truong\s+nao|(?:toi|tao|minh)\s+hoc\s+o\s+dau)\b",
        norm,
    ):
        memories = list_long_term_memories(limit=50)
        by_key = {m.get("fact_key"): m.get("fact_text", "") for m in memories if m.get("fact_key")}
        asking_name_only = bool(
            re.search(
                r"\b(?:(?:toi|tao|minh|to)\s+ten\s+gi|(?:toi|tao|minh|to)\s+ten\s+la\s+gi|ten\s+(?:cua\s+)?(?:toi|tao|minh|to)\s+la\s+gi|ban\s+co\s+nho\s+ten\s+(?:toi|tao|minh))\b",
                norm,
            )
        )
        if asking_name_only and by_key.get("user_name"):
            return (f"[Bộ nhớ dài hạn] {by_key['user_name']}.", "system1_long_term_memory")
        if by_key.get("user_profile"):
            return (f"[Bộ nhớ dài hạn] {by_key['user_profile']}.", "system1_long_term_memory")
        if by_key.get("user_name"):
            return (f"[Bộ nhớ dài hạn] {by_key['user_name']}.", "system1_long_term_memory")
        return (
            "Bạn chưa lưu tên trong bộ nhớ dài hạn. Bạn có thể giới thiệu 'Tôi là ...' hoặc 'Tôi tên là ...' để tôi ghi nhớ nhé!",
            "system1_long_term_memory",
        )

    if re.search(
        r"\b(?:toi\s+(?:da|tung)\s+dan\s+gi|toi\s+co\s+dan\s+gi|danh\s+sach\s+ghi\s+nho|xem\s+ghi\s+nho|ghi\s+nho\s+cua\s+toi|ban\s+nho\s+duoc\s+gi\s+ve\s+toi|nhung\s+gi\s+da\s+nho)\b",
        norm,
    ):
        matches = search_long_term_memories(stripped, top_k=10)
        if not matches:
            matches = list_long_term_memories(limit=10)
        if not matches:
            return ("Bộ nhớ dài hạn hiện chưa lưu ghi chú nào.", "system1_long_term_memory")
        lines = [f"{idx}) {m['fact_text']} ({m['category']})" for idx, m in enumerate(matches, start=1)]
        return ("[Bộ nhớ dài hạn]\n" + "\n".join(lines), "system1_long_term_memory")

    if "?" not in stripped and not re.search(r"\b(?:la\s+ai|la\s+gi|ten\s+gi|truong\s+nao|ngay\s+nao|ngay\s+may)\b", norm):
        m_name = re.match(
            r"^\s*(?:tôi\s+tên\s+là|toi\s+ten\s+la|tên\s+tôi\s+là|ten\s+toi\s+la|"
            r"mình\s+tên\s+là|minh\s+ten\s+la|tớ\s+tên\s+là|to\s+ten\s+la|"
            r"tôi\s+là|toi\s+la|mình\s+là|minh\s+la)\s+(.+)$",
            stripped,
            flags=re.IGNORECASE,
        )
        if m_name:
            intro_body = m_name.group(1).strip().rstrip(".")
            if intro_body:
                primary_name = re.split(r"[,;]|\b(?:sinh|học|ở|tại|làm|là\s+sinh\s+viên|và\s+(?:tôi|mình|bạn)|hiện)\b", intro_body, maxsplit=1, flags=re.IGNORECASE)[0].strip()
                primary_name = primary_name or intro_body
                saved_name = save_long_term_memory(
                    f"Tên của bạn là {primary_name}",
                    category="profile",
                    fact_key="user_name",
                    device_name=device_name,
                )
                if len(intro_body) > len(primary_name):
                    flipped_intro = re.sub(
                        r"\b(tôi|mình|tớ|bạn)\b",
                        lambda m: (
                            "tôi"
                            if m.group(1).lower() == "bạn"
                            else ("bạn" if m.group(1).islower() else "Bạn")
                        ),
                        intro_body,
                        flags=re.IGNORECASE,
                    )
                    saved_profile = save_long_term_memory(
                        f"Bạn là {flipped_intro}",
                        category="profile",
                        fact_key="user_profile",
                        device_name=device_name,
                    )
                    return (f"Đã ghi nhớ vào bộ nhớ dài hạn: {saved_profile['fact_text']}.", "system1_long_term_memory")
                return (f"Đã ghi nhớ vào bộ nhớ dài hạn: {saved_name['fact_text']}.", "system1_long_term_memory")

    m_save = re.match(
        r"^\s*(?:hãy\s+|hay\s+)?(?:nhớ\s+giúp(?:\s+tôi)?|nho\s+giup(?:\s+toi)?|ghi\s+nhớ(?:\s+giúp(?:\s+tôi)?)?|ghi\s+nho(?:\s+giup(?:\s+toi)?)?|"
        r"lưu\s+ghi\s+nhớ|luu\s+ghi\s+nho|ghi\s+chú\s+lại|ghi\s+chu\s+lai|nhắc\s+tôi|nhac\s+toi|hãy\s+nhớ\s+rằng|hay\s+nho\s+rang)\s*[:,-]?\s*(.+)$",
        stripped,
        flags=re.IGNORECASE,
    )
    if m_save:
        fact_body = m_save.group(1).strip()
        if fact_body:
            saved = save_long_term_memory(fact_body, category="note", device_name=device_name)
            return (f"Đã ghi nhớ vào bộ nhớ dài hạn: \"{saved['fact_text']}\".", "system1_long_term_memory")

    return None


def _handle_short_fragment_guardrail(query: str) -> Optional[Tuple[str, str]]:
    """Polite clarification guardrail for overly short / ambiguous fragments like 'Hôm'."""
    stripped = query.strip()
    norm = re.sub(r"[!?.,:;\"']+", " ", strip_vietnamese_accents(stripped))
    norm = re.sub(r"\s+", " ", norm).strip()
    tokens = re.findall(r"[a-z0-9]+", norm)
    if len(stripped) < 4 or (len(tokens) <= 1 and not re.search(r"\d", stripped)):
        return (
            f"Câu hỏi '{stripped}' hơi ngắn hoặc chưa đủ ngữ cảnh. "
            "Bạn muốn hỏi về lịch học, xem ngày Âm/Dương lịch, hay tính toán vấn đề gì? Hãy gõ rõ hơn nhé!",
            "system1_guardrail",
        )
    return None


def _resolve_followup_with_memory(query: str, device_name: str) -> Optional[AskResponse]:
    """
    Resolve short multi-turn follow-up queries using the device's short-term memory (last 5 turns):
      - "Ai dạy môn đó?" / "Giảng viên là ai?"
      - "Học ở phòng nào?" / "Có link Meet không?"
      - "Học tiết mấy?" / "Ca nào?"
      - "Còn ngày kia?" / "Thế còn thứ 6?" / "Còn tuần sau?"
    """
    history = load_session_history(device_name).get(device_name, [])
    if not history:
        return None

    started = time.perf_counter()
    norm = strip_vietnamese_accents(query)

    last_tool_turn = None
    for turn in reversed(history):
        if turn.get("tool_used"):
            last_tool_turn = turn
            break
    if last_tool_turn is None:
        return None

    last_tool = last_tool_turn.get("tool_used")
    last_result = last_tool_turn.get("result") or {}
    last_args = last_tool_turn.get("args") or {}

    if last_tool == "class_schedule_tool" and isinstance(last_result, dict):
        classes = last_result.get("classes") or []
        subj_kws, teacher_kws = get_schedule_filter_keywords()
        has_new_filter = any(
            re.search(rf"\b{re.escape(kw)}\b", norm) for kw, _ in subj_kws
        ) or any(
            re.search(rf"\b{re.escape(kw)}\b", norm) for kw, _ in teacher_kws
        )
        has_new_time = bool(
            re.search(
                r"\b(?:hom nay|ngay mai|ngay kia|hom qua|thu\s*(?:2|3|4|5|6|7|hai|ba|tu|nam|sau|bay)|chu nhat|tuan sau|tuan toi|tuan truoc|tuan\s*\d+)\b|\d{1,2}/\d{1,2}",
                norm,
            )
        )

        if not has_new_filter and not has_new_time and re.search(
            r"\b(?:ai day|giang vien|thay nao|co nao|thay hay co|thay giao|co giao|nguoi day)\b",
            norm,
        ):
            if not classes:
                reply = "[Memory Follow-up: class_schedule_tool] Buổi bạn vừa hỏi không có lịch học nào nên không có giảng viên."
            else:
                lines = []
                seen = set()
                for c in classes:
                    pair = (c.get("mon_hoc", ""), c.get("giang_vien", ""))
                    if pair in seen:
                        continue
                    seen.add(pair)
                    lines.append(f"• **{pair[0]}**: {pair[1]}")
                reply = _append_schedule_long_term_memories(
                    "[Memory Follow-up: class_schedule_tool] Giảng viên giảng dạy:\n" + "\n".join(lines),
                    last_result,
                )
            latency_ms = max(1, int((time.perf_counter() - started) * 1000))
            _record_session_turn(device_name, query, "consolidated_tool", "class_schedule_tool", last_args, last_result, reply)
            return AskResponse(reply=reply, mode="consolidated_tool", tool_used="class_schedule_tool", steps_count=1, latency_ms=latency_ms)

        if not has_new_filter and not has_new_time and re.search(
            r"\b(?:phong nao|phong may|phong hoc|o dau|dia diem|link meet|co meet|link khong|hoc online|truc tiep|online khong)\b",
            norm,
        ):
            if not classes:
                reply = "[Memory Follow-up: class_schedule_tool] Buổi bạn vừa hỏi không có lịch học nào."
            else:
                lines = []
                for c in classes[:5]:
                    meet = str(c.get("meet_link", "") or "").strip()
                    loc = str(c.get("phong_hoc", "")).strip()
                    ngay = c.get("ngay_hoc_vn") or c.get("thu") or ""
                    if meet:
                        lines.append(f"• **{c.get('mon_hoc', '')}** ({ngay}): Học Online Google Meet ({loc})")
                    else:
                        lines.append(f"• **{c.get('mon_hoc', '')}** ({ngay}): Phòng {loc} (Học trực tiếp)")
                reply = _append_schedule_long_term_memories(
                    "[Memory Follow-up: class_schedule_tool] Địa điểm học:\n" + "\n".join(lines),
                    last_result,
                )
            latency_ms = max(1, int((time.perf_counter() - started) * 1000))
            _record_session_turn(device_name, query, "consolidated_tool", "class_schedule_tool", last_args, last_result, reply)
            return AskResponse(reply=reply, mode="consolidated_tool", tool_used="class_schedule_tool", steps_count=1, latency_ms=latency_ms)

        if not has_new_filter and not has_new_time and re.search(
            r"\b(?:tiet may|bao nhieu tiet|ca nao|may gio|luc nao|thoi gian)\b",
            norm,
        ):
            if not classes:
                reply = "[Memory Follow-up: class_schedule_tool] Buổi bạn vừa hỏi không có tiết học nào."
            else:
                lines = [
                    f"• **{c.get('mon_hoc', '')}** ({c.get('ngay_hoc_vn') or c.get('thu') or ''}): Tiết {c.get('tiet', '')} — {c.get('thoi_gian', '')}"
                    for c in classes[:5]
                ]
                reply = _append_schedule_long_term_memories(
                    "[Memory Follow-up: class_schedule_tool] Thời gian học:\n" + "\n".join(lines),
                    last_result,
                )
            latency_ms = max(1, int((time.perf_counter() - started) * 1000))
            _record_session_turn(device_name, query, "consolidated_tool", "class_schedule_tool", last_args, last_result, reply)
            return AskResponse(reply=reply, mode="consolidated_tool", tool_used="class_schedule_tool", steps_count=1, latency_ms=latency_ms)

    if last_tool == "book_qa_tool":
        inferred_sig = normalize_intent_signature(query)
        other_domain_tools = set(_VN_DOMAIN_HINT_TOKENS.keys()) - {"book_qa_tool"}
        mentions_subsec = bool(re.search(r"\b(?:muc|phan|section)?\s*\d{1,2}\.\d{1,2}(?:\.\d{1,2})?\b", norm))
        has_anaphora_ref = bool(
            mentions_subsec
            or re.search(
                r"^(?:the con|con|vay|the|cho vi du|vi du)\b",
                norm,
            )
            or re.search(
                r"\b(?:phan do|phan nay|cai do|thuat toan nay|phuong phap nay|ham nay|no|sach do|quyen do|cuon do|chuong do|chuong nay|muc do|muc nay|trong chuong|chuong\s+\d+|chapter\s+\d+)\b",
                norm,
            )
            or len(norm.split()) <= 7
        )
        is_book_followup = (
            inferred_sig not in other_domain_tools
            and has_anaphora_ref
            and (
                inferred_sig == "book_qa_tool"
                or mentions_subsec
                or bool(
                    re.search(
                        r"^(?:the con|con|vay|the|cho vi du|vi du|giai thich|chi tiet|uu nhuoc diem|uu diem|nhuoc diem|cong thuc|ung dung|ap dung|so sanh|phan nay|phan do|cai do|no)\b",
                        norm,
                    )
                )
                or bool(
                    re.search(
                        r"\b(?:phan do|phan nay|cai do|thuat toan nay|phuong phap nay|ham nay|code python|vi du code|uu nhuoc diem|uu diem|nhuoc diem|chuong\s+\d+|chapter\s+\d+|chuong do|chuong nay|muc do|muc nay|trong chuong|sach do|quyen do|cuon do|noi dung)\b",
                        norm,
                    )
                )
                or (len(norm.split()) <= 8 and "?" in query)
            )
        )
        if is_book_followup:
            tools_map = {t.tool_name: t for t in load_registered_tools()}
            book_tool = tools_map.get("book_qa_tool")
            if book_tool is not None:
                from app.sleep_engine import execute_in_sandbox

                from app.wake.extractors import extract_book_qa_params

                last_book_title = str(last_tool_turn.get("last_book_title") or "").strip()
                detected_bf = extract_book_qa_params(query).get("book_filter", "").strip()
                if detected_bf and (
                    not last_book_title
                    or strip_vietnamese_accents(detected_bf).lower() != strip_vietnamese_accents(last_book_title).lower()
                ):
                    return None

                last_book_topic = str(last_tool_turn.get("last_book_topic") or last_tool_turn.get("query") or "").strip()
                mentions_chapter = bool(re.search(r"\b(?:chuong|chapter)\s+\d{1,2}\b", norm))
                refs_prev_chapter = bool(re.search(r"\b(?:chuong do|chuong nay|muc do|muc nay|trong chuong)\b", norm))
                prev_chap_src = f"{last_book_topic} {' '.join(last_result.get('citations') or []) if isinstance(last_result, dict) else ''}"
                prev_chap_m = re.search(r"\b(?:chương|chuong|chapter)\s+(\d{1,2})\b", prev_chap_src, flags=re.IGNORECASE)

                needs_topic_context = (not mentions_chapter) and (not refs_prev_chapter) and (not mentions_subsec) and (
                    bool(
                        re.search(
                            r"\b(?:phan do|phan nay|cai do|thuat toan nay|phuong phap nay|ham nay|no|uu nhuoc diem|uu diem|nhuoc diem)\b",
                            norm,
                        )
                    )
                    or bool(
                        re.fullmatch(
                            r"(?:cho vi du|vi du|cong thuc|giai thich|chi tiet|ung dung)(?:\s+(?:code|python|tinh|la gi|the nao|ra sao))?",
                            norm,
                        )
                    )
                )
                cleaned_followup = re.sub(
                    r"^(?:thế\s+còn|the\s+con|thế|còn|vậy)\s+",
                    "",
                    query.strip(),
                    flags=re.IGNORECASE,
                ).strip()
                if (not mentions_chapter) and refs_prev_chapter and prev_chap_m:
                    chap_label = f"Chương {prev_chap_m.group(1)}"
                    if re.search(r"(?:chương|chuong|mục|muc)\s+(?:đó|này|do|nay)", cleaned_followup, flags=re.IGNORECASE):
                        effective_query = re.sub(
                            r"(?:chương|chuong|mục|muc)\s+(?:đó|này|do|nay)",
                            chap_label,
                            cleaned_followup,
                            flags=re.IGNORECASE,
                        )
                    else:
                        effective_query = f"{cleaned_followup} {chap_label}".strip()
                elif needs_topic_context and last_book_topic:
                    effective_query = f"{cleaned_followup} {last_book_topic}".strip()
                else:
                    effective_query = cleaned_followup or query.strip()

                if detected_bf:
                    active_book_filter = detected_bf
                elif has_anaphora_ref:
                    active_book_filter = last_book_title
                else:
                    active_book_filter = ""
                new_args = {"query": effective_query, "book_filter": active_book_filter}
                res = execute_in_sandbox(book_tool.python_code, book_tool.tool_name, new_args, timeout_sec=15.0)
                summary = res.get("summary", str(res)) if isinstance(res, dict) else str(res)
                reply = f"[Memory Follow-up: book_qa_tool] {summary}"
                latency_ms = max(1, int((time.perf_counter() - started) * 1000))
                _record_session_turn(device_name, query, "consolidated_tool", "book_qa_tool", new_args, res, reply)
                return AskResponse(
                    reply=reply,
                    mode="consolidated_tool",
                    tool_used="book_qa_tool",
                    steps_count=1,
                    latency_ms=latency_ms,
                )

    if re.match(r"^(?:the\s+|vay\s+)?(?:con|va)\b", norm) and last_tool in {"class_schedule_tool", "vn_calendar_tool"}:
        if re.search(
            r"\b(?:hom nay|hom qua|hom kia|ngay mai|ngay kia|ngay mot|thu\s*(?:2|3|4|5|6|7|hai|ba|tu|nam|sau|bay)|chu nhat|cn|tuan nay|tuan sau|tuan toi|tuan truoc)\b",
            norm,
        ):
            tools_map = {t.tool_name: t for t in load_registered_tools()}
            tool_obj = tools_map.get(last_tool)
            if tool_obj is not None:
                from app.sleep_engine import execute_in_sandbox

                new_args = extract_parameters_deterministic(last_tool, query, tool_obj.parameters_schema)
                res = execute_in_sandbox(tool_obj.python_code, tool_obj.tool_name, new_args)
                reply = _format_tool_output(tool_obj, res)
                latency_ms = max(1, int((time.perf_counter() - started) * 1000))
                _record_session_turn(device_name, query, "consolidated_tool", tool_obj.tool_name, new_args, res, reply)
                return AskResponse(
                    reply=reply,
                    mode="consolidated_tool",
                    tool_used=tool_obj.tool_name,
                    steps_count=1,
                    latency_ms=latency_ms,
                )

    return None
