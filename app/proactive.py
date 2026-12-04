"""
Proactive Daily Briefing & Notification Helpers (Stage C):
  - Aggregates today/tomorrow Vietnamese Solar + Lunar date, upcoming classes & Meet links
    from schedule.json, and pending academic reminders from Long-Term Memory SQLite.
  - Supports optional push notifications to Telegram Bot API when TELEGRAM_BOT_TOKEN &
    TELEGRAM_CHAT_ID are configured.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import httpx

from app.logging_utils import get_logger, log_event
from app.session_store import list_long_term_memories
from app.sleep_engine import execute_in_sandbox, load_schedule_data
from app.wake.config import strip_vietnamese_accents
from app.wake.router import find_matching_tool

_LOGGER = get_logger("proactive")


_VN_TZ = timezone(timedelta(hours=7))
_WEEKDAY_VN = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật"]


def _resolve_lunar_summary(ref_date_iso: str, day_offset: int) -> str:
    """Safely format Solar/Lunar date summary reusing consolidated vn_calendar_tool."""
    cal_tool = find_matching_tool("vn_calendar_tool")
    if cal_tool and cal_tool.security_verified:
        try:
            res = execute_in_sandbox(
                cal_tool.python_code,
                cal_tool.tool_name,
                {"day_offset": day_offset, "reference_date": ref_date_iso, "lunar_date_query": ""},
                timeout_sec=2.0,
            )
            if isinstance(res, dict) and res.get("summary"):
                return str(res["summary"])
        except Exception as exc:
            log_event(_LOGGER, logging.WARNING, "briefing_lunar_tool_fallback", ref_date=ref_date_iso, error=exc)
    dt = datetime.strptime(ref_date_iso, "%Y-%m-%d").date() + timedelta(days=day_offset)
    wd = _WEEKDAY_VN[dt.weekday()]
    return f"{wd}, ngày {dt.strftime('%d/%m/%Y')} Dương lịch"


def build_daily_briefing(target_date: Optional[str] = None) -> Dict[str, Any]:
    """
    Assemble a structured Vietnamese daily briefing for today & tomorrow:
      - Solar / Lunar calendar info
      - Today's and tomorrow's scheduled classes (with room / Google Meet link)
      - Academic / deadline reminders from Long-Term Memory SQLite
    """
    if target_date and target_date.strip():
        base_dt = datetime.strptime(target_date.strip()[:10], "%Y-%m-%d").date()
    else:
        base_dt = datetime.now(_VN_TZ).date()

    today_iso = base_dt.isoformat()
    tomorrow_iso = (base_dt + timedelta(days=1)).isoformat()

    lunar_summary = _resolve_lunar_summary(today_iso, 0)
    rows = load_schedule_data()
    today_classes = [r for r in rows if str(r.get("ngay_hoc") or "") == today_iso]
    tomorrow_classes = [r for r in rows if str(r.get("ngay_hoc") or "") == tomorrow_iso]

    memories = list_long_term_memories(limit=30)
    reminders: List[str] = []
    user_name = ""
    for m in memories:
        fkey = str(m.get("fact_key") or "")
        ftext = str(m.get("fact_text") or "").strip()
        if not ftext:
            continue
        if fkey == "user_name":
            user_name = ftext
            continue
        if m.get("category") == "profile" or fkey == "user_profile":
            continue
        norm_f = strip_vietnamese_accents(ftext)
        # Prioritize upcoming / exam / deadline notes first
        is_urgent = any(
            kw in norm_f
            for kw in ("thi", "kiem tra", "nop", "bao cao", "deadline", "bai tap", "lich", "hom nay", "ngay mai")
        )
        if is_urgent:
            reminders.insert(0, ftext)
        else:
            reminders.append(ftext)
    reminders = reminders[:6]

    def _fmt_classes(items: List[Dict[str, Any]], label: str) -> str:
        if not items:
            return f"• {label}: Không có tiết học nào."
        lines = [f"• {label} ({len(items)} buổi):"]
        for idx, c in enumerate(items, start=1):
            mon = c.get("mon_hoc", "Môn học")
            ca = c.get("thoi_gian") or f"Tiết {c.get('tiet', '')}"
            phong = c.get("phong_hoc", "")
            meet = c.get("meet_link", "")
            loc = f"Phòng {phong}" if phong else ""
            if meet:
                loc = f"{loc} | Meet: {meet}".strip(" |")
            lines.append(f"  {idx}) **{mon}** — {ca}" + (f" ({loc})" if loc else ""))
        return "\n".join(lines)

    header = f"☀️ **Điểm tin học tập ngày {base_dt.strftime('%d/%m/%Y')}**"
    if user_name:
        header += f" — {user_name}"

    parts = [
        header,
        f"📅 {lunar_summary}",
        _fmt_classes(today_classes, f"Hôm nay ({_WEEKDAY_VN[base_dt.weekday()]})"),
        _fmt_classes(tomorrow_classes, f"Ngày mai ({_WEEKDAY_VN[(base_dt + timedelta(days=1)).weekday()]})"),
    ]
    if reminders:
        parts.append("📌 **Ghi nhớ & Nhắc nhở sắp tới:**\n" + "\n".join(f"  • {r}" for r in reminders))

    return {
        "date_iso": today_iso,
        "tomorrow_iso": tomorrow_iso,
        "lunar_summary": lunar_summary,
        "today_classes": today_classes,
        "tomorrow_classes": tomorrow_classes,
        "reminders": reminders,
        "briefing_text": "\n\n".join(parts),
    }


def send_telegram_briefing(briefing_text: str) -> Dict[str, Any]:
    """Push briefing text via Telegram Bot API if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return {"sent": False, "reason": "missing_telegram_config"}

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(
                url,
                json={"chat_id": chat_id, "text": briefing_text[:4000]},
            )
        ok = resp.status_code == 200 and bool(resp.json().get("ok"))
        return {"sent": ok, "status_code": resp.status_code}
    except Exception as exc:
        return {"sent": False, "reason": str(exc)}
