"""
Pure-Python RFC 5545 (.ics) Calendar Importer for TOS Class Schedule (`schedule.json`).
Supports VEVENT extraction, line unfolding, UTC -> Asia/Ho_Chi_Minh conversion,
weekday/session inference, Google Meet URL extraction, and TOS_DATA_DIR isolation.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.security import safe_resolve_path

BASE_DIR = Path(__file__).resolve().parent.parent
VN_TZ = timezone(timedelta(hours=7))

_WEEKDAY_LABELS = {
    0: "Thứ 2",
    1: "Thứ 3",
    2: "Thứ 4",
    3: "Thứ 5",
    4: "Thứ 6",
    5: "Thứ 7",
    6: "Chủ nhật",
}


def _unfold_ics_lines(ics_text: str) -> List[str]:
    """Unfold RFC 5545 folded lines (CRLF/LF followed by a single space or tab)."""
    normalized = str(ics_text or "").replace("\r\n", "\n").replace("\r", "\n")
    unfolded = re.sub(r"\n[ \t]", "", normalized)
    return [ln.strip() for ln in unfolded.splitlines() if ln.strip()]


def _unescape_ics_value(val: str) -> str:
    return (
        val.replace("\\n", "\n")
        .replace("\\,", ",")
        .replace("\\;", ";")
        .replace("\\\\", "\\")
        .strip()
    )


def _parse_ics_datetime(raw: str) -> Optional[datetime]:
    """Parse DTSTART/DTEND values like 20261125T063000Z, 20261125T133000, or 20261125."""
    s = raw.strip()
    if re.fullmatch(r"\d{8}T\d{6}Z", s):
        dt = datetime.strptime(s, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        return dt.astimezone(VN_TZ)
    if re.fullmatch(r"\d{8}T\d{6}", s):
        return datetime.strptime(s, "%Y%m%dT%H%M%S").replace(tzinfo=VN_TZ)
    if re.fullmatch(r"\d{8}", s):
        return datetime.strptime(s, "%Y%m%d").replace(hour=7, minute=0, tzinfo=VN_TZ)
    return None


def _infer_session_slot(dt_start: datetime, dt_end: Optional[datetime]) -> tuple[str, str]:
    hour = dt_start.hour
    if hour < 12:
        tiet = "1,2,3,4,5" if (dt_end and (dt_end - dt_start).total_seconds() >= 10800) else "1,2,3"
        return tiet, f"Ca sáng ({dt_start.strftime('%H:%M')})"
    if hour < 18:
        tiet = "6,7,8,9,10" if (dt_end and (dt_end - dt_start).total_seconds() >= 10800) else "6,7,8"
        return tiet, f"Ca chiều ({dt_start.strftime('%H:%M')})"
    return "11,12,13", f"Ca tối ({dt_start.strftime('%H:%M')})"


def _parse_rrule(rrule_raw: str) -> Dict[str, str]:
    """Parse an RFC 5545 RRULE string (e.g. 'FREQ=WEEKLY;INTERVAL=1;COUNT=8') into uppercase key/value pairs."""
    props: Dict[str, str] = {}
    cleaned = str(rrule_raw or "").strip()
    if cleaned.upper().startswith("RRULE:"):
        cleaned = cleaned[6:]
    for part in cleaned.split(";"):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k_u = k.strip().upper()
        v_u = v.strip().upper()
        if k_u and v_u:
            props[k_u] = v_u
    return props


_BYDAY_TO_WEEKDAY = {"MO": 0, "TU": 1, "WE": 2, "TH": 3, "FR": 4, "SA": 5, "SU": 6}


def _parse_exdate_dates(exdate_values: List[str]) -> set[str]:
    """Collect YYYY-MM-DD strings from VEVENT EXDATE entries."""
    excluded: set[str] = set()
    for raw in exdate_values:
        for item in str(raw or "").split(","):
            dt = _parse_ics_datetime(item.strip())
            if dt is not None:
                excluded.add(dt.date().isoformat())
    return excluded


def _expand_rrule_datetimes(
    dt_start: datetime,
    rrule_raw: str,
    exdate_dates: Optional[set[str]] = None,
    max_occurrences: int = 104,
) -> List[datetime]:
    """Expand weekly or daily RRULE occurrences starting at dt_start (respecting COUNT, UNTIL, BYDAY, EXDATE)."""
    props = _parse_rrule(rrule_raw)
    freq = props.get("FREQ", "")
    if freq not in {"WEEKLY", "DAILY"}:
        return [] if (exdate_dates and dt_start.date().isoformat() in exdate_dates) else [dt_start]

    try:
        interval = max(1, int(props.get("INTERVAL", "1")))
    except ValueError:
        interval = 1

    until_dt: Optional[datetime] = None
    if "UNTIL" in props:
        until_dt = _parse_ics_datetime(props["UNTIL"])
        if until_dt is not None and re.fullmatch(r"\d{8}", props["UNTIL"]):
            until_dt = until_dt.replace(hour=23, minute=59, second=59)

    if "COUNT" in props:
        try:
            target_count = max(1, min(max_occurrences, int(props["COUNT"])))
        except ValueError:
            target_count = 15
    elif until_dt is not None:
        target_count = max_occurrences
    else:
        target_count = 15

    excluded = exdate_dates or set()
    results: List[datetime] = []
    seen_iso: set[str] = set()

    if freq == "DAILY":
        for step in range(max_occurrences * 2):
            cand = dt_start + timedelta(days=step * interval)
            if until_dt is not None and cand > until_dt:
                break
            iso_d = cand.date().isoformat()
            if iso_d not in excluded and iso_d not in seen_iso:
                seen_iso.add(iso_d)
                results.append(cand)
            if len(results) >= target_count:
                break
        return results

    # FREQ == "WEEKLY"
    byday_tokens = [tok.strip() for tok in props.get("BYDAY", "").split(",") if tok.strip()]
    weekdays = sorted({
        _BYDAY_TO_WEEKDAY[tok[-2:]]
        for tok in byday_tokens
        if len(tok) >= 2 and tok[-2:] in _BYDAY_TO_WEEKDAY
    })
    if not weekdays:
        weekdays = [dt_start.weekday()]

    week0_monday = dt_start.date() - timedelta(days=dt_start.weekday())
    generated_slots = 0
    for week_step in range(max_occurrences + 1):
        week_monday = week0_monday + timedelta(days=week_step * 7 * interval)
        if until_dt is not None and week_monday > until_dt.date():
            break
        for wd in weekdays:
            cand_date = week_monday + timedelta(days=wd)
            cand_dt = dt_start.replace(year=cand_date.year, month=cand_date.month, day=cand_date.day)
            if cand_dt < dt_start:
                continue
            if until_dt is not None and cand_dt > until_dt:
                return results
            generated_slots += 1
            iso_d = cand_dt.date().isoformat()
            if iso_d not in excluded and iso_d not in seen_iso:
                seen_iso.add(iso_d)
                results.append(cand_dt)
            if generated_slots >= target_count or len(results) >= target_count:
                return results
    return results


def parse_ics_events(ics_text: str) -> List[Dict[str, Any]]:
    """Parse VEVENT entries (including recurring RRULE weekly/daily events) into TOS `schedule.json` rows."""
    lines = _unfold_ics_lines(ics_text)
    events: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None

    for ln in lines:
        up = ln.upper()
        if up == "BEGIN:VEVENT":
            cur = {"_EXDATES": []}
            continue
        if up == "END:VEVENT":
            if cur is not None:
                events.append(cur)
                cur = None
            continue
        if cur is None or ":" not in ln:
            continue
        key_part, val_part = ln.split(":", 1)
        base_key = key_part.split(";", 1)[0].strip().upper()
        val_clean = _unescape_ics_value(val_part)
        if base_key == "EXDATE":
            cur["_EXDATES"].append(val_clean)
        else:
            cur[base_key] = val_clean

    rows: List[Dict[str, Any]] = []
    for ev in events:
        dt_start = _parse_ics_datetime(ev.get("DTSTART", ""))
        if dt_start is None:
            continue
        dt_end = _parse_ics_datetime(ev.get("DTEND", "")) if ev.get("DTEND") else None
        duration = (dt_end - dt_start) if dt_end is not None else None

        summary = ev.get("SUMMARY", "").strip() or f"Buổi học #{len(rows) + 1}"
        location = ev.get("LOCATION", "").strip()
        description = ev.get("DESCRIPTION", "").strip()

        combined = f"{location}\n{description}"
        meet_m = re.search(r"https://meet\.google\.com/[A-Za-z0-9\-/]+", combined, flags=re.IGNORECASE)
        meet_link = meet_m.group(0) if meet_m else ""

        teacher = ""
        gv_m = re.search(r"(?:GV|Giảng viên|Lecturer)\s*[:\-]\s*([^\n;|]+)", description, flags=re.IGNORECASE)
        if gv_m:
            teacher = gv_m.group(1).strip()

        exdates = _parse_exdate_dates(ev.get("_EXDATES", []))
        rrule_raw = ev.get("RRULE", "").strip()
        if rrule_raw:
            occurrences = _expand_rrule_datetimes(dt_start, rrule_raw, exdate_dates=exdates)
        else:
            occurrences = [] if dt_start.date().isoformat() in exdates else [dt_start]

        for occ_start in occurrences:
            occ_end = (occ_start + duration) if duration is not None else None
            ngay_iso = occ_start.strftime("%Y-%m-%d")
            ngay_vn = occ_start.strftime("%d/%m/%Y")
            thu = _WEEKDAY_LABELS[occ_start.weekday()]
            tiet, thoi_gian = _infer_session_slot(occ_start, occ_end)
            hinh_thuc = "Học Online (Google Meet)" if meet_link else "Học trực tiếp"
            phong = location or (meet_link if meet_link else "Chưa rõ phòng")
            if meet_link and meet_link not in phong:
                phong = f"{phong} {meet_link}".strip()

            rows.append(
                {
                    "stt": len(rows) + 1,
                    "tuan": int(occ_start.isocalendar().week),
                    "ngay_hoc": ngay_iso,
                    "ngay_hoc_vn": ngay_vn,
                    "thu": thu,
                    "tiet": tiet,
                    "thoi_gian": thoi_gian,
                    "mon_hoc": summary,
                    "lop_hoc_phan": "ICS Imported",
                    "so_tc": 3,
                    "phong_hoc": phong,
                    "meet_link": meet_link,
                    "hinh_thuc": hinh_thuc,
                    "giang_vien": teacher or "Đang cập nhật",
                    "ghi_chu": f"{ngay_vn} - {hinh_thuc}" + (f" | Link: {meet_link}" if meet_link else ""),
                }
            )
    return rows


def import_ics_to_schedule(ics_text: str, merge: bool = True) -> Dict[str, Any]:
    """Import `.ics` VEVENT rows into active TOS data directory's `schedule.json`."""
    from app.sleep.sandbox import invalidate_schedule_cache

    new_rows = parse_ics_events(ics_text)
    if not new_rows:
        raise ValueError("No valid VEVENT entries with parseable DTSTART found in .ics payload.")

    data_dir = Path(os.getenv("TOS_DATA_DIR", str(BASE_DIR / "data")))
    data_dir.mkdir(parents=True, exist_ok=True)
    sched_path = safe_resolve_path(data_dir, "schedule.json")

    existing: List[Dict[str, Any]] = []
    if merge and sched_path.exists():
        try:
            loaded = json.loads(sched_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing = [dict(x) for x in loaded if isinstance(x, dict)]
        except Exception:
            existing = []

    seen = {
        (str(r.get("ngay_hoc", "")), str(r.get("mon_hoc", "")), str(r.get("tiet", "")))
        for r in existing
    }
    added = 0
    combined = list(existing)
    for row in new_rows:
        sig = (row["ngay_hoc"], row["mon_hoc"], row["tiet"])
        if sig in seen:
            continue
        seen.add(sig)
        added += 1
        combined.append(row)

    for i, row in enumerate(combined, start=1):
        row["stt"] = i

    sched_path.write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
    invalidate_schedule_cache()

    return {
        "imported_events": len(new_rows),
        "newly_added": added,
        "total_schedule_rows": len(combined),
        "schedule_path": str(sched_path),
    }
