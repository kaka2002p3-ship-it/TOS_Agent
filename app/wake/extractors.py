"""
Deterministic parameter extractors for all 19 ConsolidatedTools, tool output formatters,
dynamic class schedule keyword cache, and deterministic ReAct solver.
"""

import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Tuple

from app.schemas import ConsolidatedTool, ReActStep
from app.wake.config import (
    _VN_DOMAIN_HINT_TOKENS,
    expand_vietnamese_synonyms,
    get_ollama_config,
    strip_vietnamese_accents,
)


def _parse_number_token(token: str) -> float:
    """Parse Vietnamese formatted numbers (e.g. 1.000.000 or 1,75 or 1.7)."""
    cleaned = token.strip()
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", cleaned):
        return float(cleaned.replace(".", ""))
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+", cleaned):
        return float(cleaned.replace(",", ""))
    if "," in cleaned and "." not in cleaned:
        return float(cleaned.replace(",", "."))
    return float(cleaned)


_UNQUOTED_COMMAND_PREFIX_PATTERNS = (
    re.compile(
        r"^(?:(?:hay|giup\s+toi|vui\s+long)\s+)?"
        r"(?:tao|chuan\s+hoa|chuyen(?:\s+doi)?|sinh)\s+"
        r"(?:duong\s+dan\s+)?(?:url\s+)?slug(?:\s+url)?\s+"
        r"(?:(?:cho|cua|tu)\s+)?"
        r"(?:(?:tieu\s+de|chuoi|bai\s+viet|van\s+ban|ten|cau)\s+)?"
        r"(?:la\s+)?"
    ),
    re.compile(
        r"^(?:(?:hay|giup\s+toi|vui\s+long)\s+)?"
        r"(?:dem\s+(?:so\s+)?(?:tu(?:\s+va\s+ky\s+tu)?|ky\s+tu)|thong\s+ke\s+(?:so\s+tu|do\s+dai))\s+"
        r"(?:(?:trong|cua|cho)\s+)?"
        r"(?:(?:cau|doan(?:\s+van)?|van\s+ban|chuoi|text)\s+)?"
        r"(?:sau\s+)?"
    ),
)


def _extract_quoted_or_tail_text(query: str) -> str:
    """Extract text inside quotes if present, else text after colon or command prefix."""
    double_quote_match = re.search(r'["“]([^"”]+)["”]', query)
    if double_quote_match:
        return double_quote_match.group(1).strip()
    single_quote_match = re.search(r"(?:^|[\s:(])'([^']+)'(?=\s|$|[.,!?;)])", query)
    if single_quote_match:
        return single_quote_match.group(1).strip()
    if ":" in query:
        tail = query.split(":", 1)[1].strip()
        if tail:
            return tail

    raw = query.strip()
    norm_chars: List[str] = []
    idx_map: List[int] = []
    for idx, ch in enumerate(raw):
        for mapped_ch in strip_vietnamese_accents(ch):
            norm_chars.append(mapped_ch)
            idx_map.append(idx)
    norm = "".join(norm_chars)

    for pattern in _UNQUOTED_COMMAND_PREFIX_PATTERNS:
        m = pattern.match(norm)
        if m and m.end() < len(idx_map):
            candidate = raw[idx_map[m.end()]:].strip(" \t\r\n-–—")
            if candidate:
                return candidate
    return raw


def extract_vat_discount_params(query: str) -> Dict[str, float]:
    norm = strip_vietnamese_accents(query)
    discount_pct, vat_pct = 0.0, 0.0

    discount_match = re.search(r"(?:giam\s*gia|giam|chiet\s*khau|ck)\s*(\d+(?:[.,]\d+)?)\s*%", norm)
    if discount_match:
        discount_pct = _parse_number_token(discount_match.group(1))

    vat_match = re.search(r"(?:vat|thue(?:\s*vat)?)\s*(\d+(?:[.,]\d+)?)\s*%", norm)
    if vat_match:
        vat_pct = _parse_number_token(vat_match.group(1))

    all_pcts = [_parse_number_token(m) for m in re.findall(r"(\d+(?:[.,]\d+)?)\s*%", norm)]
    if discount_pct == 0.0 and len(all_pcts) >= 1 and not vat_match:
        discount_pct = all_pcts[0]
    if vat_pct == 0.0 and len(all_pcts) >= 2 and not vat_match:
        vat_pct = all_pcts[1]
    elif vat_pct == 0.0 and len(all_pcts) == 1 and not discount_match and "vat" in norm:
        vat_pct = all_pcts[0]

    without_pct = re.sub(r"\d+(?:[.,]\d+)?\s*%", " ", norm)
    num_tokens = re.findall(r"\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?", without_pct)
    parsed_nums = [_parse_number_token(t) for t in num_tokens]
    amount = max(parsed_nums) if parsed_nums else 0.0
    if "trieu" in norm and amount < 10_000:
        amount *= 1_000_000

    return {"amount": float(amount), "discount_pct": float(discount_pct), "vat_pct": float(vat_pct)}


def extract_savings_params(query: str) -> Dict[str, Any]:
    norm = strip_vietnamese_accents(query)
    pct_match = re.search(r"(\d+(?:[.,]\d+)?)\s*%", norm)
    annual_rate_pct = _parse_number_token(pct_match.group(1)) if pct_match else 6.0

    months_match = re.search(r"(\d+(?:[.,]\d+)?)\s*thang", norm)
    years_match = re.search(r"(\d+(?:[.,]\d+)?)\s*nam", norm)
    if months_match:
        months = int(round(_parse_number_token(months_match.group(1))))
    elif years_match:
        months = int(round(_parse_number_token(years_match.group(1)) * 12))
    else:
        months = 12

    without_pct = re.sub(r"\d+(?:[.,]\d+)?\s*%", " ", norm)
    without_time = re.sub(r"\d+(?:[.,]\d+)?\s*(?:thang|nam)", " ", without_pct)
    num_tokens = re.findall(r"\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?", without_time)
    parsed_nums = [_parse_number_token(t) for t in num_tokens]
    principal = max(parsed_nums) if parsed_nums else 0.0
    if "trieu" in norm and principal < 10_000:
        principal *= 1_000_000

    return {"principal": float(principal), "annual_rate_pct": float(annual_rate_pct), "months": int(months)}


def extract_bmi_params(query: str) -> Dict[str, float]:
    norm = strip_vietnamese_accents(query)
    weight_match = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:kg|ky|can)", norm)
    height_shorthand_match = re.search(r"\b(\d)\s*m\s*(\d{2})\b", norm)
    height_m_match = re.search(r"(\d+(?:[.,]\d+)?)\s*m(?!m)\b", norm)
    height_cm_match = re.search(r"(\d+(?:[.,]\d+)?)\s*cm\b", norm)

    weight_kg = _parse_number_token(weight_match.group(1)) if weight_match else 60.0
    if height_shorthand_match:
        height_m = int(height_shorthand_match.group(1)) + int(height_shorthand_match.group(2)) / 100.0
    elif height_cm_match:
        height_m = _parse_number_token(height_cm_match.group(1)) / 100.0
    elif height_m_match:
        height_m = _parse_number_token(height_m_match.group(1))
    else:
        height_m = 1.70
    return {"weight_kg": float(weight_kg), "height_m": float(height_m)}


def extract_electricity_params(query: str) -> Dict[str, float]:
    norm = strip_vietnamese_accents(query)
    kwh_match = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:kwh|so\s*dien|chu\s*dien)", norm)
    if kwh_match:
        kwh = _parse_number_token(kwh_match.group(1))
    else:
        tokens = re.findall(r"\d+(?:[.,]\d+)?", norm)
        kwh = _parse_number_token(tokens[0]) if tokens else 0.0
    return {"kwh": float(kwh)}


def extract_currency_params(query: str) -> Dict[str, float]:
    norm = strip_vietnamese_accents(query)
    rate_match = re.search(r"(?:ty\s*gia|rate)\s*[:=]?\s*(\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)", norm)
    amount_match = re.search(r"(\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)\s*(?:usd|eur|jpy|do|euro|yen)", norm)

    default_rate = 27500.0 if ("eur" in norm or "euro" in norm) else 170.0 if ("jpy" in norm or "yen" in norm) else 25400.0
    rate = _parse_number_token(rate_match.group(1)) if rate_match else default_rate
    if amount_match:
        amount = _parse_number_token(amount_match.group(1))
    else:
        tokens = re.findall(r"\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?", norm)
        amount = _parse_number_token(tokens[0]) if tokens else 0.0
    return {"amount": float(amount), "rate": float(rate)}


def extract_numbers_list_params(query: str) -> Dict[str, List[float]]:
    norm = strip_vietnamese_accents(query)
    tokens = re.findall(r"\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?", norm)
    return {"numbers": [_parse_number_token(t) for t in tokens]}


def extract_pit_params(query: str) -> Dict[str, Any]:
    norm = strip_vietnamese_accents(query)
    dep_match = re.search(r"(\d+)\s*(?:nguoi\s*phu\s*thuoc|phu\s*thuoc)", norm)
    dependents = int(dep_match.group(1)) if dep_match else 0

    without_dep = re.sub(r"\d+\s*(?:nguoi\s*phu\s*thuoc|phu\s*thuoc)", " ", norm)
    tokens = re.findall(r"\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?", without_dep)
    nums = [_parse_number_token(t) for t in tokens]
    gross_income = max(nums) if nums else 20000000.0
    if "trieu" in norm and gross_income < 10_000:
        gross_income *= 1_000_000
    return {"gross_income": float(gross_income), "dependents": dependents}


def extract_compound_interest_params(query: str) -> Dict[str, Any]:
    norm = strip_vietnamese_accents(query)
    pct_match = re.search(r"(\d+(?:[.,]\d+)?)\s*%", norm)
    annual_rate_pct = _parse_number_token(pct_match.group(1)) if pct_match else 8.0
    years_match = re.search(r"(\d+(?:[.,]\d+)?)\s*nam", norm)
    years = int(round(_parse_number_token(years_match.group(1)))) if years_match else 5

    without_pct = re.sub(r"\d+(?:[.,]\d+)?\s*%", " ", norm)
    without_yrs = re.sub(r"\d+(?:[.,]\d+)?\s*nam", " ", without_pct)
    tokens = re.findall(r"\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?", without_yrs)
    nums = [_parse_number_token(t) for t in tokens]
    principal = max(nums) if nums else 0.0
    if "trieu" in norm and principal < 10_000:
        principal *= 1_000_000
    return {"principal": float(principal), "annual_rate_pct": float(annual_rate_pct), "years": years}


def extract_installment_loan_params(query: str) -> Dict[str, Any]:
    norm = strip_vietnamese_accents(query)
    pct_match = re.search(r"(\d+(?:[.,]\d+)?)\s*%", norm)
    annual_rate_pct = _parse_number_token(pct_match.group(1)) if pct_match else 10.0
    months_match = re.search(r"(\d+(?:[.,]\d+)?)\s*thang", norm)
    years_match = re.search(r"(\d+(?:[.,]\d+)?)\s*nam", norm)
    if months_match:
        months = int(round(_parse_number_token(months_match.group(1))))
    elif years_match:
        months = int(round(_parse_number_token(years_match.group(1)) * 12))
    else:
        months = 12

    without_pct = re.sub(r"\d+(?:[.,]\d+)?\s*%", " ", norm)
    without_time = re.sub(r"\d+(?:[.,]\d+)?\s*(?:thang|nam)", " ", without_pct)
    tokens = re.findall(r"\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?", without_time)
    nums = [_parse_number_token(t) for t in tokens]
    loan_amount = max(nums) if nums else 0.0
    if "trieu" in norm and loan_amount < 10_000:
        loan_amount *= 1_000_000
    return {"loan_amount": float(loan_amount), "annual_rate_pct": float(annual_rate_pct), "months": months}


def extract_date_diff_params(query: str) -> Dict[str, str]:
    iso_dates = re.findall(r"\d{4}-\d{2}-\d{2}", query)
    if len(iso_dates) >= 2:
        return {"start_date": iso_dates[0], "end_date": iso_dates[1]}

    dmy_dates = re.findall(r"(\d{1,2})/(\d{1,2})/(\d{4})", query)
    if len(dmy_dates) >= 2:
        d1 = f"{dmy_dates[0][2]}-{int(dmy_dates[0][1]):02d}-{int(dmy_dates[0][0]):02d}"
        d2 = f"{dmy_dates[1][2]}-{int(dmy_dates[1][1]):02d}-{int(dmy_dates[1][0]):02d}"
        return {"start_date": d1, "end_date": d2}

    return {"start_date": "2026-01-01", "end_date": "2026-01-31"}


def extract_temperature_params(query: str) -> Dict[str, float]:
    norm = strip_vietnamese_accents(query)
    match = re.search(r"(-?\d+(?:[.,]\d+)?)\s*(?:do\s*c|c\b|celsius)", norm)
    if match:
        celsius = _parse_number_token(match.group(1))
    else:
        tokens = re.findall(r"-?\d+(?:[.,]\d+)?", norm)
        celsius = _parse_number_token(tokens[0]) if tokens else 25.0
    return {"celsius": float(celsius)}


def extract_shipping_params(query: str) -> Dict[str, float]:
    norm = strip_vietnamese_accents(query)
    w_match = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:kg|ky)", norm)
    d_match = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:km|cay\s*so)", norm)
    w = _parse_number_token(w_match.group(1)) if w_match else 1.0
    d = _parse_number_token(d_match.group(1)) if d_match else 5.0
    return {"weight_kg": float(w), "distance_km": float(d)}


def extract_water_params(query: str) -> Dict[str, float]:
    norm = strip_vietnamese_accents(query)
    m_match = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:m3|khoi)", norm)
    if m_match:
        m3 = _parse_number_token(m_match.group(1))
    else:
        tokens = re.findall(r"\d+(?:[.,]\d+)?", norm)
        m3 = _parse_number_token(tokens[0]) if tokens else 0.0
    return {"cubic_meters": float(m3)}


def _extract_relative_day_offset(norm: str) -> int:
    if re.search(r"\bhom kia\b", norm):
        return -2
    if re.search(r"\bhom qua\b", norm):
        return -1
    if re.search(r"\b(?:ngay kia|ngay mot)\b", norm):
        return 2
    if re.search(r"\b(?:ngay mai|sang mai|chieu mai|toi mai|mai)\b", norm) and not re.search(r"\bhom nay\b", norm):
        return 1
    plus_match = re.search(r"(\d+)\s*ngay\s*(?:nua|toi|sau)", norm)
    if plus_match:
        return int(plus_match.group(1))
    minus_match = re.search(r"(\d+)\s*ngay\s*truoc", norm)
    if minus_match:
        return -int(minus_match.group(1))
    return 0


_SUBJECT_FILTER_KEYWORDS: List[Tuple[str, str]] = [
    ("lich su dang cong san viet nam", "Lịch sử Đảng"),
    ("lich su dang", "Lịch sử Đảng"),
    ("chu nghia xa hoi khoa hoc", "Chủ nghĩa xã hội"),
    ("chu nghia xa hoi", "Chủ nghĩa xã hội"),
    ("trien khai va quan tri he thong phan mem", "Triển khai và quản trị"),
    ("trien khai he thong", "Triển khai và quản trị"),
    ("khoa hoc du lieu", "Lập trình cho khoa học dữ liệu"),
    ("tien xu ly du lieu", "Thu thập và tiền xử lý dữ liệu"),
    ("thu thap du lieu", "Thu thập và tiền xử lý dữ liệu"),
]

_TEACHER_FILTER_KEYWORDS: List[Tuple[str, str]] = [
    ("co quy", "Dương Thị Quy"),
]

_DYNAMIC_SCHEDULE_KW_CACHE: Dict[str, Any] = {"key": None, "subjects": [], "teachers": []}


def get_schedule_filter_keywords() -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """
    Dynamically extract (normalized_keyword, canonical_label) pairs from data/schedule.json
    so adding/changing semester subjects or teachers updates filters and memory collision guards automatically.
    """
    from app.sleep_engine import _SCHEDULE_CACHE, load_schedule_data

    rows = load_schedule_data()
    cache_key = _SCHEDULE_CACHE.get("key")
    if _DYNAMIC_SCHEDULE_KW_CACHE["key"] == cache_key and (
        _DYNAMIC_SCHEDULE_KW_CACHE["subjects"] or _DYNAMIC_SCHEDULE_KW_CACHE["teachers"]
    ):
        return _DYNAMIC_SCHEDULE_KW_CACHE["subjects"], _DYNAMIC_SCHEDULE_KW_CACHE["teachers"]

    subj_list: List[Tuple[str, str]] = list(_SUBJECT_FILTER_KEYWORDS)
    seen_subj = {k for k, _ in subj_list}
    teacher_list: List[Tuple[str, str]] = list(_TEACHER_FILTER_KEYWORDS)
    seen_teacher = {k for k, _ in teacher_list}

    for row in rows:
        raw_subj = str(row.get("mon_hoc") or "").strip()
        clean_subj = re.sub(r"\s*\(.*$", "", raw_subj).strip()
        if clean_subj:
            norm_s = strip_vietnamese_accents(clean_subj)
            if len(norm_s) >= 4 and norm_s not in seen_subj:
                seen_subj.add(norm_s)
                subj_list.append((norm_s, clean_subj))

        raw_teacher = str(row.get("giang_vien") or "").strip()
        if raw_teacher:
            norm_t = strip_vietnamese_accents(raw_teacher)
            if len(norm_t) >= 4 and norm_t not in seen_teacher:
                seen_teacher.add(norm_t)
                teacher_list.append((norm_t, raw_teacher))
            t_parts = norm_t.split()
            if len(t_parts) >= 2:
                short_two = " ".join(t_parts[-2:])
                if len(short_two) >= 4 and short_two not in seen_teacher:
                    seen_teacher.add(short_two)
                    teacher_list.append((short_two, raw_teacher))
                last_name = t_parts[-1]
                for prefix in ("thay", "co", "gv", "giang vien"):
                    alias = f"{prefix} {last_name}"
                    if alias not in seen_teacher and alias != "co quy":
                        seen_teacher.add(alias)
                        teacher_list.append((alias, raw_teacher))

    subj_list.sort(key=lambda x: len(x[0]), reverse=True)
    teacher_list.sort(key=lambda x: len(x[0]), reverse=True)
    _DYNAMIC_SCHEDULE_KW_CACHE["key"] = cache_key
    _DYNAMIC_SCHEDULE_KW_CACHE["subjects"] = subj_list
    _DYNAMIC_SCHEDULE_KW_CACHE["teachers"] = teacher_list
    return subj_list, teacher_list


def extract_vn_calendar_params(query: str) -> Dict[str, Any]:
    norm = expand_vietnamese_synonyms(strip_vietnamese_accents(query))
    now_vn = datetime.now(timezone(timedelta(hours=7)))
    lunar_date_query = ""

    yr_match = re.search(r"\b(20\d{2}|19\d{2})\b", norm)
    target_year = int(yr_match.group(1)) if yr_match else now_vn.year

    if re.search(r"\b(?:tet am lich|tet nguyen dan|mung 1 tet|mong 1 tet)\b", norm):
        if not yr_match and now_vn.month >= 3:
            target_year = now_vn.year + 1
        lunar_date_query = f"01/01/{target_year:04d}"
    else:
        ram_match = re.search(r"\bram\s*(?:thang\s*)?(\d{1,2})\b", norm)
        if ram_match:
            m = int(ram_match.group(1))
            lunar_date_query = f"15/{m:02d}/{target_year:04d}"
        else:
            dm_lunar = re.search(
                r"\b(?:mung|mong|ngay)\s*(\d{1,2})\s*(?:thang|/)\s*(\d{1,2})(?:\s*/\s*(\d{4}))?",
                norm,
            )
            has_lunar_cue = bool(re.search(r"\b(?:am lich|am|nhuan)\b", norm)) or "mung" in norm or "mong" in norm
            if dm_lunar and has_lunar_cue:
                d, m = int(dm_lunar.group(1)), int(dm_lunar.group(2))
                y = int(dm_lunar.group(3)) if dm_lunar.group(3) else target_year
                lunar_date_query = f"{d:02d}/{m:02d}/{y:04d}"
            elif has_lunar_cue:
                slash_dm = re.search(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\s*(?:am|am lich)\b", norm)
                if slash_dm:
                    d, m = int(slash_dm.group(1)), int(slash_dm.group(2))
                    y = int(slash_dm.group(3)) if slash_dm.group(3) else target_year
                    lunar_date_query = f"{d:02d}/{m:02d}/{y:04d}"

    if lunar_date_query:
        return {"day_offset": 0, "reference_date": "", "lunar_date_query": lunar_date_query}

    day_offset = _extract_relative_day_offset(norm)
    iso_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", query)
    if iso_match:
        ref_date = iso_match.group(1)
    else:
        dmy_match = re.search(r"\b(\d{1,2}/\d{1,2}/\d{4})\b", query)
        ref_date = dmy_match.group(1) if dmy_match else ""
    return {"day_offset": int(day_offset), "reference_date": ref_date, "lunar_date_query": ""}


def extract_class_schedule_params(query: str) -> Dict[str, Any]:
    norm = expand_vietnamese_synonyms(strip_vietnamese_accents(query))
    target_date = ""
    iso_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", query)
    if iso_match:
        target_date = iso_match.group(1)
    else:
        dmy_match = re.search(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", query)
        if dmy_match:
            d, m, y = int(dmy_match.group(1)), int(dmy_match.group(2)), int(dmy_match.group(3))
            target_date = f"{y:04d}-{m:02d}-{d:02d}"
        else:
            dm_match = re.search(r"\bngay\s*(\d{1,2})/(\d{1,2})\b", norm)
            if dm_match:
                d, m = int(dm_match.group(1)), int(dm_match.group(2))
                now_vn = datetime.now(timezone(timedelta(hours=7)))
                y = now_vn.year + (1 if m < 3 and now_vn.month >= 10 else 0)
                target_date = f"{y:04d}-{m:02d}-{d:02d}"

    subj_kws, teacher_kws = get_schedule_filter_keywords()
    subject_filter = ""
    for kw, canonical_subj in subj_kws:
        if kw in norm and re.search(rf"\b{re.escape(kw)}\b", norm):
            subject_filter = canonical_subj
            break

    teacher_filter = ""
    for kw, canonical_teacher in teacher_kws:
        if kw in norm and re.search(rf"\b{re.escape(kw)}\b", norm):
            teacher_filter = canonical_teacher
            break

    mode_filter = ""
    asks_choice = ("online" in norm and "offline" in norm) or "hay truc tiep" in norm
    if not asks_choice:
        if re.search(r"\b(?:online|truc tuyen|google meet|link meet)\b", norm) or (
            "meet" in norm and not re.search(r"\bco meet\b", norm)
        ):
            mode_filter = "online"
        elif re.search(r"\b(?:hoc truc tiep|offline)\b", norm):
            mode_filter = "offline"

    weekday_patterns = [
        (r"\b(?:thu\s*2|thu\s*hai)\b", "Thứ 2"),
        (r"\b(?:thu\s*3|thu\s*ba)\b", "Thứ 3"),
        (r"\b(?:thu\s*4|thu\s*tu)\b", "Thứ 4"),
        (r"\b(?:thu\s*5|thu\s*nam)\b", "Thứ 5"),
        (r"\b(?:thu\s*6|thu\s*sau)\b", "Thứ 6"),
        (r"\b(?:thu\s*7|thu\s*bay)\b", "Thứ 7"),
        (r"\b(?:chu nhat|cn)\b", "Chủ nhật"),
    ]
    target_day = "auto"
    for pat, label in weekday_patterns:
        if re.search(pat, norm):
            target_day = label
            break

    week_shift = 0
    if re.search(r"\b(?:tuan sau|tuan toi)\b", norm):
        week_shift = 7
    elif re.search(r"\btuan truoc\b", norm):
        week_shift = -7

    has_relative_day = bool(re.search(r"\b(?:hom nay|hom qua|hom kia|ngay mai|ngay kia|ngay mot)\b", norm))

    if target_date:
        day_offset = 0
    elif target_day != "auto":
        day_offset = week_shift
    else:
        m_wk = re.search(r"\btuan\s*(\d{1,2})\b", norm)
        if m_wk:
            target_day = f"week_{int(m_wk.group(1))}"
            day_offset = 0
        elif re.search(r"\b(?:tuan nay|trong tuan|ca tuan|tuan sau|tuan toi|tuan truoc|tuan)\b", norm):
            target_day = "week"
            day_offset = week_shift
        elif (subject_filter or teacher_filter or mode_filter) and not has_relative_day:
            target_day = "all"
            day_offset = 0
        else:
            day_offset = _extract_relative_day_offset(norm)

    return {
        "target_day": target_day,
        "day_offset": int(day_offset),
        "target_date": target_date,
        "subject_filter": subject_filter,
        "teacher_filter": teacher_filter,
        "mode_filter": mode_filter,
    }


def extract_book_qa_params(query: str) -> Dict[str, Any]:
    from app.book_rag import detect_book_filter_from_query

    book_filter = detect_book_filter_from_query(query)
    if not book_filter:
        quote_match = re.search(
            r"\b(?:file|(?:cuon|quyen|bo)\s+(?:sach|giao trinh|tai lieu)|sach|giao trinh|gt|tai lieu)\s+[\"']([^\"']+)[\"']",
            query,
            flags=re.IGNORECASE,
        )
        if quote_match:
            book_filter = quote_match.group(1).strip()
        else:
            norm = strip_vietnamese_accents(query)
            if re.search(r"\b(?:(?:sach|giao trinh|gt|quyen|cuon)(?:\s+(?:sach|giao trinh|gt))?\s+hoc may|gt hoc may)\b", norm):
                book_filter = "GT Hoc may"
            elif re.search(r"\b(?:hands?[-\s]?on|data\s+pre?proc\w*|sach\s+pandas|tien\s+xu\s+ly|packt)\b", norm):
                book_filter = "Hands-On"
    return {"query": query.strip(), "book_filter": book_filter}


def extract_parameters_deterministic(
    intent_signature: str,
    query: str,
    parameters_schema: Dict[str, Any],
) -> Dict[str, Any]:
    """Extract structured tool arguments deterministically based on intent or schema."""
    extractors: Dict[str, Callable[[str], Dict[str, Any]]] = {
        "tinh_thue_vat_va_chiet_khau": extract_vat_discount_params,
        "tinh_lai_suat_tiet_kiem": extract_savings_params,
        "tinh_chi_so_bmi": extract_bmi_params,
        "tinh_tien_dien_sinh_hoat": extract_electricity_params,
        "quy_doi_ngoai_te": extract_currency_params,
        "thong_ke_day_so": extract_numbers_list_params,
        "tinh_thue_thu_nhap_ca_nhan": extract_pit_params,
        "tinh_lai_kep_dau_tu": extract_compound_interest_params,
        "tinh_khoan_vay_tra_gop": extract_installment_loan_params,
        "chuan_hoa_slug_url": lambda q: {"title": _extract_quoted_or_tail_text(q)},
        "trich_xuat_email_va_url": lambda q: {"text": q},
        "dem_tu_va_ky_tu": lambda q: {"text": _extract_quoted_or_tail_text(q)},
        "tinh_khoang_cach_ngay": extract_date_diff_params,
        "chuyen_doi_nhiet_do": extract_temperature_params,
        "tinh_cuoc_van_chuyen": extract_shipping_params,
        "tinh_tien_nuoc_sinh_hoat": extract_water_params,
        "vn_calendar_tool": extract_vn_calendar_params,
        "class_schedule_tool": extract_class_schedule_params,
        "book_qa_tool": extract_book_qa_params,
    }
    if intent_signature in extractors:
        return extractors[intent_signature](query)

    props = parameters_schema.get("properties", parameters_schema)
    norm = strip_vietnamese_accents(query)
    tokens = re.findall(r"\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?", norm)
    nums = [_parse_number_token(t) for t in tokens]
    args: Dict[str, Any] = {}
    idx = 0
    for key, spec in props.items():
        if isinstance(spec, dict) and spec.get("type") == "array":
            args[key] = nums
        elif isinstance(spec, dict) and spec.get("type") == "string":
            args[key] = _extract_quoted_or_tail_text(query)
        else:
            args[key] = nums[idx] if idx < len(nums) else 0.0
            idx += 1
    return args


def _extract_parameters_for_tool(tool: ConsolidatedTool, query: str) -> Dict[str, Any]:
    """
    Extract arguments for a ConsolidatedTool:
      - System-1 Fast Path (< 1ms): uses deterministic schema extractors directly when
        the domain is recognized and all required parameters are populated.
      - Falls back to Ollama JSON extraction for custom tools or incomplete schemas.
    """
    import json
    from app.wake.tutor_synthesis import _invoke_ollama_chat

    schema_props = tool.parameters_schema.get("properties", tool.parameters_schema)
    required_keys = set(tool.parameters_schema.get("required") or schema_props.keys())
    deterministic_args = extract_parameters_deterministic(
        tool.intent_signature, query, tool.parameters_schema
    )
    if (
        tool.intent_signature in _VN_DOMAIN_HINT_TOKENS
        and required_keys
        and all(k in deterministic_args and deterministic_args[k] is not None for k in required_keys)
    ):
        return deterministic_args

    llm_raw = _invoke_ollama_chat(
        messages=[
            {
                "role": "system",
                "content": (
                    "Ban la bo trich xuat tham so JSON chinh xac. "
                    "Chi tra ve JSON hop le khop schema sau, khong giai thich them: "
                    f"{json.dumps(schema_props, ensure_ascii=False)}"
                ),
            },
            {"role": "user", "content": query},
        ],
        temperature=0.0,
        timeout=8.0,
        model_override=get_ollama_config()[1],
    )
    if llm_raw:
        match = re.search(r"\{.*\}", llm_raw, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict) and all(k in parsed for k in schema_props):
                    return parsed
            except json.JSONDecodeError:
                pass
    return deterministic_args


_FIELD_LABELS_VI: Dict[str, Tuple[str, str]] = {
    "amount": ("Số tiền gốc", " đồng"),
    "subtotal": ("Tạm tính sau giảm", " đồng"),
    "vat_amount": ("Tiền thuế VAT", " đồng"),
    "final_total": ("Tổng thanh toán", " đồng"),
    "principal": ("Tiền gốc", " đồng"),
    "interest": ("Tiền lãi", " đồng"),
    "total": ("Tổng cộng", " đồng"),
    "final_amount": ("Tổng nhận được", " đồng"),
    "monthly_payment": ("Trả góp hàng tháng", " đồng"),
    "total_payment": ("Tổng phải trả", " đồng"),
    "total_interest": ("Tổng tiền lãi", " đồng"),
    "total_bill": ("Tổng hóa đơn", " đồng"),
    "total_fee": ("Tổng cước phí", " đồng"),
    "vnd_amount": ("Quy đổi VNĐ", " đồng"),
    "bmi": ("Chỉ số BMI", ""),
    "category": ("Phân loại", ""),
    "mean": ("Trung bình", ""),
    "median": ("Trung vị", ""),
    "min": ("Nhỏ nhất", ""),
    "max": ("Lớn nhất", ""),
    "sum": ("Tổng", ""),
    "count": ("Số lượng", ""),
    "days": ("Số ngày", " ngày"),
    "weeks": ("Số tuần", " tuần"),
    "celsius": ("Độ C", "°C"),
    "fahrenheit": ("Độ F", "°F"),
    "kelvin": ("Độ K", "K"),
    "word_count": ("Số từ", " từ"),
    "char_count": ("Số ký tự", " ký tự"),
    "slug": ("Slug URL", ""),
}


def _prettify_schedule_summary(summary: str) -> str:
    """Format class_schedule_tool summary so each subject/session appears on its own line."""
    text = str(summary or "").strip()
    if ": 1) " not in text:
        return text
    header, body = text.split(": 1) ", 1)
    raw_items = re.split(r";\s*(?=\d+\)\s+)", "1) " + body)
    formatted_items: List[str] = []
    for item in raw_items:
        cleaned_item = item.strip().rstrip(";")
        cleaned_item = re.sub(
            r"^(\d+\)\s+)([^(\n]+?)(\s*\()",
            r"\1**\2**\3",
            cleaned_item,
        )
        formatted_items.append(cleaned_item)
    return f"{header}:\n" + "\n".join(formatted_items)


def _format_tool_output(tool: ConsolidatedTool, result: Any) -> str:
    """Format the sandboxed tool result into a clean, human-readable Vietnamese response."""
    if isinstance(result, dict):
        if "summary" in result:
            summary_str = str(result["summary"])
            if tool.tool_name == "class_schedule_tool":
                from app.wake.memory_reflex import _append_schedule_long_term_memories

                summary_str = _prettify_schedule_summary(summary_str)
                summary_str = _append_schedule_long_term_memories(summary_str, result)
            elif (
                tool.tool_name == "vn_calendar_tool"
                and result.get("conversion_mode") == "solar_to_lunar"
                and str(result.get("current_time") or "") == "00:00:00"
                and int(result.get("day_offset", 0) or 0) == 0
            ):
                summary_str = re.sub(
                    r"^Hôm nay là ([^,]+), ngày (\d{2}/\d{2}/\d{4}) Dương lịch \(giờ Việt Nam: 00:00:00\), ",
                    r"Ngày \2 Dương lịch rơi vào \1, ",
                    summary_str,
                )
            return f"[1-Step Tool: {tool.tool_name}] {summary_str}"
        if "gross_income" in result and "tax_amount" in result:
            return (
                f"[1-Step Tool: {tool.tool_name}] Chi tiết thuế thu nhập cá nhân:\n"
                f"• Thu nhập gộp: {float(result['gross_income']):,.0f} đồng\n"
                f"• Thu nhập tính thuế: {float(result.get('taxable_income', 0)):,.0f} đồng\n"
                f"• Thuế TNCN phải nộp: {float(result['tax_amount']):,.0f} đồng\n"
                f"• Thực nhận (net): {float(result.get('net_income', 0)):,.0f} đồng"
            )
        if "monthly_payment" in result and "final_total" in result:
            return (
                f"[1-Step Tool: {tool.tool_name}] Chi tiết khoản vay trả góp:\n"
                f"• Trả góp hàng tháng (EMI): {float(result['monthly_payment']):,.2f} đồng\n"
                f"• Tổng tiền lãi: {float(result.get('total_interest', 0)):,.2f} đồng\n"
                f"• Tổng thanh toán cuối cùng: {float(result['final_total']):,.2f} đồng."
            )
        if "final_total" in result:
            return (
                f"[1-Step Tool: {tool.tool_name}] Tổng thanh toán cuối cùng: "
                f"{float(result['final_total']):,.0f} đồng."
            )
        lines: List[str] = []
        for k, v in result.items():
            label, unit = _FIELD_LABELS_VI.get(k, (k.replace("_", " ").capitalize(), ""))
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                num_str = f"{v:,.0f}" if abs(v) >= 1000 or float(v).is_integer() else f"{v:,.2f}"
                lines.append(f"• {label}: {num_str}{unit}")
            elif isinstance(v, list):
                lines.append(f"• {label}: {', '.join(str(x) for x in v) if v else 'Không có'}")
            else:
                lines.append(f"• {label}: {v}{unit}")
        if lines:
            return f"[1-Step Tool: {tool.tool_name}]\n" + "\n".join(lines)
        return f"[1-Step Tool: {tool.tool_name}] Đã hoàn tất."
    if isinstance(result, (int, float)):
        return f"[1-Step Tool: {tool.tool_name}] Kết quả: {result:,.2f}"
    return f"[1-Step Tool: {tool.tool_name}] Kết quả: {result}"


def _solve_react_deterministic(intent_signature: str, query: str) -> Tuple[List[ReActStep], str]:
    """
    Deterministic multi-step ReAct reasoning engine across all 16 Vietnamese domains
    plus general fallback when Ollama is offline.
    """
    if intent_signature == "tinh_thue_vat_va_chiet_khau":
        params = extract_vat_discount_params(query)
        discounted = round(params["amount"] * (1.0 - params["discount_pct"] / 100.0), 2)
        final_total = round(discounted * (1.0 + params["vat_pct"] / 100.0), 2)
        steps = [
            ReActStep(step_id=1, thought="Phân tích giá trị đơn hàng, chiết khấu và thuế VAT.", action="extract_invoice_parameters", action_input=params, observation=f"Gốc: {params['amount']:,.0f} đ, CK: {params['discount_pct']}%, VAT: {params['vat_pct']}%."),
            ReActStep(step_id=2, thought="Tính giá sau khi áp dụng chiết khấu.", action="compute_discounted_subtotal", action_input={"amount": params["amount"], "discount_pct": params["discount_pct"]}, observation=f"Sau chiết khấu: {discounted:,.2f} đ."),
            ReActStep(step_id=3, thought="Cộng thuế VAT trên giá sau chiết khấu.", action="apply_vat_tax", action_input={"subtotal": discounted, "vat_pct": params["vat_pct"]}, observation=f"Tổng cộng: {final_total:,.2f} đ."),
        ]
        return steps, f"Sau khi chiết khấu {params['discount_pct']}% còn {discounted:,.0f} đồng, cộng VAT {params['vat_pct']}%, tổng thanh toán là {final_total:,.0f} đồng."

    if intent_signature == "tinh_lai_suat_tiet_kiem":
        params = extract_savings_params(query)
        interest = round(params["principal"] * (params["annual_rate_pct"] / 100.0) * (params["months"] / 12.0), 2)
        total = round(params["principal"] + interest, 2)
        steps = [
            ReActStep(step_id=1, thought="Trích xuất tiền gốc, lãi suất năm và số tháng gửi.", action="extract_savings_parameters", action_input=params, observation=f"Gốc: {params['principal']:,.0f} đ, Lãi: {params['annual_rate_pct']}%/năm, {params['months']} tháng."),
            ReActStep(step_id=2, thought="Tính tiền lãi và tổng nhận khi đáo hạn.", action="compute_savings_interest", action_input=params, observation=f"Tiền lãi: {interest:,.0f} đ, Tổng: {total:,.0f} đ."),
        ]
        return steps, f"Tiền lãi tiết kiệm là {interest:,.0f} đồng và tổng gốc + lãi nhận được là {total:,.0f} đồng."

    if intent_signature == "tinh_chi_so_bmi":
        params = extract_bmi_params(query)
        bmi = round(params["weight_kg"] / (params["height_m"] ** 2), 2) if params["height_m"] > 0 else 0.0
        cat = "Gầy" if bmi < 18.5 else "Bình thường" if bmi < 25.0 else "Thừa cân" if bmi < 30.0 else "Béo phì"
        steps = [
            ReActStep(step_id=1, thought="Xác định cân nặng (kg) và chiều cao (m).", action="extract_anthropometrics", action_input=params, observation=f"{params['weight_kg']} kg, {params['height_m']} m."),
            ReActStep(step_id=2, thought="Tính BMI = cân nặng / (chiều cao^2).", action="compute_bmi", action_input=params, observation=f"BMI = {bmi} ({cat})."),
        ]
        return steps, f"Chỉ số BMI là {bmi} (Phân loại: {cat})."

    if intent_signature == "tinh_tien_dien_sinh_hoat":
        params = extract_electricity_params(query)
        rem, sub = params["kwh"], 0.0
        for cap, price in [(50, 1806), (50, 1866), (100, 2167), (100, 2729), (100, 3050), (float("inf"), 3151)]:
            if rem <= 0:
                break
            used = min(rem, cap)
            sub += used * price
            rem -= used
        total = round(sub * 1.08, 2)
        steps = [
            ReActStep(step_id=1, thought="Xác định số điện kWh tiêu thụ.", action="extract_kwh", action_input=params, observation=f"{params['kwh']} kWh."),
            ReActStep(step_id=2, thought="Tính biểu giá 6 bậc thang và cộng 8% VAT.", action="compute_tiered_electricity", action_input=params, observation=f"Tổng sau VAT: {total:,.0f} đ."),
        ]
        return steps, f"Tiền điện sinh hoạt cho {params['kwh']:g} kWh (đã gồm 8% VAT) là {total:,.0f} đồng."

    if intent_signature == "quy_doi_ngoai_te":
        params = extract_currency_params(query)
        vnd = round(params["amount"] * params["rate"], 2)
        steps = [
            ReActStep(step_id=1, thought="Xác định số ngoại tệ và tỷ giá.", action="extract_fx_parameters", action_input=params, observation=f"Số lượng: {params['amount']}, Tỷ giá: {params['rate']:,.0f}."),
            ReActStep(step_id=2, thought="Nhân số lượng với tỷ giá sang VND.", action="convert_currency", action_input=params, observation=f"Thành tiền: {vnd:,.0f} VND."),
        ]
        return steps, f"Số tiền quy đổi sang VND là {vnd:,.0f} đồng."

    if intent_signature == "thong_ke_day_so":
        params = extract_numbers_list_params(query)
        nums = params["numbers"]
        total_val = round(sum(nums), 4)
        avg_val = round(total_val / len(nums), 4) if nums else 0.0
        steps = [
            ReActStep(step_id=1, thought="Trích xuất danh sách các số cần thống kê.", action="extract_numbers", action_input=params, observation=f"Dãy số: {nums}."),
            ReActStep(step_id=2, thought="Tính tổng và trung bình cộng.", action="compute_summary_stats", action_input=params, observation=f"Tổng = {total_val}, TB = {avg_val}."),
        ]
        return steps, f"Tổng dãy số là {total_val:g} và trung bình cộng là {avg_val:g}."

    if intent_signature == "tinh_thue_thu_nhap_ca_nhan":
        params = extract_pit_params(query)
        taxable = max(0.0, params["gross_income"] - (11000000.0 + params["dependents"] * 4400000.0))
        rem, tax = taxable, 0.0
        for span, rate in [(5e6, 0.05), (5e6, 0.10), (8e6, 0.15), (14e6, 0.20), (20e6, 0.25), (28e6, 0.30), (1e12, 0.35)]:
            if rem <= 0:
                break
            part = min(rem, span)
            tax += part * rate
            rem -= part
        tax = round(tax, 2)
        steps = [
            ReActStep(step_id=1, thought="Xác định thu nhập gộp và số người phụ thuộc.", action="extract_pit_parameters", action_input=params, observation=f"Thu nhập: {params['gross_income']:,.0f} đ, Phụ thuộc: {params['dependents']}."),
            ReActStep(step_id=2, thought="Trừ giảm trừ gia cảnh và tính thuế TNCN 7 bậc lũy tiến.", action="compute_pit_tax", action_input=params, observation=f"Thu nhập tính thuế: {taxable:,.0f} đ, Thuế TNCN: {tax:,.0f} đ."),
        ]
        return steps, f"Thuế TNCN phải nộp là {tax:,.0f} đồng (Thực nhận: {params['gross_income'] - tax:,.0f} đồng)."

    if intent_signature == "tinh_lai_kep_dau_tu":
        params = extract_compound_interest_params(query)
        final_total = round(params["principal"] * math.pow(1.0 + params["annual_rate_pct"] / 100.0, params["years"]), 2)
        steps = [
            ReActStep(step_id=1, thought="Xác định vốn gốc, lãi suất năm và số năm đầu tư.", action="extract_compound_params", action_input=params, observation=f"Vốn: {params['principal']:,.0f} đ, Lãi: {params['annual_rate_pct']}%/năm, {params['years']} năm."),
            ReActStep(step_id=2, thought="Áp dụng công thức lãi kép P*(1+r)^n.", action="compute_compound_interest", action_input=params, observation=f"Tổng tích lũy: {final_total:,.0f} đ."),
        ]
        return steps, f"Tổng giá trị nhận được theo lãi kép sau {params['years']} năm là {final_total:,.0f} đồng."

    if intent_signature == "tinh_khoan_vay_tra_gop":
        params = extract_installment_loan_params(query)
        r_m = (params["annual_rate_pct"] / 100.0) / 12.0
        n = max(1, params["months"])
        factor = math.pow(1.0 + r_m, n)
        emi = round(params["loan_amount"] * r_m * factor / (factor - 1.0), 2) if r_m > 0 else round(params["loan_amount"] / n, 2)
        total_pay = round(emi * n, 2)
        steps = [
            ReActStep(step_id=1, thought="Xác định số tiền vay, lãi suất năm và kỳ hạn trả góp.", action="extract_loan_params", action_input=params, observation=f"Vay: {params['loan_amount']:,.0f} đ, {params['annual_rate_pct']}%/năm, {n} tháng."),
            ReActStep(step_id=2, thought="Tính số tiền phải trả hàng tháng theo công thức EMI.", action="compute_emi", action_input=params, observation=f"Trả hàng tháng: {emi:,.0f} đ, Tổng trả: {total_pay:,.0f} đ."),
        ]
        return steps, f"Khoản trả góp hàng tháng là {emi:,.0f} đồng (Tổng phải trả: {total_pay:,.0f} đồng)."

    if intent_signature == "chuan_hoa_slug_url":
        title = _extract_quoted_or_tail_text(query)
        params = {"title": title}
        slug = re.sub(r"[^a-z0-9]+", "-", strip_vietnamese_accents(title)).strip("-")
        steps = [
            ReActStep(step_id=1, thought="Trích xuất tiêu đề cần chuyển sang URL slug.", action="extract_title", action_input=params, observation=f"Tiêu đề: {title}"),
            ReActStep(step_id=2, thought="Loại bỏ dấu tiếng Việt và thay khoảng trắng bằng dấu gạch ngang.", action="normalize_slug", action_input=params, observation=f"Slug: {slug}"),
        ]
        return steps, f"Đường dẫn URL slug chuẩn hóa là: {slug}"

    if intent_signature == "trich_xuat_email_va_url":
        params = {"text": query}
        emails = re.findall(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", query)
        urls = re.findall(r"https?://[^\s,;]+", query)
        steps = [
            ReActStep(step_id=1, thought="Nhận văn bản đầu vào để dò tìm email và URL.", action="prepare_text", action_input=params, observation="Đã nạp văn bản đầu vào."),
            ReActStep(step_id=2, thought="Dùng biểu thức chính quy trích xuất địa chỉ email và liên kết HTTP.", action="regex_extract_contacts", action_input=params, observation=f"Emails: {emails}, URLs: {urls}."),
        ]
        return steps, f"Tìm thấy {len(emails)} email ({emails}) và {len(urls)} URL ({urls})."

    if intent_signature == "dem_tu_va_ky_tu":
        txt = _extract_quoted_or_tail_text(query)
        params = {"text": txt}
        wc = len(re.findall(r"\S+", txt))
        cc = len(txt)
        steps = [
            ReActStep(step_id=1, thought="Tách chuỗi văn bản cần thống kê độ dài.", action="extract_text_target", action_input=params, observation=f"Đoạn text: {txt}"),
            ReActStep(step_id=2, thought="Đếm số từ và số ký tự trong văn bản.", action="count_words_and_chars", action_input=params, observation=f"{wc} từ, {cc} ký tự."),
        ]
        return steps, f"Văn bản gồm {wc} từ và {cc} ký tự."

    if intent_signature == "tinh_khoang_cach_ngay":
        params = extract_date_diff_params(query)
        d1 = datetime.strptime(params["start_date"], "%Y-%m-%d").date()
        d2 = datetime.strptime(params["end_date"], "%Y-%m-%d").date()
        days = abs((d2 - d1).days)
        steps = [
            ReActStep(step_id=1, thought="Chuẩn hóa hai mốc ngày về định dạng YYYY-MM-DD.", action="extract_dates", action_input=params, observation=f"Từ {d1} đến {d2}."),
            ReActStep(step_id=2, thought="Tính hiệu số ngày giữa hai mốc.", action="compute_date_diff", action_input=params, observation=f"Chênh lệch {days} ngày."),
        ]
        return steps, f"Khoảng cách giữa {d1} và {d2} là {days} ngày ({round(days / 7.0, 2)} tuần)."

    if intent_signature == "chuyen_doi_nhiet_do":
        params = extract_temperature_params(query)
        c = params["celsius"]
        f = round(c * 9.0 / 5.0 + 32.0, 2)
        k = round(c + 273.15, 2)
        steps = [
            ReActStep(step_id=1, thought="Lấy giá trị nhiệt độ theo độ C.", action="extract_celsius", action_input=params, observation=f"{c} °C."),
            ReActStep(step_id=2, thought="Quy đổi sang độ Fahrenheit (F) và Kelvin (K).", action="convert_temperature", action_input=params, observation=f"{f} °F, {k} K."),
        ]
        return steps, f"{c:g}°C tương đương {f:g}°F và {k:g}K."

    if intent_signature == "tinh_cuoc_van_chuyen":
        params = extract_shipping_params(query)
        total = round(15000.0 + max(0.0, math.ceil(params["weight_kg"] - 1.0)) * 5000.0 + max(0.0, params["distance_km"] - 5.0) * 1500.0, 2)
        steps = [
            ReActStep(step_id=1, thought="Trích xuất khối lượng (kg) và quãng đường (km).", action="extract_shipping_params", action_input=params, observation=f"{params['weight_kg']} kg, {params['distance_km']} km."),
            ReActStep(step_id=2, thought="Tính phí cơ bản cộng phụ phí khối lượng và khoảng cách.", action="compute_shipping_fee", action_input=params, observation=f"Cước vận chuyển: {total:,.0f} đ."),
        ]
        return steps, f"Cước vận chuyển cho {params['weight_kg']} kg đi {params['distance_km']} km là {total:,.0f} đồng."

    if intent_signature == "tinh_tien_nuoc_sinh_hoat":
        params = extract_water_params(query)
        rem, sub = params["cubic_meters"], 0.0
        for cap, price in [(10, 5973), (10, 7052), (10, 8669), (1000000, 15929)]:
            if rem <= 0:
                break
            used = min(rem, cap)
            sub += used * price
            rem -= used
        total = round(sub * 1.15, 2)
        steps = [
            ReActStep(step_id=1, thought="Xác định khối lượng nước tiêu thụ (m3).", action="extract_water_m3", action_input=params, observation=f"{params['cubic_meters']} m3."),
            ReActStep(step_id=2, thought="Tính bậc thang tiền nước cộng 5% VAT và 10% phí bảo vệ môi trường.", action="compute_water_bill", action_input=params, observation=f"Tổng thanh toán: {total:,.0f} đ."),
        ]
        return steps, f"Tiền nước sinh hoạt cho {params['cubic_meters']:g} m3 là {total:,.0f} đồng."

    steps = [
        ReActStep(
            step_id=1,
            thought="Chưa có công cụ chuyên biệt phù hợp với yêu cầu này trong tool_registry.",
            action="unverified_fallback",
            action_input={"intent": intent_signature},
            observation="Không tìm thấy công cụ xác thực phù hợp.",
        )
    ]
    return (
        steps,
        "Tôi chưa có công cụ chuyên biệt cho yêu cầu này. "
        "Hiện tại tôi hỗ trợ tốt nhất các tác vụ: tra cứu thời khóa biểu/Meet, "
        "lịch Việt Nam Âm↔Dương, tính toán nhanh, ghi nhớ thông tin cá nhân và hỏi đáp 2 giáo trình đã nạp. "
        "Bạn muốn tôi hỗ trợ mục nào?",
    )
