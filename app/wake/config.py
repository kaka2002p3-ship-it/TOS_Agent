"""
Shared constants, configuration, Vietnamese text normalization, and synonym dictionaries
for the TOS Wake Engine (`app.wake`).
"""

import os
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent.parent


def get_data_dir() -> Path:
    """Return active data root directory (supports TOS_DATA_DIR override for tests)."""
    return Path(os.getenv("TOS_DATA_DIR", str(BASE_DIR / "data")))


def get_wake_traces_dir() -> Path:
    path = get_data_dir() / "wake_traces"
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_tool_registry_dir() -> Path:
    path = get_data_dir() / "tool_registry"
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_ollama_config() -> Tuple[str, str]:
    """Return (OLLAMA_BASE_URL, MODEL_NAME) from environment with IPv4 localhost normalization."""
    base_url = (
        os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
        .strip()
        .replace("://localhost", "://127.0.0.1", 1)
        .rstrip("/")
    )
    model_name = os.getenv("MODEL_NAME", "qwen2.5:7b")
    return base_url, model_name


def get_tutor_model_name() -> str:
    """Return preferred general-purpose Vietnamese instruct model for deep tutor synthesis."""
    return os.getenv("TUTOR_MODEL_NAME", "qwen2.5:7b").strip() or get_ollama_config()[1]


def strip_vietnamese_accents(text: str) -> str:
    """Convert Vietnamese text into lowercase ASCII for intent normalization."""
    replaced = str(text or "").replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFKD", replaced)
    ascii_text = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return ascii_text.lower()


_VN_DOMAIN_HINT_TOKENS: Dict[str, set[str]] = {
    "tinh_thue_vat_va_chiet_khau": {"vat", "thue", "chiet", "khau", "giam", "don", "hang"},
    "tinh_lai_suat_tiet_kiem": {"lai", "suat", "tiet", "kiem", "gui", "ngan", "hang"},
    "tinh_chi_so_bmi": {"bmi", "chieu", "cao", "can", "nang", "kg"},
    "tinh_tien_dien_sinh_hoat": {"dien", "kwh", "so", "hoa", "don"},
    "quy_doi_ngoai_te": {"quy", "doi", "ty", "gia", "usd", "eur", "jpy", "ngoai", "te"},
    "thong_ke_day_so": {"thong", "ke", "trung", "binh", "day", "so", "tong"},
    "tinh_thue_thu_nhap_ca_nhan": {"tncn", "thu", "nhap", "ca", "nhan", "luong", "phu", "thuoc"},
    "tinh_lai_kep_dau_tu": {"lai", "kep", "dau", "tu", "tich", "luy"},
    "tinh_khoan_vay_tra_gop": {"vay", "tra", "gop", "emi", "hang", "thang"},
    "chuan_hoa_slug_url": {"slug", "url", "chuan", "hoa", "tieu", "de"},
    "trich_xuat_email_va_url": {"email", "url", "trich", "xuat", "link", "lien", "ket"},
    "dem_tu_va_ky_tu": {"dem", "tu", "ky", "tu", "van", "ban", "chuoi"},
    "tinh_khoang_cach_ngay": {"ngay", "khoang", "cach", "chenh", "lech", "tuan"},
    "chuyen_doi_nhiet_do": {"nhiet", "do", "celsius", "fahrenheit", "kelvin"},
    "tinh_cuoc_van_chuyen": {"cuoc", "van", "chuyen", "ship", "giao", "hang", "km"},
    "tinh_tien_nuoc_sinh_hoat": {"nuoc", "m3", "khoi", "sinh", "hoat"},
    "vn_calendar_tool": {"am", "lich", "duong", "mai", "kia", "can", "chi", "ngay", "thang", "thu", "gio", "ram", "mung", "tet"},
    "class_schedule_tool": {"lich", "hoc", "thoi", "khoa", "bieu", "tkb", "mon", "tiet", "phong", "giang", "vien", "lop", "truong", "tuan", "meet", "online"},
    "book_qa_tool": {"sach", "tai", "lieu", "giao", "trinh", "tra", "cuu", "khai", "niem", "chuong", "trang", "quyen", "cuon"},
}

_SYNONYM_REPLACEMENTS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:bua nay|hnay|h nay)\b"), "hom nay"),
    (re.compile(r"\b(?:mai)\s+(?=hoc|lich|co|am|duong|thu|ca|di|len|lam|j|gi)\b"), "ngay mai "),
    (re.compile(r"\b(?:bnhieu|bnhiu|bn|b nhieu|nhiu)\b"), "bao nhieu"),
    (re.compile(r"\b(?:len giang duong|giang duong|len lop|di hoc)\b"), "lich hoc phong hoc"),
    (re.compile(r"\b(?:ca may|ca nao)\b"), "tiet may ca nao"),
    (re.compile(r"\b(?:hoc j|hoc gi|mon j|mon gi)\b"), "hoc mon gi"),
    (re.compile(r"\b(?:tkb)\b"), "thoi khoa bieu lich hoc"),
    (re.compile(r"\b(?:tinh dum|tinh ho|tinh gium)\b"), "tinh"),
    (re.compile(r"\b(?:binh quan|trung binh cong|tb cong)\b"), "trung binh thong ke day so"),
    (re.compile(r"\b(?:may so|cac so)\s+(?=\d)"), "day so "),
    (re.compile(r"\b(?:doi gium|doi dum|doi ho)\b"), "chuyen doi"),
    (re.compile(r"\b(?:giai thich ho|giai nghia)\b"), "giai thich"),
    (re.compile(r"\b(?:cuon nay|quyen nay|sach nay)\b"), "trong sach"),
    (re.compile(r"\bko\b"), "khong"),
)

_TOOL_UTTERANCE_ROUTES: Dict[str, List[str]] = {
    "class_schedule_tool": [
        "Bữa nay lên giảng đường ca mấy",
        "Hôm nay học môn gì phòng nào",
        "Ngày mai học gì mấy tiết",
        "Lịch học tuần này có những môn nào",
        "Link Google Meet học online môn nào",
    ],
    "vn_calendar_tool": [
        "Hôm nay âm lịch ngày bao nhiêu",
        "Bữa nay thứ mấy dương lịch mấy giờ",
        "Rằm tháng 10 âm lịch là ngày mấy dương",
        "Tết âm lịch năm nay ngày bao nhiêu",
    ],
    "thong_ke_day_so": [
        "Tính trung bình cộng tổng dãy số thống kê các số",
        "Tính bình quân mấy số này là bao nhiêu",
    ],
    "chuyen_doi_nhiet_do": [
        "Đổi nhiệt độ từ độ C sang độ F và Kelvin",
    ],
    "book_qa_tool": [
        "Trong sách giáo trình giải thích khái niệm này thế nào",
        "Học máy là gì định nghĩa khái niệm học có giám sát",
        "Tài liệu nói gì về thuật toán và công thức",
        "Tra cứu sách tìm đoạn nói về phương thức code",
        "Chương 1 nói về gì có những mục nào chi tiết về chương",
        "Chi tiết mục 1.4.1 phần 4.2.2 nói gì",
        "So sánh học có giám sát và học không giám sát tóm tắt toàn bộ quyển sách",
    ],
}


def expand_vietnamese_synonyms(norm_ascii: str) -> str:
    """
    Semantic-router style Synonym & Abbreviation Expansion Layer on accent-stripped text.
    Maps colloquial Vietnamese ('bữa nay', 'hnay', 'bnhieu', 'lên giảng đường', 'mai hoc j')
    to canonical domain phrases in <0.1ms.
    """
    expanded = norm_ascii
    for pattern, repl in _SYNONYM_REPLACEMENTS:
        expanded = pattern.sub(repl, expanded)
    return re.sub(r"\s+", " ", expanded).strip()
