"""
3-Layer Security Module for TOS Agent:
  Layer 1: API Authentication via X-API-Key with constant-time comparison.
  Layer 2: PII Masking (Vietnamese CCCD, Phone Numbers, Bank Account Numbers).
  Layer 3: Path Traversal Guard for safe filesystem reads/writes.
"""

import hashlib
import hmac
import os
import re
import secrets
import time
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import Header, HTTPException, Query, status

load_dotenv()

DEFAULT_API_KEY = "tos-secret-key-2026"

# Precompiled Regex patterns for Vietnamese PII masking.
# Order of application matters to avoid partial overlaps between phone/CCCD/account digits.
_PREFIXED_BANK_ACCOUNT_RE = re.compile(
    r"(?i)"
    r"(\b(?:stk|số\s*tài\s*khoản|so\s*tai\s*khoan|tk\s*ngân\s*hàng|"
    r"tk\s*ngan\s*hang|tài\s*khoản|tai\s*khoan|tk)\s*[:#\-]?\s*)"
    r"(\d{8,19})(?!\d)"
)
_LONG_BANK_ACCOUNT_RE = re.compile(r"(?<!\d)\d{13,19}(?!\d)")
_VN_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+84|84|0)(?:3|5|7|8|9)(?:\d{8}|(?:[.\-\s]\d{3,4}){2})(?!\d)"
)
_CCCD_RE = re.compile(r"(?<!\d)\d{12}(?!\d)")


def get_expected_api_key() -> str:
    """Return configured TOS_API_KEY from environment or secure fallback default."""
    return os.getenv("TOS_API_KEY", DEFAULT_API_KEY)


def verify_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> str:
    """
    Layer 1: Validate the X-API-Key header using secrets.compare_digest
    to prevent timing side-channel attacks. Raises HTTP 401 on failure.
    """
    expected_key = get_expected_api_key()
    if not x_api_key or not secrets.compare_digest(
        x_api_key.encode("utf-8"), expected_key.encode("utf-8")
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: Invalid or missing X-API-Key",
        )
    return x_api_key


def create_ephemeral_file_token(file_name: str, ttl_seconds: int = 120) -> str:
    """Create a short-lived HMAC-SHA256 signed token scoped to a single book filename."""
    exp = int(time.time()) + max(10, int(ttl_seconds))
    msg = f"{file_name}|{exp}".encode("utf-8")
    sig = hmac.new(get_expected_api_key().encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return f"{exp}.{sig}"


def verify_ephemeral_file_token(token: Optional[str], file_name: Optional[str]) -> bool:
    """Verify a short-lived HMAC-SHA256 file access token in constant time."""
    if not token or not file_name or "." not in token:
        return False
    exp_str, sig = token.split(".", 1)
    try:
        exp = int(exp_str)
    except ValueError:
        return False
    if exp < int(time.time()):
        return False
    msg = f"{file_name}|{exp}".encode("utf-8")
    expected_sig = hmac.new(get_expected_api_key().encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return secrets.compare_digest(sig, expected_sig)


def verify_api_key_header_or_query(
    file_name: Optional[str] = None,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    file_token: Optional[str] = Query(default=None, alias="file_token"),
    api_key: Optional[str] = Query(default=None, alias="api_key"),
) -> str:
    """
    Validate book file access via X-API-Key header, short-lived HMAC `file_token`,
    or backward-compatible `api_key` query parameter.
    """
    if file_token and verify_ephemeral_file_token(file_token, file_name):
        return file_token
    candidate = x_api_key or api_key
    expected_key = get_expected_api_key()
    if not candidate or not secrets.compare_digest(
        candidate.encode("utf-8"), expected_key.encode("utf-8")
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: Invalid or missing API key",
        )
    return candidate


def mask_sensitive_data(text: str) -> str:
    """
    Layer 2: Mask Vietnamese PII before persisting traces to disk:
      - Bank account numbers (prefixed 8-19 digits or standalone 13-19 digits)
      - Vietnamese mobile phone numbers (03x, 05x, 07x, 08x, 09x, +84/84)
      - Citizen ID / CCCD (12 digits)
    """
    if not text:
        return text

    masked = _PREFIXED_BANK_ACCOUNT_RE.sub(r"\1[MASKED_BANK_ACCOUNT]", text)
    masked = _LONG_BANK_ACCOUNT_RE.sub("[MASKED_BANK_ACCOUNT]", masked)
    masked = _VN_PHONE_RE.sub("[MASKED_PHONE]", masked)
    masked = _CCCD_RE.sub("[MASKED_CCCD]", masked)
    return masked


def safe_resolve_path(base_dir: Path, filename: str) -> Path:
    """
    Layer 3: Resolve filename strictly inside base_dir.resolve().
    Raises ValueError if path traversal ('..', separators, drive letters, etc.) is detected.
    """
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Security violation: Filename must be a non-empty string.")

    cleaned = filename.strip()
    if "\x00" in cleaned or ".." in cleaned or "/" in cleaned or "\\" in cleaned or ":" in cleaned:
        raise ValueError(f"Security violation: Path traversal detected in '{filename}'.")

    candidate = Path(cleaned)
    if candidate.is_absolute() or candidate.name != cleaned:
        raise ValueError(f"Security violation: Invalid relative filename '{filename}'.")

    resolved_base = base_dir.resolve()
    resolved_target = (resolved_base / candidate).resolve()

    if not resolved_target.is_relative_to(resolved_base) or resolved_target == resolved_base:
        raise ValueError(f"Security violation: Resolved path escapes base directory '{resolved_base}'.")

    return resolved_target
