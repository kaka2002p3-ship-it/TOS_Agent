"""
Runtime execution, failure redaction, and approval queue contracts (Pydantic v2)
for isolated sub-agent and skill tool execution.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field

from app.security import mask_sensitive_data


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


_WINDOWS_ABS_PATH_RE = re.compile(r"(?i)[a-z]:\\[^\s\"'<>|]+")
_POSIX_HOME_PATH_RE = re.compile(r"(?:/(?:home|Users|root|app|tmp)/[^\s\"'<>|]+)")


def sanitize_failure_text(raw_text: str) -> str:
    """Mask PII and strip absolute host paths before surfacing failure messages."""
    text = mask_sensitive_data(str(raw_text or "").strip())
    text = _WINDOWS_ABS_PATH_RE.sub("[REDACTED_PATH]", text)
    text = _POSIX_HOME_PATH_RE.sub("[REDACTED_PATH]", text)
    return text[:1000]


class ToolCallRequest(BaseModel):
    """Structured skill tool invocation payload."""

    skill_name: str = Field(..., min_length=1, max_length=64)
    tool_name: str = Field(..., min_length=1, max_length=64)
    arguments: Dict[str, Any] = Field(default_factory=dict)
    timeout_sec: float = Field(default=5.0, ge=0.1, le=60.0)
    requires_approval: bool = False
    requested_by: str = Field(default="user", max_length=64)


class RedactedFailure(BaseModel):
    """Controlled error payload stripped of PII, secrets, and raw host paths."""

    error_type: str = Field(default="ExecutionError", max_length=80)
    safe_message: str = Field(..., max_length=1000)
    hint: Optional[str] = Field(default=None, max_length=500)
    timestamp: str = Field(default_factory=_utc_now_iso)

    @classmethod
    def from_raw(
        cls,
        raw_message: str,
        error_type: str = "ExecutionError",
        hint: Optional[str] = None,
    ) -> "RedactedFailure":
        """Build a sanitized RedactedFailure from an untrusted exception or stderr string."""
        return cls(
            error_type=str(error_type or "ExecutionError")[:80],
            safe_message=sanitize_failure_text(raw_message) or "Operation failed.",
            hint=sanitize_failure_text(hint) if hint else None,
        )


class IsolatedRunResult(BaseModel):
    """Output contract returned by IsolatedRunner for sandboxed Python or CLI execution."""

    ok: bool
    stdout: str = ""
    stderr: str = ""
    result: Any = None
    exit_code: int = 0
    duration_ms: float = 0.0
    timed_out: bool = False
    failure: Optional[RedactedFailure] = None


class ApprovalStatus(str, Enum):
    """Lifecycle status for sensitive mutations queued in ApprovalQueue."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


class ApprovalTicket(BaseModel):
    """Human-in-the-loop approval ticket protecting code/system mutations."""

    ticket_id: str = Field(..., min_length=1, max_length=64)
    action_type: str = Field(..., min_length=1, max_length=64)
    summary: str = Field(..., min_length=1, max_length=500)
    target_path: Optional[str] = Field(default=None, max_length=260)
    diff_preview: Optional[str] = None
    payload: Dict[str, Any] = Field(default_factory=dict)
    status: ApprovalStatus = ApprovalStatus.PENDING
    created_at: str = Field(default_factory=_utc_now_iso)
    resolved_at: Optional[str] = None
    reviewer_note: Optional[str] = None
