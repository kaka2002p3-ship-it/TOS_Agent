"""
Human-in-the-Loop Approval Queue for TOS_Agent.
Queues any code patch or state-mutating request in SQLite `approval_tickets`
so files on disk are NEVER modified until explicitly approved by the user.
"""

from __future__ import annotations

import ast
import hashlib
import logging
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.contracts.runtime_contracts import ApprovalStatus, ApprovalTicket
from app.logging_utils import get_logger, log_event
from app.memory.db_manager import (
    get_approval_ticket_row,
    init_linger_db,
    insert_approval_ticket,
    list_approval_tickets,
    update_approval_ticket_status,
)

_LOGGER = get_logger("core.approval_queue")
BASE_DIR = Path(__file__).resolve().parent.parent.parent

_FORBIDDEN_WRITE_NAMES = frozenset({".env", ".env.local", "id_rsa", "id_ed25519"})


class ApprovalQueue:
    """Persistent Approval Queue governing sensitive code edits and write actions."""

    def __init__(self, project_root: Optional[Path] = None) -> None:
        self.project_root = (project_root or BASE_DIR).resolve()
        init_linger_db()

    def create_ticket(
        self,
        action_type: str,
        summary: str,
        target_path: Optional[str] = None,
        diff_preview: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> ApprovalTicket:
        """Create and persist a new PENDING ApprovalTicket."""
        ticket = ApprovalTicket(
            ticket_id=f"apr-{uuid.uuid4().hex[:10]}",
            action_type=str(action_type or "code_patch").strip()[:64],
            summary=str(summary or "Pending action")[:500],
            target_path=target_path,
            diff_preview=diff_preview,
            payload=dict(payload or {}),
            status=ApprovalStatus.PENDING,
        )
        insert_approval_ticket(ticket.model_dump(mode="json"))
        log_event(_LOGGER, logging.INFO, "approval_ticket_created", ticket_id=ticket.ticket_id, action_type=ticket.action_type)
        return ticket

    def list_pending(self, limit: int = 50) -> List[ApprovalTicket]:
        """List all pending approval tickets newest-first."""
        rows = list_approval_tickets(status="pending", limit=limit)
        return [ApprovalTicket.model_validate(r) for r in rows]

    def get_ticket(self, ticket_id: str) -> Optional[ApprovalTicket]:
        """Retrieve a single ticket by ID."""
        row = get_approval_ticket_row(ticket_id)
        return ApprovalTicket.model_validate(row) if row else None

    def _safe_resolve_repo_file(self, rel_path: str) -> Path:
        raw = str(rel_path or "").strip()
        if not raw or "\x00" in raw or ".." in Path(raw).parts or Path(raw).is_absolute():
            raise ValueError(f"Unsafe target_rel_path: '{raw}'.")
        candidate = (self.project_root / raw).resolve()
        if not candidate.is_relative_to(self.project_root):
            raise ValueError(f"Target path escapes project root: '{raw}'.")
        if candidate.name.lower() in _FORBIDDEN_WRITE_NAMES or candidate.suffix.lower() in {".pem", ".key"}:
            raise ValueError(f"Writing to protected file '{candidate.name}' is forbidden.")
        return candidate

    def resolve_ticket(
        self,
        ticket_id: str,
        approve: bool,
        reviewer_note: str = "",
    ) -> Dict[str, Any]:
        """
        Approve or reject a pending ticket.
        When `approve=True` for a `code_patch` ticket carrying `target_rel_path`
        and `new_content`, atomically writes the approved patch inside project_root.
        """
        existing = self.get_ticket(ticket_id)
        if existing is None:
            raise KeyError(f"ApprovalTicket '{ticket_id}' not found.")
        if existing.status != ApprovalStatus.PENDING:
            return {
                "ticket": existing.model_dump(mode="json"),
                "applied": False,
                "message": f"Ticket đã được xử lý trước đó ({existing.status.value}).",
            }

        target_status = ApprovalStatus.APPROVED.value if approve else ApprovalStatus.REJECTED.value
        applied = False
        apply_note = ""

        if approve and existing.action_type == "code_patch":
            rel_path = str(existing.payload.get("target_rel_path") or existing.target_path or "").strip()
            new_content = existing.payload.get("new_content")
            expected_sha = str(existing.payload.get("base_sha256") or "").strip()
            if rel_path and isinstance(new_content, str):
                target_file = self._safe_resolve_repo_file(rel_path)
                if expected_sha and target_file.is_file():
                    cur_sha = hashlib.sha256(target_file.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
                    if cur_sha != expected_sha:
                        raise ValueError(
                            f"TOCTOU conflict: '{rel_path}' changed on disk since patch ticket was created."
                        )
                if target_file.suffix.lower() == ".py":
                    try:
                        ast.parse(new_content)
                    except SyntaxError as exc:
                        raise ValueError(f"Patched Python code failed AST check before apply: {exc}") from exc
                target_file.parent.mkdir(parents=True, exist_ok=True)
                tmp_file = target_file.with_suffix(target_file.suffix + ".tos_tmp")
                tmp_file.write_text(new_content, encoding="utf-8")
                os.replace(tmp_file, target_file)
                applied = True
                apply_note = f"Đã áp dụng bản vá vào {rel_path}."

        updated_row = update_approval_ticket_status(ticket_id, status=target_status, reviewer_note=reviewer_note)
        log_event(_LOGGER, logging.INFO, "approval_ticket_resolved", ticket_id=ticket_id, approve=approve, applied=applied)
        return {
            "ticket": updated_row,
            "applied": applied,
            "message": apply_note or ("Đã phê duyệt." if approve else "Đã từ chối bản đề xuất."),
        }
