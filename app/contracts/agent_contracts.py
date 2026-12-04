"""
Agent orchestration & delegation contracts (Pydantic v2) for TOS_Agent.
Supports structured TaskContract definitions and bidirectional Markdown sync
with `workspace/team.md`.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SubAgentRole(str, Enum):
    """Permitted sub-agent roles aligned with TOS domain skills."""

    ORCHESTRATOR = "orchestrator"
    SWE_DEV = "swe_dev"
    RESEARCHER = "research_kb"
    DATA_ANALYST = "local_data_ops"
    DIGEST_WRITER = "info_digest"


class TaskStatus(str, Enum):
    """Execution lifecycle state for a delegated background TaskContract."""

    PENDING = "pending"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


_STATUS_CHECKBOX = {
    TaskStatus.PENDING: "[ ]",
    TaskStatus.RUNNING: "[~]",
    TaskStatus.WAITING_APPROVAL: "[!]",
    TaskStatus.COMPLETED: "[x]",
    TaskStatus.FAILED: "[F]",
    TaskStatus.CANCELLED: "[-]",
}

_CHECKBOX_TO_STATUS = {v: k for k, v in _STATUS_CHECKBOX.items()}


class TaskContract(BaseModel):
    """Formal task specification delegated by TeamOrchestrator to a sub-agent role."""

    task_id: str = Field(..., min_length=1, max_length=64)
    title: str = Field(..., min_length=1, max_length=240)
    role: SubAgentRole = SubAgentRole.ORCHESTRATOR
    objective: str = Field(..., min_length=1, max_length=1200)
    constraints: List[str] = Field(default_factory=list)
    expected_output: str = Field(default="Structured Markdown summary and artifacts")
    priority: int = Field(default=1, ge=0, le=2)
    status: TaskStatus = TaskStatus.PENDING
    depends_on: List[str] = Field(default_factory=list)
    result_summary: Optional[str] = None
    result_detail_md: Optional[str] = None
    report_slug: Optional[str] = None
    error: Optional[str] = None
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)


class TeamPlanState(BaseModel):
    """
    Persistent multi-agent team plan synced bidirectionally with `workspace/team.md`.
    Includes an embedded JSON state fence for lossless round-trip editing alongside
    human-readable Markdown checklists.
    """

    plan_id: str = Field(default="default-plan")
    goal: str = Field(default="Hệ thống TOS Agent đang ở trạng thái sẵn sàng điều phối.")
    owner: str = Field(default="TOS Orchestrator")
    updated_at: str = Field(default_factory=_utc_now_iso)
    tasks: List[TaskContract] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)

    def to_markdown(self) -> str:
        """Render the current TeamPlanState as clean, human-editable Markdown."""
        lines: List[str] = [
            "# TOS Team Delegation Plan (`workspace/team.md`)",
            "",
            f"- **Plan ID:** `{self.plan_id}`",
            f"- **Goal:** {self.goal}",
            f"- **Owner:** {self.owner}",
            f"- **Updated At:** `{self.updated_at}`",
            "",
            "## Tasks",
            "",
        ]
        if not self.tasks:
            lines.append("_Chưa có tác vụ nào được giao._")
        else:
            for t in self.tasks:
                box = _STATUS_CHECKBOX.get(t.status, "[ ]")
                deps = f" | depends: {','.join(t.depends_on)}" if t.depends_on else ""
                lines.append(
                    f"- {box} `{t.task_id}` **[{t.role.value}]** (P{t.priority}, `{t.status.value}`{deps}): {t.title}"
                )
                lines.append(f"  - Objective: {t.objective}")
                if t.constraints:
                    lines.append(f"  - Constraints: {'; '.join(t.constraints)}")
                if t.result_summary:
                    lines.append(f"  - Result: {t.result_summary}")
                if t.error:
                    lines.append(f"  - Error: {t.error}")

        lines.extend(["", "## Notes", ""])
        if self.notes:
            for note in self.notes:
                lines.append(f"- {note}")
        else:
            lines.append("- Hệ thống dùng chung 1 GPU VRAM lock (`OllamaPriorityScheduler`).")

        meta_json = json.dumps(
            self.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
        )
        lines.extend(
            [
                "",
                "<!-- tos-team-state-start",
                meta_json,
                "tos-team-state-end -->",
                "",
            ]
        )
        return "\n".join(lines)

    @classmethod
    def from_markdown(cls, md_text: str) -> "TeamPlanState":
        """
        Parse `workspace/team.md` back into TeamPlanState.
        Respects manual checkbox edits (`[x]`, `[~]`, `[!]`, `[ ]`, `[F]`, `[-]`)
        on `- [box] `task_id` ...` lines as well as embedded metadata.
        """
        text = str(md_text or "")
        base_state: Optional[TeamPlanState] = None
        state_match = re.search(
            r"<!--\s*tos-team-state-start\s*(.*?)\s*tos-team-state-end\s*-->",
            text,
            flags=re.DOTALL,
        )
        if state_match:
            try:
                raw_json = json.loads(state_match.group(1).strip())
                if isinstance(raw_json, dict):
                    base_state = cls.model_validate(raw_json)
            except Exception:
                base_state = None

        goal_m = re.search(r"-\s*\*\*Goal:\*\*\s*(.+)", text)
        plan_m = re.search(r"-\s*\*\*Plan ID:\*\*\s*`([^`]+)`", text)
        owner_m = re.search(r"-\s*\*\*Owner:\*\*\s*(.+)", text)

        parsed_statuses: dict[str, TaskStatus] = {}
        parsed_titles: dict[str, tuple[str, str]] = {}
        task_line_re = re.compile(
            r"^-\s*(\[[ x~!F\-]\])\s*`([^`]+)`\s*\*\*\[([^\]]+)\]\*\*\s*\(P([0-2]),\s*`([^`]+)`[^)]*\):\s*(.+)$"
        )
        for raw_line in text.splitlines():
            m = task_line_re.match(raw_line.strip())
            if m:
                box, tid, role_val, _prio, status_val, title = m.groups()
                box_status = _CHECKBOX_TO_STATUS.get(box)
                if box_status is not None:
                    parsed_statuses[tid] = box_status
                else:
                    try:
                        parsed_statuses[tid] = TaskStatus(status_val)
                    except ValueError:
                        parsed_statuses[tid] = TaskStatus.PENDING
                parsed_titles[tid] = (role_val.strip(), title.strip())

        if base_state is not None:
            if goal_m:
                base_state.goal = goal_m.group(1).strip()
            for t in base_state.tasks:
                if t.task_id in parsed_statuses:
                    t.status = parsed_statuses[t.task_id]
                if t.task_id in parsed_titles:
                    _role_v, title_v = parsed_titles[t.task_id]
                    t.title = title_v
            return base_state

        tasks: List[TaskContract] = []
        for tid, st in parsed_statuses.items():
            role_val, title = parsed_titles[tid]
            try:
                role = SubAgentRole(role_val)
            except ValueError:
                role = SubAgentRole.ORCHESTRATOR
            tasks.append(
                TaskContract(
                    task_id=tid,
                    title=title,
                    role=role,
                    objective=title,
                    status=st,
                )
            )

        return cls(
            plan_id=plan_m.group(1).strip() if plan_m else "default-plan",
            goal=goal_m.group(1).strip() if goal_m else "TOS Team Plan",
            owner=owner_m.group(1).strip() if owner_m else "TOS Orchestrator",
            tasks=tasks,
        )

    def save_to_file(self, file_path: Path) -> None:
        """Persist TeamPlanState Markdown atomically to disk."""
        file_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = file_path.with_suffix(".md.tmp")
        tmp_path.write_text(self.to_markdown(), encoding="utf-8")
        tmp_path.replace(file_path)

    @classmethod
    def load_from_file(cls, file_path: Path) -> "TeamPlanState":
        """Load TeamPlanState from disk, returning a clean default state if missing."""
        if not file_path.is_file():
            return cls()
        return cls.from_markdown(file_path.read_text(encoding="utf-8"))
