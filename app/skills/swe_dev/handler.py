"""
Domain Skill 1: `swe_dev` (Local Software Engineering & DevOps).
All read/patch/diagnostic operations enforce strict path scoping inside `BASE_DIR`,
AST syntax validation, unified diff preview, and ApprovalQueue gating before any disk write.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.approval_queue import ApprovalQueue
from app.core.isolated_runner import IsolatedRunner
from app.skills.base import BaseSkill

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
_SKIP_DIRS = frozenset({".venv", ".git", "__pycache__", ".pytest_cache", "outputs", "_kaggle_v3_dl", "node_modules"})
_FORBIDDEN_FILES = frozenset({".env", ".env.local", "id_rsa", "id_ed25519"})


class SWEDevSkill(BaseSkill):
    """Safe software inspection, AST-checked patch proposal, and whitelisted diagnostics."""

    def __init__(self, skill_dir: Path, project_root: Optional[Path] = None) -> None:
        super().__init__(skill_dir)
        self.project_root = (project_root or BASE_DIR).resolve()
        self.runner = IsolatedRunner(project_root=self.project_root)

    def _safe_repo_path(self, rel_path: str, must_exist: bool = True) -> Path:
        raw = str(rel_path or "").strip()
        if not raw or "\x00" in raw or ".." in Path(raw).parts or Path(raw).is_absolute():
            raise ValueError(f"Security violation: unsafe relative path '{raw}'.")
        resolved = (self.project_root / raw).resolve()
        if not resolved.is_relative_to(self.project_root):
            raise ValueError(f"Security violation: path escapes repository root '{raw}'.")
        if resolved.name.lower() in _FORBIDDEN_FILES or resolved.suffix.lower() in {".pem", ".key"}:
            raise ValueError(f"Security violation: access to protected file '{resolved.name}' is denied.")
        if must_exist and not resolved.exists():
            raise FileNotFoundError(f"File or directory not found: '{raw}'.")
        return resolved

    def _scan_project_tree(
        self,
        subdir: str = "app",
        max_depth: int = 3,
        max_entries: int = 120,
    ) -> Dict[str, Any]:
        root_target = self._safe_repo_path(subdir or ".", must_exist=True)
        depth_lim = max(1, min(6, int(max_depth)))
        entry_lim = max(1, min(300, int(max_entries)))
        entries: List[str] = []

        for current_root, dirs, files in os.walk(root_target):
            cur_path = Path(current_root)
            rel_parts = cur_path.relative_to(root_target).parts
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
            if len(rel_parts) >= depth_lim:
                dirs[:] = []
            for f in sorted(files):
                rel = (cur_path / f).relative_to(self.project_root).as_posix()
                entries.append(rel)
                if len(entries) >= entry_lim:
                    return {"ok": True, "subdir": subdir, "count": len(entries), "truncated": True, "files": entries}
        return {"ok": True, "subdir": subdir, "count": len(entries), "truncated": False, "files": entries}

    def _read_file_chunk(
        self,
        rel_path: str,
        start_line: int = 1,
        end_line: int = 120,
    ) -> Dict[str, Any]:
        target = self._safe_repo_path(rel_path, must_exist=True)
        if not target.is_file():
            raise ValueError(f"Path '{rel_path}' is not a regular file.")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        start = max(1, int(start_line))
        end = min(total, max(start, min(int(end_line), start + 199)))
        snippet = "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(start, end + 1))
        return {
            "ok": True,
            "rel_path": target.relative_to(self.project_root).as_posix(),
            "start_line": start,
            "end_line": end,
            "total_lines": total,
            "content": snippet,
        }

    def _propose_code_patch(
        self,
        rel_path: str,
        target_snippet: str,
        replacement_snippet: str,
        reason: str = "",
    ) -> Dict[str, Any]:
        target = self._safe_repo_path(rel_path, must_exist=True)
        if not target.is_file():
            raise ValueError(f"Path '{rel_path}' is not a regular file.")
        original = target.read_text(encoding="utf-8")
        if not target_snippet or target_snippet not in original:
            raise ValueError(f"target_snippet not found verbatim in '{rel_path}'.")
        patched = original.replace(target_snippet, replacement_snippet, 1)

        if target.suffix.lower() == ".py":
            try:
                ast.parse(patched)
            except SyntaxError as exc:
                raise ValueError(f"Patched Python code failed AST syntax validation: {exc}") from exc

        base_sha256 = hashlib.sha256(original.encode("utf-8")).hexdigest()
        rel_posix = target.relative_to(self.project_root).as_posix()
        diff_lines = list(
            difflib.unified_diff(
                original.splitlines(),
                patched.splitlines(),
                fromfile=f"a/{rel_posix}",
                tofile=f"b/{rel_posix}",
                lineterm="",
            )
        )
        diff_text = "\n".join(diff_lines)
        queue = ApprovalQueue(project_root=self.project_root)
        ticket = queue.create_ticket(
            action_type="code_patch",
            summary=reason.strip() or f"Đề xuất sửa {rel_posix}",
            target_path=rel_posix,
            diff_preview=diff_text[:4000],
            payload={
                "target_rel_path": rel_posix,
                "new_content": patched,
                "base_sha256": base_sha256,
            },
        )
        return {
            "ok": True,
            "queued_for_approval": True,
            "ticket_id": ticket.ticket_id,
            "status": ticket.status.value,
            "target_path": rel_posix,
            "diff_preview": diff_text,
        }

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch swe_dev tools safely."""
        args = dict(arguments or {})
        if tool_name == "scan_project_tree":
            return self._scan_project_tree(
                subdir=str(args.get("subdir", "app")),
                max_depth=int(args.get("max_depth", 3)),
                max_entries=int(args.get("max_entries", 120)),
            )
        if tool_name == "read_file_chunk":
            return self._read_file_chunk(
                rel_path=str(args.get("rel_path", "")),
                start_line=int(args.get("start_line", 1)),
                end_line=int(args.get("end_line", 120)),
            )
        if tool_name == "propose_code_patch":
            return self._propose_code_patch(
                rel_path=str(args.get("rel_path", "")),
                target_snippet=str(args.get("target_snippet", "")),
                replacement_snippet=str(args.get("replacement_snippet", "")),
                reason=str(args.get("reason", "")),
            )
        if tool_name == "run_safe_diagnostic":
            run_res = self.runner.run_whitelisted_diagnostic(
                command=str(args.get("command", "ruff")),
                target=str(args.get("target", "app")),
            )
            return run_res.model_dump(mode="json")
        raise ValueError(f"Unknown tool '{tool_name}' in skill '{self.name}'.")
