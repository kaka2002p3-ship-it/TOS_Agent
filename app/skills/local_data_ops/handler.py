"""
Domain Skill 3: `local_data_ops` (100% Offline Sensitive Tabular Analysis).
Reads `.csv`, `.xlsx`, or `.json` files on the HOST side strictly inside safe directories
via `safe_resolve_path`, then executes untrusted/synthesized Python analytics code inside
`IsolatedRunner` (AST Security Gatekeeper + killable `-I` subprocess).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import openpyxl

from app.core.isolated_runner import IsolatedRunner
from app.security import safe_resolve_path
from app.skills.base import BaseSkill
from app.sleep.sandbox import get_data_dir

_MAX_TABULAR_ROWS = 5000
_ALLOWED_SUBDIRS = frozenset({"uploads", "datasets", "workspace", "."})


class LocalDataOpsSkill(BaseSkill):
    """Offline tabular analyzer isolating host file I/O from sandbox computation."""

    def __init__(self, skill_dir: Path) -> None:
        super().__init__(skill_dir)
        self.runner = IsolatedRunner()

    @staticmethod
    def _resolve_tabular_file(file_name: str, base_subdir: str = "uploads") -> Path:
        clean_sub = str(base_subdir or "uploads").strip().strip("/\\")
        if clean_sub not in _ALLOWED_SUBDIRS or ".." in clean_sub:
            raise ValueError(f"Security violation: base_subdir '{base_subdir}' is not permitted.")
        data_root = get_data_dir()
        base_dir = data_root if clean_sub == "." else (data_root / clean_sub)
        base_dir.mkdir(parents=True, exist_ok=True)
        resolved = safe_resolve_path(base_dir, file_name)
        if not resolved.is_file():
            raise FileNotFoundError(f"Tabular file '{file_name}' not found under '{clean_sub}'.")
        return resolved

    @staticmethod
    def _host_load_rows(file_path: Path) -> List[Dict[str, Any]]:
        ext = file_path.suffix.lower()
        if ext == ".csv":
            with file_path.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                rows = []
                for idx, row in enumerate(reader):
                    if idx >= _MAX_TABULAR_ROWS:
                        break
                    rows.append({str(k): v for k, v in row.items() if k is not None})
                return rows

        if ext == ".json":
            raw = json.loads(file_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [dict(item) if isinstance(item, dict) else {"value": item} for item in raw[:_MAX_TABULAR_ROWS]]
            if isinstance(raw, dict):
                return [raw]
            return [{"value": raw}]

        if ext == ".xlsx":
            wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
            try:
                ws = wb.active
                it = ws.iter_rows(values_only=True)
                header_raw = next(it, None)
                if header_raw is None:
                    return []
                headers = [str(col).strip() if col is not None else f"col_{i}" for i, col in enumerate(header_raw)]
                rows: List[Dict[str, Any]] = []
                for idx, vals in enumerate(it):
                    if idx >= _MAX_TABULAR_ROWS:
                        break
                    row_dict = {
                        headers[i]: (vals[i] if i < len(vals) else None)
                        for i in range(len(headers))
                    }
                    rows.append(row_dict)
                return rows
            finally:
                wb.close()

        raise ValueError(f"Unsupported tabular file extension '{ext}'. Allowed: .csv, .xlsx, .json.")

    def _analyze_tabular_file(
        self,
        file_name: str,
        analysis_code: str,
        function_name: str = "analyze",
        base_subdir: str = "uploads",
    ) -> Dict[str, Any]:
        target_path = self._resolve_tabular_file(file_name=file_name, base_subdir=base_subdir)
        rows = self._host_load_rows(target_path)
        run_res = self.runner.run_python_code(
            python_code=analysis_code,
            function_name=function_name or "analyze",
            arguments={"rows": rows},
            timeout_sec=4.0,
        )
        return {
            "ok": run_res.ok,
            "file_name": target_path.name,
            "rows_loaded": len(rows),
            "result": run_res.result,
            "duration_ms": run_res.duration_ms,
            "timed_out": run_res.timed_out,
            "failure": run_res.failure.model_dump(mode="json") if run_res.failure else None,
        }

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch local_data_ops tools cleanly."""
        args = dict(arguments or {})
        if tool_name == "analyze_tabular_file":
            return self._analyze_tabular_file(
                file_name=str(args.get("file_name", "")),
                analysis_code=str(args.get("analysis_code", "")),
                function_name=str(args.get("function_name", "analyze")),
                base_subdir=str(args.get("base_subdir", "uploads")),
            )
        raise ValueError(f"Unknown tool '{tool_name}' in skill '{self.name}'.")
