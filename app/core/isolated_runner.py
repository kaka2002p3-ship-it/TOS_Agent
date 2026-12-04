"""
Isolated Subprocess Sandbox Runner for TOS_Agent.
Connects directly to `app.sleep.sandbox.validate_ast_security` before spawning
an isolated child interpreter (`python -I`) that can be terminated cleanly on
timeout, plus a strict argv-whitelisted diagnostic command runner (`shell=False`).
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

from app.contracts.runtime_contracts import IsolatedRunResult, RedactedFailure, sanitize_failure_text
from app.logging_utils import get_logger, log_event
from app.sleep.sandbox import (
    ALLOWED_IMPORTS,
    MAX_LOOP_OPERATIONS,
    MAX_OUTPUT_CHARS,
    SANDBOX_TIMEOUT_SEC,
    validate_ast_security,
)

_LOGGER = get_logger("core.isolated_runner")
BASE_DIR = Path(__file__).resolve().parent.parent.parent

_SUBPROCESS_DRIVER = r"""
import ast, json, math, sys, time

ALLOWED_IMPORTS = frozenset({
    "json", "re", "math", "datetime", "collections",
    "itertools", "typing", "decimal", "statistics",
})
_RUNTIME_HELPERS = frozenset({"_strptime"})
MAX_POW_EXP = 1000
MAX_POW_BITS = 4096

def _safe_pow(base, exp, mod=None):
    if not isinstance(exp, (int, float)) or isinstance(exp, bool):
        raise TypeError("Exponent must be numeric.")
    if mod is None:
        if abs(exp) > MAX_POW_EXP:
            raise RuntimeError(f"ExponentLimitError: {exp} > {MAX_POW_EXP}")
        if isinstance(base, int) and isinstance(exp, int) and exp > 0 and abs(base) > 1:
            if abs(base).bit_length() * exp > MAX_POW_BITS:
                raise RuntimeError("ExponentLimitError: result exceeds bit limit.")
        return pow(base, exp)
    if not isinstance(base, int) or not isinstance(exp, int) or not isinstance(mod, int):
        raise TypeError("3-arg pow() requires integers.")
    return pow(base, exp, mod)

class _GuardTransformer(ast.NodeTransformer):
    @staticmethod
    def _stmt():
        return ast.Expr(value=ast.Call(func=ast.Name(id="_tos_guard", ctx=ast.Load()), args=[], keywords=[]))

    def visit_For(self, node):
        self.generic_visit(node)
        node.body.insert(0, self._stmt())
        return node

    def visit_While(self, node):
        self.generic_visit(node)
        node.body.insert(0, self._stmt())
        return node

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        node.body.insert(0, self._stmt())
        return node

    def visit_comprehension(self, node):
        self.generic_visit(node)
        node.iter = ast.Call(func=ast.Name(id="_tos_iter_guard", ctx=ast.Load()), args=[node.iter], keywords=[])
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            return ast.Call(func=ast.Name(id="_tos_pow", ctx=ast.Load()), args=[node.left, node.right], keywords=[])
        return node

def _safe_import(name, globals_d=None, locals_d=None, fromlist=(), level=0):
    if level != 0:
        raise RuntimeError("Relative imports are forbidden.")
    root = name.split(".")[0]
    if root not in ALLOWED_IMPORTS and name not in _RUNTIME_HELPERS:
        raise RuntimeError(f"Import blocked: {name}")
    return __import__(name, globals_d, locals_d, fromlist, level)

def main():
    payload = json.loads(sys.stdin.read())
    code = payload["python_code"]
    fn_name = payload["function_name"]
    args = payload.get("arguments") or {}
    max_ops = int(payload.get("max_ops", 100000))
    timeout_sec = float(payload.get("timeout_sec", 3.0))

    tree = ast.parse(code)
    tree = _GuardTransformer().visit(tree)
    ast.fix_missing_locations(tree)
    compiled = compile(tree, filename="<isolated_sandbox>", mode="exec")

    ops = {"n": 0}
    deadline = time.monotonic() + max(0.05, timeout_sec)

    def _tos_guard():
        ops["n"] += 1
        if ops["n"] > max_ops:
            raise RuntimeError(f"OperationLimitError: exceeded {max_ops}")
        if (ops["n"] & 63) == 0 and time.monotonic() > deadline:
            raise RuntimeError("ExecutionTimeoutError")

    def _tos_iter_guard(it):
        for item in it:
            _tos_guard()
            yield item

    builtins = {
        "__import__": _safe_import,
        "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
        "enumerate": enumerate, "float": float, "int": int, "isinstance": isinstance,
        "len": len, "list": list, "max": max, "min": min, "pow": _safe_pow,
        "range": range, "round": round, "set": set, "sorted": sorted,
        "str": str, "sum": sum, "tuple": tuple, "zip": zip,
        "Exception": Exception, "ValueError": ValueError,
        "TypeError": TypeError, "KeyError": KeyError, "ZeroDivisionError": ZeroDivisionError,
    }
    ns = {"__builtins__": builtins, "_tos_guard": _tos_guard, "_tos_iter_guard": _tos_iter_guard, "_tos_pow": _safe_pow}
    exec(compiled, ns, ns)
    fn = ns.get(fn_name)
    if not callable(fn):
        raise ValueError(f"Function '{fn_name}' not defined.")
    res = fn(**args)
    out = json.dumps({"ok": True, "result": res}, ensure_ascii=False, default=str)
    if len(out) > 32768:
        out = json.dumps({"ok": True, "result": out[:32000] + "... [TRUNCATED]"}, ensure_ascii=False)
    sys.stdout.write(out)

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.stderr.write(f"{type(exc).__name__}: {exc}")
        sys.exit(2)
"""


def redact_failure(
    raw_message: str,
    error_type: str = "ExecutionError",
    hint: Optional[str] = None,
) -> RedactedFailure:
    """Create a sanitized RedactedFailure safe to return to LLM reasoning loops."""
    return RedactedFailure.from_raw(raw_message=raw_message, error_type=error_type, hint=hint)


class IsolatedRunner:
    """
    Executes AST-verified Python code inside an isolated `-I` child Python interpreter,
    and executes read-only diagnostic tools strictly against an argv allowlist (`shell=False`).
    """

    ALLOWED_DIAGNOSTIC_MODES = frozenset({"ruff", "pytest", "py_compile"})

    def __init__(self, project_root: Optional[Path] = None) -> None:
        self.project_root = (project_root or BASE_DIR).resolve()

    def run_python_code(
        self,
        python_code: str,
        function_name: str,
        arguments: Dict[str, Any],
        timeout_sec: float = SANDBOX_TIMEOUT_SEC + 1.0,
        max_ops: int = MAX_LOOP_OPERATIONS,
    ) -> IsolatedRunResult:
        """
        1. Run full AST Gatekeeper (`app.sleep.sandbox.validate_ast_security`).
        2. Execute inside isolated `python -I` child process with hard kill on timeout.
        """
        is_safe, reason = validate_ast_security(python_code)
        if not is_safe:
            log_event(_LOGGER, logging.WARNING, "isolated_runner_ast_blocked", reason=reason)
            return IsolatedRunResult(
                ok=False,
                exit_code=1,
                failure=redact_failure(
                    reason,
                    error_type="SecurityViolationError",
                    hint=f"Chỉ dùng các module được phép ({', '.join(sorted(ALLOWED_IMPORTS))}) và hàm thuần túy.",
                ),
            )

        payload_json = json.dumps(
            {
                "python_code": python_code,
                "function_name": function_name,
                "arguments": arguments,
                "max_ops": int(max_ops),
                "timeout_sec": float(timeout_sec),
            },
            ensure_ascii=False,
            default=str,
        )
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _SUBPROCESS_DRIVER],
                input=payload_json,
                text=True,
                encoding="utf-8",
                capture_output=True,
                timeout=max(0.2, float(timeout_sec)),
                shell=False,
                cwd=str(self.project_root),
            )
        except subprocess.TimeoutExpired:
            dur = round((time.perf_counter() - t0) * 1000.0, 2)
            log_event(_LOGGER, logging.WARNING, "isolated_runner_timeout", function_name=function_name, timeout_sec=timeout_sec)
            return IsolatedRunResult(
                ok=False,
                exit_code=-1,
                duration_ms=dur,
                timed_out=True,
                failure=redact_failure(
                    f"Isolated process exceeded {timeout_sec:.1f}s timeout and was killed.",
                    error_type="ExecutionTimeoutError",
                    hint="Giảm số vòng lặp hoặc kích thước tập dữ liệu đầu vào.",
                ),
            )

        dur = round((time.perf_counter() - t0) * 1000.0, 2)
        if proc.returncode != 0:
            err_msg = sanitize_failure_text(proc.stderr or proc.stdout or f"Exit code {proc.returncode}")
            return IsolatedRunResult(
                ok=False,
                exit_code=int(proc.returncode),
                stdout=sanitize_failure_text(proc.stdout)[:2000],
                stderr=err_msg[:2000],
                duration_ms=dur,
                failure=redact_failure(err_msg, error_type="SandboxRuntimeError"),
            )

        try:
            parsed = json.loads(proc.stdout or "{}")
        except json.JSONDecodeError as exc:
            return IsolatedRunResult(
                ok=False,
                exit_code=proc.returncode,
                stdout=sanitize_failure_text(proc.stdout)[:1000],
                duration_ms=dur,
                failure=redact_failure(str(exc), error_type="OutputParseError"),
            )

        return IsolatedRunResult(
            ok=True,
            exit_code=0,
            stdout=sanitize_failure_text(proc.stdout)[:MAX_OUTPUT_CHARS],
            result=parsed.get("result"),
            duration_ms=dur,
        )

    def _resolve_target_inside_root(self, rel_target: str) -> Path:
        raw = str(rel_target or "app").strip()
        if "\x00" in raw or raw.startswith("-") or ".." in Path(raw).parts:
            raise ValueError(f"Unsafe target path '{raw}'.")
        candidate = (self.project_root / raw).resolve()
        if not candidate.is_relative_to(self.project_root):
            raise ValueError(f"Target path escapes project root: '{raw}'.")
        if not candidate.exists():
            raise ValueError(f"Target path does not exist: '{raw}'.")
        return candidate

    def run_whitelisted_diagnostic(
        self,
        command: str,
        target: str = "app",
        timeout_sec: float = 20.0,
    ) -> IsolatedRunResult:
        """
        Run a read-only diagnostic check (`ruff`, `pytest`, `py_compile`) strictly
        without a shell (`shell=False`) and scoped inside project_root.
        """
        cmd_key = str(command or "").strip().lower()
        if cmd_key not in self.ALLOWED_DIAGNOSTIC_MODES:
            return IsolatedRunResult(
                ok=False,
                exit_code=1,
                failure=redact_failure(
                    f"Command '{command}' is not in ALLOWED_DIAGNOSTIC_MODES {sorted(self.ALLOWED_DIAGNOSTIC_MODES)}.",
                    error_type="SecurityViolationError",
                    hint="Chỉ dùng 'ruff', 'pytest' hoặc 'py_compile'.",
                ),
            )

        try:
            resolved_target = self._resolve_target_inside_root(target)
        except ValueError as exc:
            return IsolatedRunResult(
                ok=False,
                exit_code=1,
                failure=redact_failure(str(exc), error_type="SecurityViolationError"),
            )

        rel_str = str(resolved_target.relative_to(self.project_root)) if resolved_target != self.project_root else "."
        if cmd_key == "ruff":
            argv = [sys.executable, "-m", "ruff", "check", rel_str]
        elif cmd_key == "pytest":
            argv = [sys.executable, "-m", "pytest", "-q", rel_str]
        else:
            if resolved_target.is_dir():
                py_files = [str(p.relative_to(self.project_root)) for p in sorted(resolved_target.rglob("*.py"))[:30]]
                if not py_files:
                    return IsolatedRunResult(ok=True, exit_code=0, stdout="No .py files to compile.")
                argv = [sys.executable, "-m", "py_compile", *py_files]
            else:
                argv = [sys.executable, "-m", "py_compile", rel_str]

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                argv,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=max(1.0, min(45.0, float(timeout_sec))),
                shell=False,
                cwd=str(self.project_root),
            )
        except subprocess.TimeoutExpired:
            dur = round((time.perf_counter() - t0) * 1000.0, 2)
            return IsolatedRunResult(
                ok=False,
                exit_code=-1,
                duration_ms=dur,
                timed_out=True,
                failure=redact_failure(f"Diagnostic '{cmd_key}' timed out.", error_type="ExecutionTimeoutError"),
            )

        dur = round((time.perf_counter() - t0) * 1000.0, 2)
        safe_out = sanitize_failure_text(proc.stdout)[:4000]
        safe_err = sanitize_failure_text(proc.stderr)[:2000]
        if proc.returncode != 0:
            return IsolatedRunResult(
                ok=False,
                exit_code=int(proc.returncode),
                stdout=safe_out,
                stderr=safe_err,
                duration_ms=dur,
                failure=redact_failure(safe_err or safe_out or "Diagnostic check reported issues.", error_type="DiagnosticFailure"),
            )
        return IsolatedRunResult(
            ok=True,
            exit_code=0,
            stdout=safe_out or "Diagnostic passed.",
            stderr=safe_err,
            duration_ms=dur,
        )
