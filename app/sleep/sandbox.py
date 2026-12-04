"""
Sleep Engine AST Security Gatekeeper, LoopGuard, Restricted Sandbox Executor,
Property-Based Boundary Tester, and Safe Host Data Loaders (`schedule.json`, `pricing_config.json`).
"""

from __future__ import annotations

import _strptime  # noqa: F401 - pre-import stdlib helper used internally by datetime.strptime()
import ast
import json
import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.logging_utils import get_logger, log_event
from app.security import safe_resolve_path

_LOGGER = get_logger("sleep.sandbox")

BASE_DIR = Path(__file__).resolve().parent.parent.parent

ALLOWED_IMPORTS = frozenset(
    {
        "json",
        "re",
        "math",
        "datetime",
        "collections",
        "itertools",
        "typing",
        "decimal",
        "statistics",
    }
)
_RUNTIME_STDLIB_HELPERS = frozenset({"_strptime"})

FORBIDDEN_IDENTIFIERS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "getattr",
        "setattr",
        "globals",
        "locals",
        "input",
    }
)

MAX_LOOP_OPERATIONS = 100_000
SANDBOX_TIMEOUT_SEC = 2.0
MAX_OUTPUT_CHARS = 32_768
MAX_POW_EXPONENT = 1000
MAX_POW_RESULT_BITS = 4096


class SecurityViolationError(Exception):
    """Raised when synthesized or stored Python code violates AST or sandbox rules."""


class SandboxExecutionLimitError(RuntimeError):
    """Raised when sandbox tool execution exceeds operation count, timeout, or output limits."""


def _safe_pow(base: Any, exp: Any, mod: Any = None) -> Any:
    """Bounded exponentiation helper blocking CPU/RAM exhaustion via huge pow() or **."""
    if not isinstance(exp, (int, float)) or isinstance(exp, bool):
        raise TypeError("Exponent must be numeric.")
    if mod is None:
        if abs(exp) > MAX_POW_EXPONENT:
            raise SandboxExecutionLimitError(
                f"ExponentLimitError: exponent {exp} exceeds safe limit {MAX_POW_EXPONENT}."
            )
        if isinstance(base, int) and isinstance(exp, int) and exp > 0 and abs(base) > 1:
            est_bits = abs(base).bit_length() * exp
            if est_bits > MAX_POW_RESULT_BITS:
                raise SandboxExecutionLimitError(
                    f"ExponentLimitError: integer power result would exceed {MAX_POW_RESULT_BITS} bits."
                )
        return pow(base, exp)

    if not isinstance(base, int) or not isinstance(exp, int) or not isinstance(mod, int):
        raise TypeError("3-argument pow() requires integer arguments.")
    if abs(exp) > 1_000_000 or mod.bit_length() > MAX_POW_RESULT_BITS:
        raise SandboxExecutionLimitError("ExponentLimitError: modular pow() exceeds safe operand bounds.")
    return pow(base, exp, mod)


_SANDBOX_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tos_sandbox")


def get_data_dir() -> Path:
    """Return active data root directory (supports TOS_DATA_DIR override for tests)."""
    return Path(os.getenv("TOS_DATA_DIR", str(BASE_DIR / "data")))


_SCHEDULE_CACHE: Dict[str, Any] = {"key": None, "items": []}
_PRICING_CACHE: Dict[str, Any] = {"key": None, "config": {}}


def invalidate_schedule_cache() -> None:
    """Invalidate schedule cache after ICS import or schedule updates."""
    _SCHEDULE_CACHE["key"] = None


def load_schedule_data() -> List[Dict[str, Any]]:
    """
    Host-side safe reader for data/schedule.json with mtime-invalidated cache
    (exposed to sandbox via get_schedule_data so tools never call open()).
    """
    candidates = [get_data_dir(), BASE_DIR / "data"]
    for data_dir in candidates:
        if not data_dir.exists():
            continue
        try:
            schedule_path = safe_resolve_path(data_dir, "schedule.json")
        except Exception as exc:
            log_event(_LOGGER, logging.WARNING, "schedule_path_resolve_failed", data_dir=str(data_dir), error=exc)
            continue
        if schedule_path.exists():
            try:
                stat = schedule_path.stat()
                cache_key = (str(schedule_path), stat.st_mtime_ns, stat.st_size)
                if _SCHEDULE_CACHE.get("key") == cache_key:
                    return list(_SCHEDULE_CACHE["items"])
                payload = json.loads(schedule_path.read_text(encoding="utf-8"))
                if isinstance(payload, list):
                    cleaned = [dict(item) for item in payload if isinstance(item, dict)]
                    _SCHEDULE_CACHE["key"] = cache_key
                    _SCHEDULE_CACHE["items"] = cleaned
                    return list(cleaned)
            except Exception as exc:
                log_event(_LOGGER, logging.WARNING, "schedule_json_load_failed", path=str(schedule_path), error=exc)
                return []
    return []


def load_pricing_config() -> Dict[str, Any]:
    """
    Host-side safe reader for data/pricing_config.json (EVN electricity, water,
    VN PIT tax brackets) exposed to sandbox tools via `get_pricing_config`.
    """
    candidates = [get_data_dir(), BASE_DIR / "data"]
    for data_dir in candidates:
        if not data_dir.exists():
            continue
        try:
            cfg_path = safe_resolve_path(data_dir, "pricing_config.json")
        except Exception as exc:
            log_event(_LOGGER, logging.WARNING, "pricing_path_resolve_failed", data_dir=str(data_dir), error=exc)
            continue
        if cfg_path.exists():
            try:
                stat = cfg_path.stat()
                cache_key = (str(cfg_path), stat.st_mtime_ns, stat.st_size)
                if _PRICING_CACHE.get("key") == cache_key:
                    return dict(_PRICING_CACHE["config"])
                payload = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    _PRICING_CACHE["key"] = cache_key
                    _PRICING_CACHE["config"] = payload
                    return dict(payload)
            except Exception as exc:
                log_event(_LOGGER, logging.WARNING, "pricing_json_load_failed", path=str(cfg_path), error=exc)
                return {}
    return {}


def _lazy_search_books_rag(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """Resolve app.book_rag.query_books lazily so tests and TOS_DATA_DIR overrides work cleanly."""
    from app.book_rag import query_books

    return query_books(*args, **kwargs)


def validate_ast_security(python_code: str) -> Tuple[bool, str]:
    """
    AST Security Gatekeeper:
      - Permits ONLY imports from ALLOWED_IMPORTS.
      - Blocks all identifiers/calls in FORBIDDEN_IDENTIFIERS.
      - Blocks any identifier or attribute starting with '__' (dunder access).
    Returns (is_safe, reason).
    """
    if not isinstance(python_code, str) or not python_code.strip():
        return False, "Empty Python source code."

    try:
        tree = ast.parse(python_code)
    except SyntaxError as exc:
        return False, f"SyntaxError during AST parsing: {exc}"

    has_function_def = False

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            has_function_def = True
            if node.name.startswith("__") or node.name in FORBIDDEN_IDENTIFIERS:
                return False, f"Forbidden function name: '{node.name}'"

        elif isinstance(node, ast.AsyncFunctionDef):
            return False, f"Async functions are not permitted in sandbox tools: '{node.name}'"

        elif isinstance(node, ast.Import):
            for alias in node.names:
                root_module = alias.name.split(".")[0]
                if root_module not in ALLOWED_IMPORTS:
                    return False, f"Disallowed import module: '{alias.name}'"

        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                return False, "Relative imports are forbidden."
            root_module = node.module.split(".")[0]
            if root_module not in ALLOWED_IMPORTS:
                return False, f"Disallowed from-import module: '{node.module}'"

        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_IDENTIFIERS:
                return False, f"Forbidden identifier: '{node.id}'"
            if node.id.startswith("__"):
                return False, f"Forbidden dunder identifier: '{node.id}'"

        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_IDENTIFIERS:
                return False, f"Forbidden attribute access: '{node.attr}'"
            if node.attr.startswith("__"):
                return False, f"Forbidden dunder attribute access: '{node.attr}'"

        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if (
                isinstance(node.right, ast.Constant)
                and isinstance(node.right.value, (int, float))
                and not isinstance(node.right.value, bool)
                and abs(node.right.value) > MAX_POW_EXPONENT
            ):
                return False, f"Exponent exceeds safe AST limit ({MAX_POW_EXPONENT})."

        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "pow"
            and len(node.args) == 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, (int, float))
            and not isinstance(node.args[1].value, bool)
            and abs(node.args[1].value) > MAX_POW_EXPONENT
        ):
            return False, f"pow() exponent exceeds safe AST limit ({MAX_POW_EXPONENT})."

    if not has_function_def:
        return False, "Tool code must define at least one Python function."

    return True, "AST security check passed."


def assert_ast_safe(python_code: str) -> None:
    """Validate python_code via AST Gatekeeper and raise SecurityViolationError if unsafe."""
    is_safe, reason = validate_ast_security(python_code)
    if not is_safe:
        raise SecurityViolationError(reason)


def _safe_import(
    name: str,
    globals_dict: Optional[Dict[str, Any]] = None,
    locals_dict: Optional[Dict[str, Any]] = None,
    fromlist: Tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    """Runtime import guard enforcing ALLOWED_IMPORTS inside restricted sandbox."""
    if level != 0:
        raise SecurityViolationError("Relative imports are forbidden in sandbox.")
    root_module = name.split(".")[0]
    if root_module not in ALLOWED_IMPORTS and name not in _RUNTIME_STDLIB_HELPERS:
        raise SecurityViolationError(f"Runtime import blocked: '{name}' is not in ALLOWED_IMPORTS.")
    return __import__(name, globals_dict, locals_dict, fromlist, level)


def _build_restricted_globals(guard_fn: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
    """Create a minimal, restricted __builtins__ namespace for sandbox execution."""
    safe_builtins: Dict[str, Any] = {
        "__import__": _safe_import,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "get_schedule_data": load_schedule_data,
        "get_pricing_config": load_pricing_config,
        "search_books_rag": _lazy_search_books_rag,
        "max": max,
        "min": min,
        "pow": _safe_pow,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "KeyError": KeyError,
        "ZeroDivisionError": ZeroDivisionError,
    }
    ns: Dict[str, Any] = {"__builtins__": safe_builtins, "_tos_pow": _safe_pow}
    if guard_fn is not None:
        def _tos_iter_guard(iterable: Any) -> Any:
            for item in iterable:
                guard_fn()
                yield item

        ns["_tos_guard"] = guard_fn
        ns["_tos_iter_guard"] = _tos_iter_guard
    else:
        ns["_tos_iter_guard"] = lambda iterable: iterable
    return ns


class _LoopGuardTransformer(ast.NodeTransformer):
    """Inject _tos_guard() calls into loops, comprehensions, function entries, and bound **."""

    @staticmethod
    def _make_guard_stmt() -> ast.Expr:
        return ast.Expr(
            value=ast.Call(
                func=ast.Name(id="_tos_guard", ctx=ast.Load()),
                args=[],
                keywords=[],
            )
        )

    def visit_For(self, node: ast.For) -> ast.AST:
        self.generic_visit(node)
        node.body.insert(0, self._make_guard_stmt())
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        self.generic_visit(node)
        node.body.insert(0, self._make_guard_stmt())
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body.insert(0, self._make_guard_stmt())
        return node

    def visit_comprehension(self, node: ast.comprehension) -> ast.AST:
        self.generic_visit(node)
        node.iter = ast.Call(
            func=ast.Name(id="_tos_iter_guard", ctx=ast.Load()),
            args=[node.iter],
            keywords=[],
        )
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            return ast.Call(
                func=ast.Name(id="_tos_pow", ctx=ast.Load()),
                args=[node.left, node.right],
                keywords=[],
            )
        return node


def _cap_sandbox_output(value: Any, max_chars: int = MAX_OUTPUT_CHARS) -> Any:
    """Cap output size from sandbox tools to prevent memory exhaustion."""
    if isinstance(value, str):
        if len(value) > max_chars:
            return value[:max_chars] + "... [TRUNCATED_OUTPUT]"
        return value
    if isinstance(value, list):
        capped: List[Any] = []
        total_len = 2
        for item in value[:500]:
            capped_item = _cap_sandbox_output(item, max_chars=max(512, max_chars // 4))
            item_len = len(str(capped_item)) + 2
            if total_len + item_len > max_chars:
                capped.append("... [TRUNCATED_OUTPUT]")
                break
            capped.append(capped_item)
            total_len += item_len
        if len(value) > 500 and (not capped or capped[-1] != "... [TRUNCATED_OUTPUT]"):
            capped.append("... [TRUNCATED_OUTPUT]")
        return capped
    if isinstance(value, dict):
        try:
            serialized = json.dumps(value, ensure_ascii=False, default=str)
        except Exception:
            serialized = str(value)
        if len(serialized) <= max_chars:
            return value
        trimmed: Dict[str, Any] = {}
        budget = max_chars
        for k, v in value.items():
            capped_v = _cap_sandbox_output(v, max_chars=max(512, max_chars // 4))
            cost = len(str(k)) + len(str(capped_v)) + 6
            if cost > budget and trimmed:
                trimmed["_truncated"] = True
                break
            trimmed[k] = capped_v
            budget -= cost
        return trimmed
    return value


_COMPILED_TOOL_CACHE: Dict[str, Any] = {}


def execute_in_sandbox(
    python_code: str,
    function_name: str,
    arguments: Dict[str, Any],
    timeout_sec: float = SANDBOX_TIMEOUT_SEC,
    max_ops: int = MAX_LOOP_OPERATIONS,
    max_output_chars: int = MAX_OUTPUT_CHARS,
) -> Any:
    """
    Compile AST-validated Python code (caching instrumented bytecode by source code) and
    invoke `function_name(**arguments)` inside a restricted globals sandbox with
    operation/iteration limit, execution timeout (~2.0s), and output size cap.
    """
    compiled = _COMPILED_TOOL_CACHE.get(python_code)
    if compiled is None:
        assert_ast_safe(python_code)
        tree = ast.parse(python_code)
        tree = _LoopGuardTransformer().visit(tree)
        ast.fix_missing_locations(tree)
        compiled = compile(tree, filename=f"<tos_sandbox:{function_name}>", mode="exec")
        if len(_COMPILED_TOOL_CACHE) >= 128:
            _COMPILED_TOOL_CACHE.clear()
        _COMPILED_TOOL_CACHE[python_code] = compiled

    deadline = time.monotonic() + max(0.05, float(timeout_sec))
    ops_state = {"count": 0}

    def _tos_guard() -> None:
        count = ops_state["count"] + 1
        ops_state["count"] = count
        if count > max_ops:
            raise SandboxExecutionLimitError(
                f"OperationLimitError: Tool '{function_name}' exceeded {max_ops} loop/call operations."
            )
        if (count & 63) == 0 and time.monotonic() > deadline:
            raise SandboxExecutionLimitError(
                f"ExecutionTimeoutError: Tool '{function_name}' exceeded {timeout_sec:.2f}s timeout."
            )

    def _run_target() -> Any:
        sandbox_ns = _build_restricted_globals(guard_fn=_tos_guard)
        exec(compiled, sandbox_ns, sandbox_ns)  # noqa: S102 - gated by AST & restricted builtins
        fn = sandbox_ns.get(function_name)
        if not callable(fn):
            raise ValueError(f"Function '{function_name}' was not defined in tool python_code.")
        return fn(**arguments)

    future = _SANDBOX_EXECUTOR.submit(_run_target)
    try:
        raw_result = future.result(timeout=max(0.05, float(timeout_sec)))
    except FuturesTimeoutError as exc:
        raise SandboxExecutionLimitError(
            f"ExecutionTimeoutError: Tool '{function_name}' exceeded {timeout_sec:.2f}s execution timeout."
        ) from exc

    return _cap_sandbox_output(raw_result, max_chars=max_output_chars)


def _outputs_match(actual: Any, expected: Any) -> bool:
    """Compare actual sandbox output against expected test output with float tolerance."""
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(actual), float(expected), rel_tol=1e-4, abs_tol=1e-4)

    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(expected.keys()) != set(actual.keys()):
            return False
        return all(_outputs_match(actual[k], expected[k]) for k in expected)

    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return False
        return all(_outputs_match(a, b) for a, b in zip(actual, expected))

    return actual == expected


def run_sandbox_unit_tests(
    python_code: str,
    tool_name: str,
    test_cases: List[Dict[str, Any]],
) -> Tuple[bool, str]:
    """Run all test_cases against tool_name in the restricted sandbox."""
    if not isinstance(test_cases, list) or len(test_cases) < 2:
        return False, "AssertionError: At least 2 test_cases are required to verify synthesized tool."

    try:
        assert_ast_safe(python_code)
    except SecurityViolationError as exc:
        return False, f"SecurityViolationError: {exc}"

    for idx, case in enumerate(test_cases, start=1):
        test_input = case.get("input") if isinstance(case, dict) else None
        if not isinstance(test_input, dict):
            return False, f"ValueError at test_case #{idx}: missing dict 'input'."
        if "expected_output" not in case:
            return False, f"ValueError at test_case #{idx}: missing 'expected_output'."
        expected = case["expected_output"]
        try:
            actual = execute_in_sandbox(python_code, tool_name, test_input)
        except Exception as exc:
            return (
                False,
                f"RuntimeError ({type(exc).__name__}) at test_case #{idx} "
                f"(input={test_input!r}): {exc}",
            )

        if not _outputs_match(actual, expected):
            return (
                False,
                f"AssertionError at test_case #{idx} (input={test_input!r}): "
                f"expected {expected!r}, got {actual!r}.",
            )

    return True, f"All {len(test_cases)} unit tests passed in restricted sandbox."


def run_property_boundary_tests(
    python_code: str,
    tool_name: str,
    parameters_schema: Dict[str, Any],
) -> Tuple[bool, str]:
    """
    Property-Based Boundary Tester:
      Synthesize zero, negative, and tiny positive boundary argument sets from
      `parameters_schema` and run inside the restricted sandbox.
    """
    props = parameters_schema.get("properties", parameters_schema)
    if not isinstance(props, dict) or not props:
        return True, "No schema properties for boundary testing."

    def _build_val(k: str, spec: Any, variant: str) -> Any:
        t = str(spec.get("type", "number")).lower() if isinstance(spec, dict) else "number"
        if t == "integer":
            return {"zero": 0, "neg": -1, "tiny": 1}[variant]
        if t == "number":
            return {"zero": 0.0, "neg": -1.0, "tiny": 0.001}[variant]
        if t == "boolean":
            return {"zero": False, "neg": False, "tiny": True}[variant]
        if t == "array":
            return {"zero": [], "neg": [0.0], "tiny": [1.0, 2.0]}[variant]
        if t == "string":
            if "date" in k.lower():
                return {"zero": "", "neg": "2026-01-01", "tiny": "2026-01-02"}[variant]
            return {"zero": "", "neg": "abc", "tiny": "TOS Agent test"}[variant]
        return {"zero": 0, "neg": -1, "tiny": 1}[variant]

    for variant in ("zero", "neg", "tiny"):
        args = {k: _build_val(k, spec, variant) for k, spec in props.items()}
        try:
            execute_in_sandbox(python_code, tool_name, args, timeout_sec=1.0, max_ops=50_000)
        except ValueError:
            continue
        except Exception as exc:
            return (
                False,
                f"BoundaryTestError ({type(exc).__name__}) on variant='{variant}' "
                f"(input={args!r}): {exc}",
            )

    return True, "Property-based boundary tests passed (zero/neg/tiny)."
