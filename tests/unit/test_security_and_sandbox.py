"""Modular unit tests for 3-layer security, ephemeral file tokens, and sandbox guards."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from app.security import (
    create_ephemeral_file_token,
    mask_sensitive_data,
    safe_resolve_path,
    verify_ephemeral_file_token,
)
from app.sleep.sandbox import (
    SandboxExecutionLimitError,
    execute_in_sandbox,
    validate_ast_security,
)


def test_ephemeral_file_token_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOS_API_KEY", "unit-secret-key")
    tok = create_ephemeral_file_token("Textbook.pdf", ttl_seconds=60)
    assert verify_ephemeral_file_token(tok, "Textbook.pdf") is True
    assert verify_ephemeral_file_token(tok, "Other.pdf") is False
    assert verify_ephemeral_file_token("invalid.token", "Textbook.pdf") is False

    exp_ts = int(time.time()) - 5
    old_tok = f"{exp_ts}.0000"
    assert verify_ephemeral_file_token(old_tok, "Textbook.pdf") is False


def test_pii_and_path_traversal_guards(tmp_path: Path) -> None:
    raw = "SDT: 0912345678, CCCD: 079123456789, STK: 19034567890123"
    masked = mask_sensitive_data(raw)
    assert "[MASKED_PHONE]" in masked
    assert "[MASKED_CCCD]" in masked
    assert "[MASKED_BANK_ACCOUNT]" in masked
    with pytest.raises(ValueError):
        safe_resolve_path(tmp_path, "../../etc/passwd")


def test_ast_and_comprehension_dos_guards() -> None:
    assert validate_ast_security("import subprocess\ndef f(): return 1\n")[0] is False
    assert validate_ast_security("def f(): return 5 ** 2000\n")[0] is False
    code = "def f(n: int) -> int:\n    return len({i for i in range(n)})\n"
    assert execute_in_sandbox(code, "f", {"n": 15}) == 15
    with pytest.raises(SandboxExecutionLimitError):
        execute_in_sandbox(code, "f", {"n": 100_000}, max_ops=1000)
