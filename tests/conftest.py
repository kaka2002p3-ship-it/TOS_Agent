"""Shared pytest fixtures for TOS Agent modular test suites."""

from pathlib import Path

import pytest


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate TOS_DATA_DIR and disable live Ollama calls for deterministic fast testing."""
    data_dir = tmp_path / "data"
    (data_dir / "wake_traces").mkdir(parents=True, exist_ok=True)
    (data_dir / "tool_registry").mkdir(parents=True, exist_ok=True)
    (data_dir / "datasets").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TOS_DATA_DIR", str(data_dir))
    monkeypatch.setenv("TOS_API_KEY", "test-tos-key-999")
    monkeypatch.setenv("TOS_DISABLE_OLLAMA", "1")
    return data_dir
