"""
Structured Logging Utility for TOS Agent (`tos.*` logger hierarchy).
Provides lightweight structured event logging with automatic PII masking.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from app.security import mask_sensitive_data

_ROOT_LOGGER_NAME = "tos"
_CONFIGURED = False


def get_logger(name: str = _ROOT_LOGGER_NAME) -> logging.Logger:
    """Return a configured child logger under the `tos` namespace."""
    global _CONFIGURED
    root = logging.getLogger(_ROOT_LOGGER_NAME)
    if not _CONFIGURED:
        if not root.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(
                logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
            )
            root.addHandler(handler)
        level_name = os.getenv("TOS_LOG_LEVEL", "INFO").strip().upper()
        root.setLevel(getattr(logging, level_name, logging.INFO))
        _CONFIGURED = True

    if name == _ROOT_LOGGER_NAME or name.startswith(f"{_ROOT_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{name}")


def log_event(
    logger: logging.Logger,
    level: int,
    event: str,
    **fields: Any,
) -> None:
    """Emit a structured log record with automatic PII masking on string payloads."""
    safe_fields = {}
    for k, v in fields.items():
        if isinstance(v, Exception):
            safe_fields[k] = f"{type(v).__name__}: {mask_sensitive_data(str(v))}"
        elif isinstance(v, str):
            safe_fields[k] = mask_sensitive_data(v)
        else:
            safe_fields[k] = v
    payload = {"event": event, **safe_fields}
    logger.log(level, json.dumps(payload, ensure_ascii=False, default=str))
