"""
logging.py: Structured JSON logging with request/thread context correlation and secret redaction.
"""

from __future__ import annotations

import contextvars
from datetime import datetime, timezone
import json
import logging
import re
from typing import Any, Dict, Optional

_REQUEST_ID_CTX: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("evidenceflow_request_id", default=None)
_THREAD_ID_CTX: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("evidenceflow_thread_id", default=None)

_SECRET_FIELD_RE = re.compile(r"(?:api[_-]?key|password|passwd|secret|authorization|token|dsn)", re.IGNORECASE)
_QUERY_FIELD_RE = re.compile(r"^(?:query|question|prompt|user_query|draft_answer|answer)$", re.IGNORECASE)
_GOOGLE_KEY_RE = re.compile(r"AIza[0-9A-Za-z_-]{20,}")
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_KV_SECRET_RE = re.compile(
    r"(\b(?:api[_-]?key|password|passwd|secret|auth_token|access_token|bearer_token|sentry_dsn)\b\s*[:=]\s*['\"]?)([^\s'\",;}{]+)",
    re.IGNORECASE,
)
_URI_CRED_RE = re.compile(r"(://[^:\s/]*:)([^@\s/]+)(@)")

_STANDARD_RECORD_ATTRS = frozenset({
    "args", "asctime", "created", "exc_info", "exc_text", "filename", "funcName",
    "levelname", "levelno", "lineno", "module", "msecs", "message", "msg", "name",
    "pathname", "process", "processName", "relativeCreated", "stack_info", "thread",
    "threadName", "taskName",
})


def set_log_context(*, request_id: Optional[str] = None, thread_id: Optional[str] = None) -> tuple[Any, Any]:
    """Binds request_id and thread_id into contextvars for downstream structured logs."""
    tok_req = _REQUEST_ID_CTX.set(request_id)
    tok_thr = _THREAD_ID_CTX.set(thread_id)
    return tok_req, tok_thr


def reset_log_context(tokens: tuple[Any, Any]) -> None:
    """Restores previous log contextvar tokens."""
    tok_req, tok_thr = tokens
    _REQUEST_ID_CTX.reset(tok_req)
    _THREAD_ID_CTX.reset(tok_thr)


def get_request_id() -> Optional[str]:
    """Returns the current request_id from contextvars, if any."""
    return _REQUEST_ID_CTX.get()


def format_query_for_log(query: str, max_chars: int = 50, allow_query_text: Optional[bool] = None) -> str:
    """Returns a truncated query preview when query logging is enabled, or a length-only placeholder."""
    if allow_query_text is None:
        try:
            from evidenceflow.config import get_settings
            allow_query_text = get_settings().should_log_query_text()
        except Exception:
            allow_query_text = False
    clean = str(query or "")
    if not allow_query_text:
        return f"[redacted len={len(clean)}]"
    return clean[:max_chars]


def redact_sensitive_value(value: Any, key_name: str = "", *, redact_query_fields: bool = False) -> Any:
    """Redacts secrets, passwords, API keys, bearer tokens, URI passwords, and optionally query fields."""
    if redact_query_fields and key_name and _QUERY_FIELD_RE.match(key_name):
        return "[REDACTED]"
    if key_name and _SECRET_FIELD_RE.search(key_name) and "token" not in key_name.lower():
        return "[REDACTED]"
    if key_name and key_name.lower() in {"token", "auth_token", "access_token", "bearer_token", "api_key_token"}:
        return "[REDACTED]"
    if isinstance(value, str):
        cleaned = _GOOGLE_KEY_RE.sub("[REDACTED_API_KEY]", value)
        cleaned = _BEARER_RE.sub(r"\1[REDACTED]", cleaned)
        cleaned = _KV_SECRET_RE.sub(r"\1[REDACTED]", cleaned)
        cleaned = _URI_CRED_RE.sub(r"\1[REDACTED]\3", cleaned)
        return cleaned
    if isinstance(value, dict):
        return {
            str(k): redact_sensitive_value(v, str(k), redact_query_fields=redact_query_fields)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_sensitive_value(item, redact_query_fields=redact_query_fields) for item in value]
    return value


class StructuredJsonFormatter(logging.Formatter):
    """Formats Python log records as single-line structured JSON with correlation IDs."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_sensitive_value(record.getMessage()),
        }

        req_id = getattr(record, "request_id", None) or _REQUEST_ID_CTX.get()
        thr_id = getattr(record, "thread_id", None) or _THREAD_ID_CTX.get()
        if req_id:
            payload["request_id"] = req_id
        if thr_id:
            payload["thread_id"] = thr_id

        for key, val in record.__dict__.items():
            if key in _STANDARD_RECORD_ATTRS or key in payload or key.startswith("_"):
                continue
            payload[key] = redact_sensitive_value(val, key)

        if record.exc_info:
            payload["exception_type"] = record.exc_info[0].__name__ if record.exc_info[0] else "Exception"
            payload["exception"] = redact_sensitive_value(self.formatException(record.exc_info))

        return json.dumps(payload, default=str, separators=(",", ":"))


def configure_logging(level: str = "INFO", log_format: str = "json") -> None:
    """Configures root logging handlers idempotently for structured JSON or plain text output."""
    root = logging.getLogger()
    numeric_level = getattr(logging, str(level or "INFO").upper(), logging.INFO)
    root.setLevel(numeric_level)

    fmt_mode = str(log_format or "json").strip().lower()
    formatter: logging.Formatter
    if fmt_mode == "json":
        formatter = StructuredJsonFormatter()
    else:
        formatter = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")

    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        root.addHandler(handler)
    else:
        for handler in root.handlers:
            handler.setFormatter(formatter)
