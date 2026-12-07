"""全链路结构化脱敏 JSON 日志与上下文管理。"""

from __future__ import annotations

import contextvars
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "log_request_id", default=""
)
tenant_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "tenant_id", default=""
)
workspace_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "workspace_id", default=""
)

telemetry_logger = logging.getLogger("brandgeo.telemetry")

_SENSITIVE_KEY_NAMES = frozenset(
    {
        "x-api-key",
        "x_api_key",
        "authorization",
        "api_key",
        "apikey",
        "llm_api_key",
        "siliconflow_api_key",
        "openai_api_key",
        "secret",
        "secret_key",
        "client_secret",
        "token",
        "access_token",
        "refresh_token",
        "auth_token",
        "milvus_token",
        "password",
        "passwd",
        "tenant_api_keys",
        "tenant_api_keys_raw",
    }
)

_TEXT_SUMMARY_KEYS = frozenset(
    {
        "markdown_content",
        "system_prompt",
        "user_prompt",
        "full_page_text",
        "raw_text",
    }
)

_BEARER_RE = re.compile(r"Bearer\s+\S+", re.IGNORECASE)
_BGK_KEY_RE = re.compile(r"bgk_[A-Za-z0-9_-]+")
_SK_KEY_RE = re.compile(r"sk-[A-Za-z0-9_-]+")


def _get_middleware_request_id() -> str:
    try:
        from src.api.middleware import get_request_id

        return get_request_id()
    except Exception:
        return ""


def set_log_context(
    *,
    request_id: str | None = None,
    tenant_id: str | None = None,
    workspace_id: str | None = None,
) -> dict[str, contextvars.Token[str]]:
    """绑定当前协程上下文的追踪标识，并返回可用于 reset 的 Token 映射。"""
    tokens: dict[str, contextvars.Token[str]] = {}
    if request_id is not None:
        tokens["request_id"] = request_id_var.set(str(request_id))
    if tenant_id is not None:
        tokens["tenant_id"] = tenant_id_var.set(str(tenant_id))
    if workspace_id is not None:
        tokens["workspace_id"] = workspace_id_var.set(str(workspace_id))
    return tokens


def reset_log_context(tokens: dict[str, contextvars.Token[str]]) -> None:
    """按 Token 映射恢复日志上下文变量。"""
    var_map = {
        "request_id": request_id_var,
        "tenant_id": tenant_id_var,
        "workspace_id": workspace_id_var,
    }
    for name, token in tokens.items():
        var = var_map.get(name)
        if var is not None:
            try:
                var.reset(token)
            except ValueError:
                pass


def get_log_context() -> dict[str, str]:
    """获取当前协程上下文中的 request_id、tenant_id 与 workspace_id。"""
    req_id = _get_middleware_request_id() or request_id_var.get("")
    return {
        "request_id": req_id,
        "tenant_id": tenant_id_var.get(""),
        "workspace_id": workspace_id_var.get(""),
    }


def _redact_string(text: str) -> str:
    masked = _BEARER_RE.sub("Bearer [REDACTED]", text)
    masked = _BGK_KEY_RE.sub("[REDACTED_KEY]", masked)
    masked = _SK_KEY_RE.sub("[REDACTED_KEY]", masked)
    return masked


def _is_sensitive_key(key: str) -> bool:
    norm = key.strip().lower()
    if norm in _SENSITIVE_KEY_NAMES:
        return True
    if norm.endswith(("_api_key", "_secret", "_password", "_passwd")):
        return True
    if norm.endswith("_token") and norm not in {
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
    }:
        return True
    return False


def redact_sensitive_data(obj: Any, *, _depth: int = 0) -> Any:
    """递归脱敏密钥、鉴权头与长文本字段，确保日志中绝不泄漏原文或凭证。"""
    if _depth > 12:
        return "[REDACTED_DEPTH_LIMIT]"

    if obj is None or isinstance(obj, (bool, int, float)):
        return obj

    if isinstance(obj, str):
        return _redact_string(obj)

    if isinstance(obj, bytes):
        return f"[REDACTED_BYTES len={len(obj)}]"

    if isinstance(obj, Path):
        return _redact_string(str(obj))

    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for raw_key, val in obj.items():
            key_str = str(raw_key)
            key_lower = key_str.strip().lower()
            if _is_sensitive_key(key_lower):
                out[key_str] = "[REDACTED]"
            elif key_lower in _TEXT_SUMMARY_KEYS:
                if val is None:
                    out[key_str] = None
                elif isinstance(val, (str, bytes)):
                    out[key_str] = f"[REDACTED_TEXT len={len(val)}]"
                else:
                    out[key_str] = f"[REDACTED_TEXT len={len(str(val))}]"
            else:
                out[key_str] = redact_sensitive_data(val, _depth=_depth + 1)
        return out

    if isinstance(obj, (list, tuple, set)):
        return [redact_sensitive_data(item, _depth=_depth + 1) for item in obj]

    if hasattr(obj, "model_dump") and callable(obj.model_dump):
        try:
            return redact_sensitive_data(obj.model_dump(), _depth=_depth + 1)
        except Exception:
            pass

    return _redact_string(str(obj))


def log_structured_event(
    event: str,
    level: str = "INFO",
    **fields: Any,
) -> dict[str, Any]:
    """构造单行脱敏 JSON 日志并写入 brandgeo.telemetry logger。"""
    ctx = get_log_context()
    req_override = fields.pop("request_id", None)
    tenant_override = fields.pop("tenant_id", None)
    workspace_override = fields.pop("workspace_id", None)

    raw_payload: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": level.upper(),
        "event": str(event),
        "request_id": ctx["request_id"] if req_override is None else str(req_override),
        "tenant_id": ctx["tenant_id"] if tenant_override is None else str(tenant_override),
        "workspace_id": (
            ctx["workspace_id"] if workspace_override is None else str(workspace_override)
        ),
    }
    raw_payload.update(fields)

    sanitized = redact_sensitive_data(raw_payload)
    if not isinstance(sanitized, dict):
        sanitized = {"event": str(event), "data": sanitized}

    line = json.dumps(
        sanitized,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO
    telemetry_logger.log(numeric_level, line)
    return sanitized
