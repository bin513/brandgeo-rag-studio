"""纯 ASGI 中间件集合：请求追踪、流式请求体限额与租户级令牌桶限流。"""

from __future__ import annotations

import asyncio
import contextvars
import json
import math
import time
import uuid
from typing import Any, Callable

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.api.auth import TenantKeyResolver, resolve_tenant_id_from_raw_key
from src.api.logging_utils import (
    log_structured_event,
    reset_log_context,
    set_log_context,
)

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default=""
)


def get_request_id() -> str:
    """获取当前协程上下文的 Request ID。"""
    return request_id_var.get("")


def _get_header(headers: list[tuple[bytes, bytes]], name: bytes) -> str | None:
    target = name.lower()
    for k, v in headers:
        if k.lower() == target:
            return v.decode("latin-1").strip()
    return None


def _upsert_header(
    headers: list[tuple[bytes, bytes]],
    name: bytes,
    value: bytes,
) -> list[tuple[bytes, bytes]]:
    target = name.lower()
    filtered = [(k, v) for k, v in headers if k.lower() != target]
    filtered.append((name, value))
    return filtered


async def _send_json_error(
    send: Send,
    status_code: int,
    error_code: str,
    message: str,
    request_id: str,
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    payload = json.dumps(
        {
            "error_code": error_code,
            "message": message,
            "request_id": request_id,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json; charset=utf-8"),
        (b"content-length", str(len(payload)).encode("latin-1")),
    ]
    if request_id:
        headers.append((b"x-request-id", request_id.encode("latin-1")))
    if extra_headers:
        for k, v in extra_headers:
            headers = _upsert_header(headers, k, v)
    await send({"type": "http.response.start", "status": status_code, "headers": headers})
    await send({"type": "http.response.body", "body": payload, "more_body": False})


class RequestContextASGIMiddleware:
    """纯 ASGI 请求追踪中间件：绑定 X-Request-ID 到 contextvars 并透传到响应头。"""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = list(scope.get("headers") or [])
        req_id = _get_header(headers, b"x-request-id") or uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = req_id
        token = request_id_var.set(req_id)
        log_tokens = set_log_context(
            request_id=req_id,
            tenant_id="",
            workspace_id="",
        )
        t0 = time.perf_counter()
        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message.get("status", 200))
                raw_headers = list(message.get("headers") or [])
                message["headers"] = _upsert_header(
                    raw_headers, b"x-request-id", req_id.encode("latin-1")
                )
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            try:
                log_structured_event(
                    "http_request",
                    method=str(scope.get("method") or ""),
                    path=str(scope.get("path") or "/"),
                    status_code=status_code,
                    duration_ms=duration_ms,
                )
            finally:
                reset_log_context(log_tokens)
                request_id_var.reset(token)


class _PayloadTooLargeError(Exception):
    """内部控制异常：流式读取超过路径体上限。"""

    def __init__(self, max_bytes: int) -> None:
        super().__init__(f"Request body exceeds {max_bytes} bytes")
        self.max_bytes = max_bytes


class BodySizeLimitASGIMiddleware:
    """纯 ASGI 流式请求体上限保护（不缓冲整个 Body）。"""

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_upload_bytes: int = 50 * 1024 * 1024,
        max_default_bytes: int = 2 * 1024 * 1024,
        upload_paths: tuple[str, ...] = ("/api/v1/documents/upload",),
    ) -> None:
        self.app = app
        self.max_upload_bytes = max_upload_bytes
        self.max_default_bytes = max_default_bytes
        self.upload_paths = {p.rstrip("/") for p in upload_paths}

    def _limit_for_path(self, path: str) -> int:
        normalized = path.rstrip("/") or "/"
        if normalized in self.upload_paths:
            return self.max_upload_bytes
        return self.max_default_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "/")
        max_bytes = self._limit_for_path(path)
        req_id = get_request_id() or scope.get("state", {}).get("request_id", "")
        headers = list(scope.get("headers") or [])
        content_len_raw = _get_header(headers, b"content-length")
        if content_len_raw is not None:
            try:
                content_len = int(content_len_raw)
                if content_len > max_bytes:
                    await _send_json_error(
                        send,
                        413,
                        "PAYLOAD_TOO_LARGE",
                        f"Request body size {content_len} exceeds limit of {max_bytes} bytes",
                        req_id,
                    )
                    return
            except ValueError:
                pass

        received_bytes = 0
        exceeded = False
        response_started = False
        suppressed_inner_error_response = False

        async def receive_wrapper() -> Message:
            nonlocal received_bytes, exceeded
            message = await receive()
            if message["type"] == "http.request":
                chunk = message.get("body", b"")
                received_bytes += len(chunk)
                if received_bytes > max_bytes:
                    exceeded = True
                    raise _PayloadTooLargeError(max_bytes)
            return message

        async def send_wrapper(message: Message) -> None:
            nonlocal response_started, suppressed_inner_error_response
            if exceeded:
                suppressed_inner_error_response = True
                return
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive_wrapper, send_wrapper)
        except _PayloadTooLargeError:
            exceeded = True
        except Exception:
            if not exceeded:
                raise

        if exceeded and (not response_started or suppressed_inner_error_response):
            await _send_json_error(
                send,
                413,
                "PAYLOAD_TOO_LARGE",
                f"Request body exceeds limit of {max_bytes} bytes",
                req_id,
            )


class TokenBucketLimiter:
    """支持 Redis 优先 + 本地内存平滑回退的租户级令牌桶限流器。"""

    _REDIS_LUA = """
    local key = KEYS[1]
    local capacity = tonumber(ARGV[1])
    local refill_rate = tonumber(ARGV[2])
    local now = tonumber(ARGV[3])
    local data = redis.call('HMGET', key, 'tokens', 'ts')
    local tokens = tonumber(data[1])
    local last_ts = tonumber(data[2])
    if tokens == nil then
        tokens = capacity
        last_ts = now
    else
        local delta = math.max(0, now - last_ts)
        tokens = math.min(capacity, tokens + delta * refill_rate)
        last_ts = now
    end
    local allowed = 0
    local retry_after = 0
    if tokens >= 1.0 then
        tokens = tokens - 1.0
        allowed = 1
    else
        retry_after = math.ceil((1.0 - tokens) / refill_rate)
    end
    redis.call('HMSET', key, 'tokens', tokens, 'ts', last_ts)
    redis.call('EXPIRE', key, math.max(60, math.ceil(capacity / refill_rate) * 2))
    return {allowed, math.floor(tokens), retry_after}
    """

    def __init__(
        self,
        *,
        rpm: int = 60,
        burst: int = 20,
        redis_url: str = "",
    ) -> None:
        self.rpm = max(1, rpm)
        self.capacity = max(1, burst)
        self.refill_rate = self.rpm / 60.0
        self.redis_url = (redis_url or "").strip()
        self._local_buckets: dict[str, tuple[float, float]] = {}
        self._local_lock = asyncio.Lock()
        self._redis_client: Any = None
        self._redis_failed_until: float = 0.0

    async def _get_redis(self) -> Any:
        if not self.redis_url:
            return None
        now = time.monotonic()
        if now < self._redis_failed_until:
            return None
        if self._redis_client is None:
            try:
                import redis.asyncio as aioredis

                self._redis_client = aioredis.from_url(
                    self.redis_url,
                    decode_responses=True,
                    socket_connect_timeout=0.5,
                    socket_timeout=0.5,
                )
            except Exception:
                self._redis_failed_until = now + 30.0
                return None
        return self._redis_client

    async def consume(self, tenant_id: str) -> tuple[bool, int, int]:
        """返回 (allowed, remaining_tokens, retry_after_seconds)。"""
        redis_client = await self._get_redis()
        if redis_client is not None:
            try:
                now_wall = time.time()
                res = await redis_client.eval(
                    self._REDIS_LUA,
                    1,
                    f"brandgeo:rl:{tenant_id}",
                    self.capacity,
                    self.refill_rate,
                    now_wall,
                )
                allowed = int(res[0]) == 1
                remaining = max(0, int(res[1]))
                retry_after = max(1, int(res[2])) if not allowed else 0
                return allowed, remaining, retry_after
            except Exception:
                self._redis_failed_until = time.monotonic() + 30.0

        async with self._local_lock:
            now = time.monotonic()
            tokens, last_ts = self._local_buckets.get(
                tenant_id, (float(self.capacity), now)
            )
            elapsed = max(0.0, now - last_ts)
            tokens = min(float(self.capacity), tokens + elapsed * self.refill_rate)
            if tokens >= 1.0:
                tokens -= 1.0
                self._local_buckets[tenant_id] = (tokens, now)
                return True, int(tokens), 0
            self._local_buckets[tenant_id] = (tokens, now)
            retry_after = max(1, math.ceil((1.0 - tokens) / self.refill_rate))
            return False, 0, retry_after

    async def close(self) -> None:
        if self._redis_client is not None:
            try:
                await self._redis_client.aclose()
            except Exception:
                pass
            self._redis_client = None


class TenantRateLimitASGIMiddleware:
    """纯 ASGI 租户限流中间件：非法或缺失 Key 直接放行交由路由层返回 401。"""

    def __init__(
        self,
        app: ASGIApp,
        *,
        limiter: TokenBucketLimiter,
        key_resolver: TenantKeyResolver | None = None,
        resolver_getter: Callable[[Scope], TenantKeyResolver | None] | None = None,
        exempt_paths: tuple[str, ...] = ("/healthz", "/readyz"),
        protected_prefixes: tuple[str, ...] = (
            "/api/v1/generate",
            "/api/v1/documents/upload",
        ),
    ) -> None:
        self.app = app
        self.limiter = limiter
        self.key_resolver = key_resolver
        self.resolver_getter = resolver_getter
        self.exempt_paths = {p.rstrip("/") or "/" for p in exempt_paths}
        self.protected_prefixes = protected_prefixes

    def _is_rate_limited_path(self, path: str) -> bool:
        norm = path.rstrip("/") or "/"
        if norm in self.exempt_paths:
            return False
        return any(norm.startswith(prefix) for prefix in self.protected_prefixes)

    def _get_resolver(self, scope: Scope) -> TenantKeyResolver | None:
        if self.key_resolver is not None:
            return self.key_resolver
        if self.resolver_getter is not None:
            return self.resolver_getter(scope)
        asgi_app = scope.get("app")
        if asgi_app is not None:
            app_state = getattr(getattr(asgi_app, "state", None), "app_state", None)
            if app_state is not None:
                return getattr(app_state, "key_resolver", None)
        return None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "/")
        if not self._is_rate_limited_path(path):
            await self.app(scope, receive, send)
            return

        headers = list(scope.get("headers") or [])
        raw_key = _get_header(headers, b"x-api-key")
        resolver = self._get_resolver(scope)
        tenant_id = resolve_tenant_id_from_raw_key(raw_key, resolver=resolver)
        # 细节 3：缺 Key 或无效 Key 直接放行，交由 FastAPI Depends 返回 401
        if tenant_id is None:
            await self.app(scope, receive, send)
            return

        set_log_context(tenant_id=tenant_id)
        allowed, remaining, retry_after = await self.limiter.consume(tenant_id)
        if not allowed:
            req_id = get_request_id() or scope.get("state", {}).get("request_id", "")
            await _send_json_error(
                send,
                429,
                "RATE_LIMIT_EXCEEDED",
                f"Rate limit exceeded for tenant '{tenant_id}'. Retry after {retry_after}s.",
                req_id,
                extra_headers=[
                    (b"retry-after", str(retry_after).encode("latin-1")),
                    (b"x-ratelimit-remaining", b"0"),
                ],
            )
            return

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                raw_headers = list(message.get("headers") or [])
                message["headers"] = _upsert_header(
                    raw_headers,
                    b"x-ratelimit-remaining",
                    str(remaining).encode("latin-1"),
                )
            await send(message)

        await self.app(scope, receive, send_wrapper)
