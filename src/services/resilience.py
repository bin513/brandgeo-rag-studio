"""出口调用保护：受限并发信号量、指数退避抖动重试与三态熔断器。"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any, Awaitable, Callable, TypeVar

import httpx
import openai
from tenacity import (
    AsyncRetrying,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from src.api.logging_utils import log_structured_event

T = TypeVar("T")

_NON_RETRYABLE_STATUS_CODES = frozenset({400, 401, 403, 404, 422})
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

_RETRYABLE_EXC_TYPES: tuple[type[BaseException], ...] = (
    TimeoutError,
    asyncio.TimeoutError,
    httpx.TimeoutException,
    httpx.TransportError,
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
)

_NON_RETRYABLE_OPENAI_TYPES: tuple[type[BaseException], ...] = (
    openai.BadRequestError,
    openai.AuthenticationError,
    openai.PermissionDeniedError,
    openai.NotFoundError,
    openai.UnprocessableEntityError,
)


class CircuitBreakerOpenError(RuntimeError):
    """上游熔断器处于 OPEN 状态时抛出的快速失败异常。"""


def _extract_status_code(exc: BaseException) -> int | None:
    code = getattr(exc, "status_code", None)
    if code is None:
        resp = getattr(exc, "response", None)
        if resp is not None:
            code = getattr(resp, "status_code", None)
    if code is None:
        return None
    try:
        return int(code)
    except (TypeError, ValueError):
        return None


def is_non_retryable_client_error(exc: BaseException) -> bool:
    """判断是否为客户端参数/鉴权类错误（400/401/403/404/422）。"""
    status_code = _extract_status_code(exc)
    if status_code in _NON_RETRYABLE_STATUS_CODES:
        return True
    if isinstance(exc, _NON_RETRYABLE_OPENAI_TYPES):
        return True
    return False


def is_retryable_upstream_error(exc: BaseException) -> bool:
    """判断上游异常是否属于可重试的瞬态故障（严格排除 4xx 客户端/鉴权错误）。"""
    if isinstance(exc, (CircuitBreakerOpenError, asyncio.CancelledError)):
        return False

    status_code = _extract_status_code(exc)
    if status_code is not None:
        if status_code in _NON_RETRYABLE_STATUS_CODES:
            return False
        if status_code in _RETRYABLE_STATUS_CODES:
            return True

    if isinstance(exc, _NON_RETRYABLE_OPENAI_TYPES):
        return False

    if isinstance(exc, _RETRYABLE_EXC_TYPES):
        return True

    return False


class CircuitBreaker:
    """线程与协程安全的三态熔断器（CLOSED / OPEN / HALF_OPEN）。"""

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
    ) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.recovery_timeout = max(0.0, float(recovery_timeout))
        self._lock = threading.RLock()
        self._state: str = "CLOSED"
        self._failure_count: int = 0
        self._opened_at: float = 0.0
        self._half_open_in_flight: bool = False

    def _refresh_state_locked(self) -> None:
        if (
            self._state == "OPEN"
            and (time.monotonic() - self._opened_at) >= self.recovery_timeout
        ):
            self._state = "HALF_OPEN"
            self._half_open_in_flight = False

    @property
    def state(self) -> str:
        with self._lock:
            self._refresh_state_locked()
            return self._state

    @property
    def failure_count(self) -> int:
        with self._lock:
            return self._failure_count

    def allow_request(self) -> bool:
        """判断是否放行当前请求；超过冷却时间后在 HALF_OPEN 放行单次探测。"""
        with self._lock:
            self._refresh_state_locked()
            if self._state == "CLOSED":
                return True
            if self._state == "HALF_OPEN":
                if not self._half_open_in_flight:
                    self._half_open_in_flight = True
                    return True
                return False
            return False

    def record_success(self) -> None:
        """记录调用成功并重置熔断器至 CLOSED。"""
        with self._lock:
            prev_state = self._state
            self._failure_count = 0
            self._state = "CLOSED"
            self._half_open_in_flight = False
        if prev_state != "CLOSED":
            log_structured_event(
                "circuit_breaker_closed",
                level="INFO",
                previous_state=prev_state,
                state="CLOSED",
            )

    def record_failure(self) -> None:
        """记录一次上游故障，达到阈值或探测失败时打开熔断器。"""
        opened_now = False
        with self._lock:
            if self._state == "HALF_OPEN":
                self._state = "OPEN"
                self._opened_at = time.monotonic()
                self._half_open_in_flight = False
                opened_now = True
            else:
                self._failure_count += 1
                if self._failure_count >= self.failure_threshold:
                    if self._state != "OPEN":
                        opened_now = True
                    self._state = "OPEN"
                    self._opened_at = time.monotonic()
                    self._half_open_in_flight = False
            current_failures = self._failure_count
        if opened_now:
            log_structured_event(
                "circuit_breaker_opened",
                level="WARNING",
                state="OPEN",
                failure_count=current_failures,
                failure_threshold=self.failure_threshold,
                recovery_timeout=self.recovery_timeout,
            )

    def release_probe(self) -> None:
        """在 HALF_OPEN 探测因取消或 4xx 客户端参数错误中止时释放探测槽位。"""
        with self._lock:
            if self._state == "HALF_OPEN":
                self._half_open_in_flight = False


class OutboundCallGuard:
    """出口调用守护器：并发信号量 + 超时控制 + 抖动指数退避重试 + 熔断保护。"""

    def __init__(
        self,
        max_concurrency: int = 4,
        timeout_seconds: float = 60.0,
        max_attempts: int = 3,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
    ) -> None:
        self.max_concurrency = max(1, int(max_concurrency))
        self.timeout_seconds = max(0.01, float(timeout_seconds))
        self.max_attempts = max(1, int(max_attempts))
        self.circuit_breaker = CircuitBreaker(
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout,
        )
        self._sync_semaphore = threading.Semaphore(self.max_concurrency)
        self._async_semaphore: asyncio.Semaphore | None = None
        self._async_semaphore_loop: asyncio.AbstractEventLoop | None = None

    @property
    def breaker(self) -> CircuitBreaker:
        return self.circuit_breaker

    def _get_async_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._async_semaphore is None or self._async_semaphore_loop is not loop:
            self._async_semaphore = asyncio.Semaphore(self.max_concurrency)
            self._async_semaphore_loop = loop
        return self._async_semaphore

    async def call(
        self,
        fn: Callable[..., Awaitable[T]],
        *args: Any,
        **kwargs: Any,
    ) -> T:
        """异步受保护出口调用：熔断校验 -> 并发信号量 -> 超时与指数退避重试。"""
        if not self.circuit_breaker.allow_request():
            raise CircuitBreakerOpenError(
                "Upstream circuit breaker is OPEN; fast-failing outbound request"
            )

        retrying = AsyncRetrying(
            stop=stop_after_attempt(self.max_attempts),
            wait=wait_exponential_jitter(multiplier=0.25, max=4.0),
            retry=retry_if_exception(is_retryable_upstream_error),
            reraise=True,
        )

        result: T
        semaphore = self._get_async_semaphore()
        async with semaphore:
            try:
                async for attempt in retrying:
                    with attempt:
                        result = await asyncio.wait_for(
                            fn(*args, **kwargs),
                            timeout=self.timeout_seconds,
                        )
            except asyncio.CancelledError:
                self.circuit_breaker.release_probe()
                raise
            except BaseException as exc:
                if is_non_retryable_client_error(exc):
                    self.circuit_breaker.release_probe()
                    raise
                self.circuit_breaker.record_failure()
                raise

        self.circuit_breaker.record_success()
        return result

    def call_sync(
        self,
        fn: Callable[..., T],
        *args: Any,
        **kwargs: Any,
    ) -> T:
        """同步受保护出口调用（供 EmbeddingService 与 QueryPlanner 使用）。"""
        if not self.circuit_breaker.allow_request():
            raise CircuitBreakerOpenError(
                "Upstream circuit breaker is OPEN; fast-failing outbound sync request"
            )

        retrying = Retrying(
            stop=stop_after_attempt(self.max_attempts),
            wait=wait_exponential_jitter(multiplier=0.25, max=4.0),
            retry=retry_if_exception(is_retryable_upstream_error),
            reraise=True,
        )

        result: T
        with self._sync_semaphore:
            try:
                for attempt in retrying:
                    with attempt:
                        result = fn(*args, **kwargs)
            except BaseException as exc:
                if is_non_retryable_client_error(exc):
                    self.circuit_breaker.release_probe()
                    raise
                self.circuit_breaker.record_failure()
                raise

        self.circuit_breaker.record_success()
        return result
