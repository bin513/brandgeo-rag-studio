"""BrandGEO RAG Studio FastAPI 微服务入口。"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.logging_utils import log_structured_event
from src.api.middleware import (
    BodySizeLimitASGIMiddleware,
    RequestContextASGIMiddleware,
    TenantRateLimitASGIMiddleware,
    TokenBucketLimiter,
    get_request_id,
)
from src.api.routers import documents, generate, health, metrics, tasks, workspaces
from src.api.state import shutdown_app_state, startup_app_state
from src.config import RAGConfig

_STATUS_TO_ERROR_CODE: dict[int, str] = {
    400: "BAD_REQUEST",
    401: "UNAUTHORIZED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    409: "CONFLICT",
    413: "PAYLOAD_TOO_LARGE",
    415: "UNSUPPORTED_MEDIA_TYPE",
    422: "VALIDATION_ERROR",
    429: "RATE_LIMIT_EXCEEDED",
    503: "SERVICE_UNAVAILABLE",
}


def _resolve_req_id(request: Request) -> str:
    return get_request_id() or str(getattr(request.state, "request_id", ""))


def _build_error_response(
    status_code: int,
    error_code: str,
    message: str,
    request_id: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    merged_headers = dict(headers or {})
    if request_id and "X-Request-ID" not in merged_headers:
        merged_headers["X-Request-ID"] = request_id
    return JSONResponse(
        status_code=status_code,
        content={
            "error_code": error_code,
            "message": message,
            "request_id": request_id,
        },
        headers=merged_headers,
    )


def create_app(config: RAGConfig | None = None) -> FastAPI:
    """构建支持可注入配置的 BrandGEO FastAPI 实例。"""
    cfg = config or RAGConfig.from_env()
    rate_limiter = TokenBucketLimiter(
        rpm=cfg.rate_limit_rpm,
        burst=cfg.rate_limit_burst,
        redis_url=cfg.redis_url,
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        app_state = await startup_app_state(cfg)
        # 复用同一个 rate_limiter 实例，确保运行时配置与中间件一致
        await app_state.rate_limiter.close()
        app_state.rate_limiter = rate_limiter
        fastapi_app.state.app_state = app_state
        try:
            yield
        finally:
            await shutdown_app_state(app_state)

    app = FastAPI(
        title="BrandGEO RAG Studio API",
        version="0.2.0",
        description="多租户隔离的 BrandGEO RAG 品牌内容生成与原页溯源微服务网关",
        lifespan=lifespan,
    )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(
        request: Request, exc: HTTPException
    ) -> JSONResponse:
        req_id = _resolve_req_id(request)
        code = _STATUS_TO_ERROR_CODE.get(exc.status_code, f"HTTP_{exc.status_code}")
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        return _build_error_response(
            exc.status_code,
            code,
            detail,
            req_id,
            headers=dict(exc.headers) if exc.headers else None,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        req_id = _resolve_req_id(request)
        errors = exc.errors()
        first_msg = errors[0].get("msg", "Validation error") if errors else "Validation error"
        return _build_error_response(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "VALIDATION_ERROR",
            first_msg,
            req_id,
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        req_id = _resolve_req_id(request)
        log_structured_event(
            "unhandled_exception",
            level="ERROR",
            path=request.url.path,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        return _build_error_response(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "INTERNAL_SERVER_ERROR",
            f"Internal server error: {exc}",
            req_id,
        )

    app.include_router(health.router)
    app.include_router(workspaces.router)
    app.include_router(documents.router)
    app.include_router(tasks.router)
    app.include_router(generate.router)
    app.include_router(metrics.router)

    # 按由内到外顺序注册纯 ASGI 中间件：BodySizeLimit -> TenantRateLimit -> CORS -> RequestContext(最外层)
    max_upload_bytes = max(1, cfg.max_upload_mb) * 1024 * 1024
    app.add_middleware(
        BodySizeLimitASGIMiddleware,
        max_upload_bytes=max_upload_bytes,
        max_default_bytes=2 * 1024 * 1024,
    )
    app.add_middleware(
        TenantRateLimitASGIMiddleware,
        limiter=rate_limiter,
    )
    cors_origins = list(cfg.cors_origins) if cfg.cors_origins else ["http://localhost:8501"]
    allow_creds = not any(origin.strip() == "*" for origin in cors_origins)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=allow_creds,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-RateLimit-Remaining", "Retry-After"],
    )
    app.add_middleware(RequestContextASGIMiddleware)

    return app


app = create_app()
