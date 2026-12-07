"""健康检查与就绪探针路由。"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from src.api.schemas import HealthResponse, ReadyResponse

router = APIRouter(tags=["health"])


@router.get("/healthz", response_model=HealthResponse)
async def healthz() -> HealthResponse:
    """Liveness 探针：纯内存返回，零外部 I/O。"""
    return HealthResponse(status="ok")


@router.get("/readyz", response_model=ReadyResponse)
async def readyz(request: Request) -> ReadyResponse | JSONResponse:
    """Readiness 探针：短超时探测 SQLite、Milvus 与解析队列状态。"""
    app_state = getattr(request.app.state, "app_state", None)
    if app_state is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "not_ready",
                "sqlite": {"ok": False, "error": "AppState not initialized"},
                "milvus": {"ok": False},
                "queue": {"mode": "unknown"},
            },
        )

    sqlite_info: dict[str, Any]
    sqlite_ok = False
    try:
        ping_res = await asyncio.wait_for(app_state.db.ping(), timeout=2.0)
        if isinstance(ping_res, dict):
            sqlite_ok = bool(ping_res.get("ok", True))
            sqlite_info = ping_res
        else:
            sqlite_ok = bool(ping_res)
            sqlite_info = {"ok": sqlite_ok}
    except Exception as exc:
        sqlite_info = {"ok": False, "error": str(exc)}

    milvus_info: dict[str, Any]
    milvus_ok = False
    try:
        probe_fn = getattr(app_state.milvus_store, "probe_health", None)
        if callable(probe_fn):
            milvus_info = await asyncio.wait_for(
                asyncio.to_thread(probe_fn),
                timeout=2.5,
            )
            milvus_ok = bool(
                milvus_info.get("healthy", milvus_info.get("ok", False))
            )
        else:
            milvus_info = {
                "healthy": True,
                "backend": getattr(app_state.milvus_store, "backend_label", "unknown"),
            }
            milvus_ok = True
    except Exception as exc:
        milvus_info = {"healthy": False, "error": str(exc)}
        milvus_ok = False

    queue_info: dict[str, Any]
    queue_ok = False
    try:
        if app_state.task_queue is not None:
            queue_info = await asyncio.wait_for(
                app_state.task_queue.probe_health(),
                timeout=2.0,
            )
            queue_info = dict(queue_info)
            queue_info.setdefault("topology_guard_triggered", False)
            queue_info["parse_pool_ready"] = app_state.parse_pool is not None
            queue_ok = bool(queue_info.get("healthy", True))
        else:
            queue_info = {
                "mode": "uninitialized",
                "healthy": False,
                "topology_guard_triggered": False,
                "parse_pool_ready": app_state.parse_pool is not None,
            }
            queue_ok = False
    except Exception as exc:
        queue_info = {
            "mode": app_state.task_queue.mode if app_state.task_queue else "unknown",
            "healthy": False,
            "topology_guard_triggered": (
                app_state.task_queue.topology_guard_triggered
                if app_state.task_queue
                else False
            ),
            "error": str(exc),
        }
        queue_ok = False

    overall_ready = sqlite_ok and milvus_ok and queue_ok
    payload = {
        "status": "ready" if overall_ready else "degraded",
        "sqlite": sqlite_info,
        "milvus": milvus_info,
        "queue": queue_info,
    }
    if not overall_ready:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload,
        )
    return ReadyResponse(**payload)
