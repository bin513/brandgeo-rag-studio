"""租户指标汇总与持久化全量指标路由。"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.auth import get_current_tenant
from src.api.deps import get_app_state
from src.api.schemas import MetricsSummaryResponse, TenantMetricsResponse
from src.api.state import AppState

router = APIRouter(prefix="/api/v1/metrics", tags=["metrics"])


@router.get("", response_model=TenantMetricsResponse)
async def get_tenant_metrics(
    tenant_id: str = Depends(get_current_tenant),
    state: AppState = Depends(get_app_state),
) -> TenantMetricsResponse:
    """返回当前租户严格隔离的文档、任务、门控、核验、耗时与 Token 全量持久化指标。"""
    raw = await state.db.get_tenant_metrics(tenant_id)
    return TenantMetricsResponse.model_validate(raw)


@router.get("/summary", response_model=MetricsSummaryResponse)
async def get_metrics_summary(
    tenant_id: str = Depends(get_current_tenant),
    state: AppState = Depends(get_app_state),
) -> MetricsSummaryResponse:
    """返回当前租户的基础运行指标摘要。"""
    get_metrics_fn = getattr(state.db, "get_tenant_metrics", None)
    if callable(get_metrics_fn):
        raw = await get_metrics_fn(tenant_id)
        if isinstance(raw, dict):
            docs_info = raw.get("documents") if isinstance(raw.get("documents"), dict) else {}
            docs_by_status = (
                docs_info.get("by_status")
                if isinstance(docs_info.get("by_status"), dict)
                else {}
            )
            tasks_info = raw.get("tasks") if isinstance(raw.get("tasks"), dict) else {}
            tasks_by_status = (
                tasks_info.get("by_status")
                if isinstance(tasks_info.get("by_status"), dict)
                else {}
            )
            return MetricsSummaryResponse(
                tenant_id=tenant_id,
                documents_total=int(docs_info.get("total", raw.get("documents_total", 0))),
                documents_completed=int(
                    docs_by_status.get("COMPLETED", raw.get("documents_completed", 0))
                ),
                tasks_pending=int(
                    tasks_by_status.get("PENDING", 0)
                    + tasks_by_status.get("PROCESSING", 0)
                    if tasks_by_status
                    else raw.get("tasks_pending", 0)
                ),
                tasks_failed=int(
                    tasks_by_status.get("FAILED", raw.get("tasks_failed", 0))
                ),
                extra={
                    k: v
                    for k, v in raw.items()
                    if k
                    not in {
                        "tenant_id",
                        "documents_total",
                        "documents_completed",
                        "tasks_pending",
                        "tasks_failed",
                    }
                },
            )
    return MetricsSummaryResponse(tenant_id=tenant_id)
