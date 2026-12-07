"""异步解析任务状态查询路由。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from src.api.auth import get_current_tenant
from src.api.deps import get_app_state
from src.api.logging_utils import set_log_context
from src.api.schemas import TaskStatusResponse
from src.api.state import AppState
from src.config import validate_safe_id

router = APIRouter(prefix="/api/v1/tasks", tags=["tasks"])


@router.get("/{task_id}", response_model=TaskStatusResponse)
async def get_task_status(
    task_id: str,
    tenant_id: str = Depends(get_current_tenant),
    state: AppState = Depends(get_app_state),
) -> TaskStatusResponse:
    """查询指定解析任务状态，严格校验租户归属。"""
    try:
        validate_safe_id(task_id, "task_id")
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    task = await state.db.get_task(task_id)
    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found",
        )
    if str(task.get("tenant_id", "")) != tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: task belongs to another tenant",
        )
    set_log_context(
        tenant_id=tenant_id,
        workspace_id=str(task.get("workspace_id") or ""),
    )
    return TaskStatusResponse(
        task_id=str(task["task_id"]),
        doc_id=str(task["doc_id"]),
        tenant_id=str(task["tenant_id"]),
        workspace_id=str(task["workspace_id"]),
        status=str(task["status"]),
        stage=str(task.get("stage") or ""),
        progress_pct=int(task.get("progress_pct") or 0),
        error_code=task.get("error_code"),
        error_message=task.get("error_message"),
        created_at=str(task.get("created_at") or ""),
        updated_at=str(task.get("updated_at") or ""),
    )
