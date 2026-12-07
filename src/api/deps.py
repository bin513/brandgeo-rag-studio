"""FastAPI 依赖注入工具（支持测试通过 app.dependency_overrides 覆盖 Writer 等组件）。"""

from __future__ import annotations

from typing import Any

from fastapi import Depends, HTTPException, Request, status

from src.api.logging_utils import set_log_context
from src.api.state import AppState
from src.config import validate_safe_id
from src.generation.writer import GroundedContentWriter


def get_app_state(request: Request) -> AppState:
    """从 FastAPI app.state 获取共享运行态容器。"""
    app_state = getattr(request.app.state, "app_state", None)
    if app_state is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Application state is not initialized",
        )
    return app_state


def get_writer(state: AppState = Depends(get_app_state)) -> GroundedContentWriter:
    """获取可被测试 dependency_overrides 替换的内容生成器。"""
    return GroundedContentWriter(state.config)


async def ensure_default_workspace_for_tenant(
    state: AppState, tenant_id: str
) -> dict[str, Any]:
    """惰性确保当前租户的 default 工作空间存在。"""
    meta = {
        "name": "default",
        "brand_name": state.config.brand_name,
        "brand_url": state.config.brand_url,
        "brand_email": state.config.brand_email,
        "document_title": state.config.document_title,
    }
    return await state.db.ensure_default_workspace(tenant_id, meta=meta)


async def require_workspace_access(
    state: AppState,
    tenant_id: str,
    workspace_id: str,
) -> dict[str, Any]:
    """校验工作空间归属：default 自动初始化，跨租户 403，不存在 404。"""
    try:
        validate_safe_id(workspace_id, "workspace_id")
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    set_log_context(tenant_id=tenant_id, workspace_id=workspace_id)

    if workspace_id == "default":
        return await ensure_default_workspace_for_tenant(state, tenant_id)

    access_status, workspace = await state.db.check_workspace_access(
        tenant_id, workspace_id
    )
    if access_status == "forbidden":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Access denied: workspace '{workspace_id}' belongs to another tenant",
        )
    if access_status == "not_found" or workspace is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workspace '{workspace_id}' not found",
        )
    return workspace
