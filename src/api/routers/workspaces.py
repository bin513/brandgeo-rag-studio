"""工作空间管理路由（支持 default 惰性初始化与跨租户隔离）。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from src.api.auth import get_current_tenant
from src.api.deps import (
    ensure_default_workspace_for_tenant,
    get_app_state,
    require_workspace_access,
)
from src.api.logging_utils import set_log_context
from src.api.schemas import (
    WorkspaceCreateRequest,
    WorkspaceListResponse,
    WorkspaceResponse,
)
from src.api.state import AppState
from src.config import validate_safe_id

router = APIRouter(prefix="/api/v1/workspaces", tags=["workspaces"])


def _to_workspace_response(tenant_id: str, row: dict) -> WorkspaceResponse:
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else row
    return WorkspaceResponse(
        tenant_id=str(row.get("tenant_id") or tenant_id),
        workspace_id=str(row.get("workspace_id") or ""),
        name=str(meta.get("name") or row.get("name") or ""),
        brand_name=str(meta.get("brand_name") or row.get("brand_name") or ""),
        brand_url=str(meta.get("brand_url") or row.get("brand_url") or ""),
        brand_email=str(meta.get("brand_email") or row.get("brand_email") or ""),
        document_title=str(meta.get("document_title") or row.get("document_title") or ""),
        created_at=str(row.get("created_at") or ""),
        updated_at=str(row.get("updated_at") or ""),
    )


@router.post("", response_model=WorkspaceResponse, status_code=status.HTTP_201_CREATED)
async def create_workspace(
    body: WorkspaceCreateRequest,
    tenant_id: str = Depends(get_current_tenant),
    state: AppState = Depends(get_app_state),
) -> WorkspaceResponse:
    """为当前租户创建工作空间。"""
    try:
        validate_safe_id(body.workspace_id, "workspace_id")
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    set_log_context(tenant_id=tenant_id, workspace_id=body.workspace_id)
    access_status, existing = await state.db.check_workspace_access(
        tenant_id, body.workspace_id
    )
    if access_status == "ok" and existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Workspace '{body.workspace_id}' already exists for tenant",
        )
    meta = {
        "name": body.name or body.workspace_id,
        "brand_name": body.brand_name or state.config.brand_name,
        "brand_url": body.brand_url or state.config.brand_url,
        "brand_email": body.brand_email or state.config.brand_email,
        "document_title": body.document_title or state.config.document_title,
    }
    row = await state.db.create_workspace(tenant_id, body.workspace_id, meta)
    return _to_workspace_response(tenant_id, row)


@router.get("", response_model=WorkspaceListResponse)
async def list_workspaces(
    tenant_id: str = Depends(get_current_tenant),
    state: AppState = Depends(get_app_state),
) -> WorkspaceListResponse:
    """列出当前租户下的全部工作空间（自动确保 default 存在）。"""
    await ensure_default_workspace_for_tenant(state, tenant_id)
    rows = await state.db.list_workspaces(tenant_id)
    return WorkspaceListResponse(
        workspaces=[_to_workspace_response(tenant_id, r) for r in rows]
    )


@router.get("/{workspace_id}", response_model=WorkspaceResponse)
async def get_workspace(
    workspace_id: str,
    tenant_id: str = Depends(get_current_tenant),
    state: AppState = Depends(get_app_state),
) -> WorkspaceResponse:
    """查询单个工作空间；跨租户返回 403，不存在返回 404。"""
    row = await require_workspace_access(state, tenant_id, workspace_id)
    return _to_workspace_response(tenant_id, row)
