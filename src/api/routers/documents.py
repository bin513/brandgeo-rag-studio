"""文档上传、列表、级联删除与受保护原页截图路由。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi import Path as ApiPath
from fastapi.responses import FileResponse, JSONResponse

from src.api.auth import get_current_tenant
from src.api.deps import get_app_state, require_workspace_access
from src.api.logging_utils import set_log_context
from src.api.middleware import get_request_id
from src.api.schemas import (
    DocumentDeleteResponse,
    DocumentItem,
    DocumentListResponse,
    DocumentUploadResponse,
)
from src.api.state import AppState
from src.config import validate_safe_id
from src.indexing.bm25_store import BM25LexicalStore

router = APIRouter(prefix="/api/v1", tags=["documents"])

_UPLOAD_CHUNK_SIZE = 1048576  # 1 MiB


def _inspect_pdf(path: Path) -> tuple[bool, int]:
    """检查 PDF 是否加密并返回总页数。"""
    import pymupdf

    with pymupdf.open(path) as pdf:
        is_enc = bool(
            getattr(pdf, "is_encrypted", False) or getattr(pdf, "needs_pass", False)
        )
        return is_enc, len(pdf)


def _unlink_silent(path: Path | None) -> None:
    if path is not None and path.exists():
        try:
            path.unlink()
        except OSError:
            pass


@router.post(
    "/documents/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    workspace_id: str = Form("default"),
    force: bool = Form(False),
    file: UploadFile = File(...),
    tenant_id: str = Depends(get_current_tenant),
    state: AppState = Depends(get_app_state),
) -> DocumentUploadResponse | JSONResponse:
    """四层流式校验 PDF 上传：体上限 -> 1MiB 分块魔数与 SHA256 -> PyMuPDF 加密/页数 -> SHA256 幂等复用或 202 异步解析。"""
    workspace = await require_workspace_access(state, tenant_id, workspace_id)

    tmp_root = state.config.tenants_root_dir / "_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    max_upload_bytes = state.config.max_upload_mb * 1024 * 1024

    try:
        with tempfile.NamedTemporaryFile(
            dir=tmp_root,
            prefix="upload_",
            suffix=".pdf",
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
            hasher = hashlib.sha256()
            total_bytes = 0
            header_buf = bytearray()
            magic_verified = False

            while True:
                chunk = await file.read(_UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_upload_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"Uploaded file exceeds max_upload_mb={state.config.max_upload_mb} MiB",
                    )
                if not magic_verified:
                    header_buf.extend(chunk)
                    if len(header_buf) >= 5:
                        if not bytes(header_buf[:5]).startswith(b"%PDF-"):
                            raise HTTPException(
                                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                                detail="Unsupported media type: file does not start with %PDF-",
                            )
                        magic_verified = True
                hasher.update(chunk)
                tf.write(chunk)

        if not magic_verified:
            if not bytes(header_buf).startswith(b"%PDF-"):
                raise HTTPException(
                    status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                    detail="Unsupported media type: empty or non-PDF payload",
                )

        sha256_hex = hasher.hexdigest()

        try:
            is_encrypted, page_count = await asyncio.to_thread(_inspect_pdf, tmp_path)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=f"Invalid or unreadable PDF file: {exc}",
            ) from exc

        if is_encrypted:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Encrypted PDF files are not supported",
            )
        if page_count < 1:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="PDF must contain at least 1 page",
            )
        if page_count > state.config.max_pdf_pages:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"PDF page count {page_count} exceeds max_pdf_pages={state.config.max_pdf_pages}",
            )

        if not force:
            existing = await state.db.find_completed_doc_by_sha256(
                tenant_id, workspace_id, sha256_hex
            )
            if existing is not None:
                _unlink_silent(tmp_path)
                tmp_path = None
                payload = DocumentUploadResponse(
                    doc_id=str(existing["doc_id"]),
                    task_id=str(existing.get("task_id") or ""),
                    tenant_id=tenant_id,
                    workspace_id=workspace_id,
                    status=str(existing["status"]),
                    reused=True,
                    sha256=sha256_hex,
                    original_filename=str(existing.get("original_filename") or ""),
                )
                return JSONResponse(
                    status_code=status.HTTP_200_OK,
                    content=payload.model_dump(),
                )

        doc_id = f"doc_{uuid.uuid4().hex[:16]}"
        task_id = f"task_{uuid.uuid4().hex[:16]}"
        doc_dir = (
            state.config.tenants_root_dir
            / tenant_id
            / "workspaces"
            / workspace_id
            / "docs"
            / doc_id
        )
        doc_dir.mkdir(parents=True, exist_ok=True)
        dest_pdf = doc_dir / "source.pdf"
        await asyncio.to_thread(shutil.move, str(tmp_path), str(dest_pdf))
        tmp_path = None

        proj_root = state.config.project_root.resolve()
        dest_resolved = dest_pdf.resolve()
        if dest_resolved.is_relative_to(proj_root):
            storage_rel_path = dest_resolved.relative_to(proj_root).as_posix()
        else:
            storage_rel_path = str(dest_resolved)

        orig_name = Path(file.filename or "upload.pdf").name[:255] or "upload.pdf"
        await state.db.create_document_and_task(
            doc_id=doc_id,
            task_id=task_id,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            sha256=sha256_hex,
            original_filename=orig_name,
            storage_rel_path=storage_rel_path,
        )

        ws_meta = (
            workspace.get("meta")
            if isinstance(workspace.get("meta"), dict)
            else workspace
        )
        job_payload: dict[str, Any] = {
            "tenant_id": tenant_id,
            "workspace_id": workspace_id,
            "doc_id": doc_id,
            "task_id": task_id,
            "pdf_path": str(dest_pdf),
            "brand_name": str(
                workspace.get("brand_name") or ws_meta.get("brand_name") or ""
            )
            or None,
            "brand_url": str(
                workspace.get("brand_url") or ws_meta.get("brand_url") or ""
            )
            or None,
            "brand_email": str(
                workspace.get("brand_email") or ws_meta.get("brand_email") or ""
            )
            or None,
            "document_title": str(
                workspace.get("document_title") or ws_meta.get("document_title") or ""
            )
            or None,
            "request_id": get_request_id(),
        }
        if state.task_queue is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Task queue backend is not initialized",
            )
        await state.task_queue.enqueue_parse_job(job_payload)

        return DocumentUploadResponse(
            doc_id=doc_id,
            task_id=task_id,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            status="PENDING",
            reused=False,
            sha256=sha256_hex,
            original_filename=orig_name,
        )
    finally:
        _unlink_silent(tmp_path)
        try:
            await file.close()
        except Exception:
            pass


@router.get(
    "/workspaces/{workspace_id}/documents",
    response_model=DocumentListResponse,
)
async def list_workspace_documents(
    workspace_id: str,
    tenant_id: str = Depends(get_current_tenant),
    state: AppState = Depends(get_app_state),
) -> DocumentListResponse:
    """列出当前租户指定工作空间下的全部未删除文档。"""
    await require_workspace_access(state, tenant_id, workspace_id)
    rows = await state.db.list_documents(tenant_id, workspace_id)
    items = [
        DocumentItem(
            doc_id=str(r["doc_id"]),
            tenant_id=str(r["tenant_id"]),
            workspace_id=str(r["workspace_id"]),
            sha256=str(r.get("sha256") or ""),
            original_filename=str(r.get("original_filename") or ""),
            status=str(r["status"]),
            pages_count=int(r.get("pages_count") or 0),
            chunks_count=int(r.get("chunks_count") or 0),
            error_message=r.get("error_message") or None,
            created_at=str(r.get("created_at") or ""),
            updated_at=str(r.get("updated_at") or ""),
        )
        for r in rows
    ]
    return DocumentListResponse(workspace_id=workspace_id, documents=items)


@router.delete(
    "/documents/{doc_id}",
    response_model=DocumentDeleteResponse,
)
async def delete_document(
    doc_id: str,
    tenant_id: str = Depends(get_current_tenant),
    state: AppState = Depends(get_app_state),
) -> DocumentDeleteResponse:
    """原子级联删除文档：处理中返回 409，成功后清理 Milvus、BM25、磁盘目录与 SQLite。"""
    try:
        validate_safe_id(doc_id, "doc_id")
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    del_status, doc = await state.db.begin_delete_document(doc_id, tenant_id)
    if del_status == "forbidden":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: document belongs to another tenant",
        )
    if del_status == "not_found" or doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found",
        )
    if del_status == "conflict":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Document '{doc_id}' is currently {doc.get('status')} and cannot be deleted",
        )

    workspace_id = str(doc["workspace_id"])
    set_log_context(tenant_id=tenant_id, workspace_id=workspace_id)
    async with state.milvus_write_lock:
        deleted_milvus = await asyncio.to_thread(
            state.milvus_store.delete_document_chunks,
            tenant_id,
            workspace_id,
            doc_id,
        )

    scoped_cfg = state.config.scoped_copy(tenant_id, workspace_id, doc_id)
    bm25_lock = state.get_workspace_bm25_lock(tenant_id, workspace_id)
    async with bm25_lock:
        bm25_store = BM25LexicalStore(scoped_cfg)
        deleted_bm25 = await asyncio.to_thread(bm25_store.delete_document_chunks, doc_id)

    doc_dir = (
        state.config.tenants_root_dir
        / tenant_id
        / "workspaces"
        / workspace_id
        / "docs"
        / doc_id
    )
    await asyncio.to_thread(shutil.rmtree, doc_dir, True)
    await state.db.finalize_delete_document(doc_id)

    return DocumentDeleteResponse(
        doc_id=doc_id,
        status="DELETED",
        deleted_milvus_chunks=deleted_milvus,
        deleted_bm25_chunks=deleted_bm25,
    )


@router.get("/documents/{doc_id}/pages/{page_num}/image")
async def get_document_page_image(
    doc_id: str,
    page_num: int = ApiPath(..., ge=1),
    tenant_id: str = Depends(get_current_tenant),
    state: AppState = Depends(get_app_state),
) -> FileResponse:
    """受保护原页 PNG 截图端点：校验归属、pages.json 映射与防路径穿越边界。"""
    try:
        validate_safe_id(doc_id, "doc_id")
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    doc = await state.db.get_document(doc_id)
    if doc is None or doc.get("status") == "DELETED":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found",
        )
    if str(doc.get("tenant_id")) != tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: document belongs to another tenant",
        )

    workspace_id = str(doc["workspace_id"])
    set_log_context(tenant_id=tenant_id, workspace_id=workspace_id)
    scoped_cfg = state.config.scoped_copy(tenant_id, workspace_id, doc_id)
    pages_json_path = scoped_cfg.pages_json_path
    if not pages_json_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Parsed page metadata not found",
        )

    try:
        raw_pages: list[dict[str, Any]] = json.loads(
            pages_json_path.read_text(encoding="utf-8")
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to read pages metadata: {exc}",
        ) from exc

    matched_page = next(
        (p for p in raw_pages if int(p.get("page_num", 0)) == page_num),
        None,
    )
    if matched_page is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Page {page_num} not found in document '{doc_id}'",
        )

    img_raw = str(matched_page.get("image_path") or "").strip()
    if not img_raw:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Image path missing for page {page_num}",
        )

    candidate = Path(img_raw)
    if not candidate.is_absolute():
        candidate = state.config.project_root / candidate
    resolved = candidate.resolve()
    allowed_root = (scoped_cfg.parsed_dir / "page_images").resolve()
    if not resolved.is_relative_to(allowed_root):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid page image path outside allowed directory",
        )
    if not resolved.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Page image file not found for page {page_num}",
        )
    return FileResponse(path=resolved, media_type="image/png")
