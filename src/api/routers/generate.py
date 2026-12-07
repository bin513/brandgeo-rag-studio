"""品牌内容同步生成与 SSE 分型事件流路由。"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, AsyncIterator

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from src.api.auth import get_current_tenant
from src.api.deps import get_app_state, get_writer, require_workspace_access
from src.api.logging_utils import log_structured_event
from src.api.middleware import get_request_id
from src.api.schemas import CitedPageItem, GenerateRequest, GenerateResponse
from src.api.state import AppState
from src.config import RAGConfig, validate_safe_id
from src.generation.prompts import build_insufficient_refusal_markdown
from src.generation.verifier import GroundingVerifier
from src.generation.writer import GroundedContentWriter, build_json_ld
from src.indexing.bm25_store import BM25LexicalStore
from src.models import (
    GroundingVerification,
    PageDocument,
    QueryPlan,
    RetrievedEvidence,
    SufficiencyLevel,
    SufficiencyReport,
)
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.query_planner import WritingQueryPlanner
from src.services.resilience import CircuitBreakerOpenError

router = APIRouter(prefix="/api/v1", tags=["generate"])
_STOP_SENTINEL = object()


def _sse_event(event_type: str, data: dict[str, Any]) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _load_workspace_pages(
    state: AppState,
    tenant_id: str,
    workspace_id: str,
    completed_docs: list[dict[str, Any]],
) -> list[PageDocument]:
    pages: list[PageDocument] = []
    for doc in completed_docs:
        doc_id = str(doc["doc_id"])
        scoped_cfg = state.config.scoped_copy(tenant_id, workspace_id, doc_id)
        if not scoped_cfg.pages_json_path.is_file():
            continue
        raw_items = json.loads(
            scoped_cfg.pages_json_path.read_text(encoding="utf-8")
        )
        for item in raw_items:
            page = PageDocument.model_validate(item)
            page.doc_id = doc_id
            pages.append(page)
    return pages


def _build_cited_pages(
    evidences: list[RetrievedEvidence],
    valid_cited_pages: list[int],
) -> list[CitedPageItem]:
    if not valid_cited_pages:
        return []
    cited_set = set(valid_cited_pages)
    seen: set[tuple[str, int]] = set()
    items: list[CitedPageItem] = []
    for ev in evidences:
        if ev.page_num not in cited_set:
            continue
        key = (ev.doc_id, ev.page_num)
        if key in seen:
            continue
        seen.add(key)
        items.append(
            CitedPageItem(
                doc_id=ev.doc_id,
                page_num=ev.page_num,
                page_title=ev.page_title,
                chapter=ev.chapter,
                image_url=f"/api/v1/documents/{ev.doc_id}/pages/{ev.page_num}/image",
            )
        )
    return items


async def _prepare_generation_context(
    state: AppState,
    tenant_id: str,
    body: GenerateRequest,
) -> tuple[RAGConfig, QueryPlan, list[RetrievedEvidence], SufficiencyReport, float]:
    workspace = await require_workspace_access(state, tenant_id, body.workspace_id)
    if body.doc_id is not None:
        try:
            validate_safe_id(body.doc_id, "doc_id")
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        target_doc = await state.db.get_document(body.doc_id)
        if target_doc is None or target_doc.get("status") == "DELETED":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{body.doc_id}' not found",
            )
        if str(target_doc.get("tenant_id")) != tenant_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied: document belongs to another tenant",
            )
        if str(target_doc.get("workspace_id")) != body.workspace_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{body.doc_id}' not found in workspace '{body.workspace_id}'",
            )

    ws_meta = (
        workspace.get("meta")
        if isinstance(workspace.get("meta"), dict)
        else workspace
    )
    ws_cfg = state.config.scoped_copy(
        tenant_id,
        body.workspace_id,
        body.doc_id or "default",
        brand_name=str(workspace.get("brand_name") or ws_meta.get("brand_name") or "")
        or None,
        brand_url=str(workspace.get("brand_url") or ws_meta.get("brand_url") or "")
        or None,
        brand_email=str(workspace.get("brand_email") or ws_meta.get("brand_email") or "")
        or None,
        document_title=str(
            workspace.get("document_title") or ws_meta.get("document_title") or ""
        )
        or None,
    )

    t0 = time.perf_counter()
    all_docs = await state.db.list_documents(tenant_id, body.workspace_id)
    completed_docs = [
        d
        for d in all_docs
        if d.get("status") == "COMPLETED"
        and (body.doc_id is None or d.get("doc_id") == body.doc_id)
    ]
    pages = await asyncio.to_thread(
        _load_workspace_pages,
        state,
        tenant_id,
        body.workspace_id,
        completed_docs,
    )

    if not pages:
        retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        query_plan = QueryPlan(
            original_topic=body.topic,
            content_type=body.content_type,
            in_domain=False,
            sub_queries=[body.topic],
            explicit_requirements=[],
            reasoning="当前租户工作空间暂无已解析完成的文档，触发门控短路。",
        )
        sufficiency = SufficiencyReport(
            level=SufficiencyLevel.INSUFFICIENT,
            confidence=0.0,
            covered_aspects=[],
            missing_aspects=[body.topic],
            reason="当前工作空间暂无已解析完成的知识库文档，无法检索有效依据，触发防幻觉拒答。",
        )
        return ws_cfg, query_plan, [], sufficiency, retrieval_ms

    planner = WritingQueryPlanner(ws_cfg)
    query_plan = await asyncio.to_thread(planner.plan, body.topic, body.content_type)

    bm25_lock = state.get_workspace_bm25_lock(tenant_id, body.workspace_id)
    async with bm25_lock:
        bm25_store = await asyncio.to_thread(BM25LexicalStore, ws_cfg)

    retriever = HybridRetriever(
        config=ws_cfg,
        embedder=state.embedder,
        milvus_store=state.milvus_store,
        bm25_store=bm25_store,
        pages=pages,
        llm_guard=state.llm_guard,
    )
    evidences = await retriever.retrieve_scoped_async(
        query_plan=query_plan,
        tenant_id=tenant_id,
        workspace_id=body.workspace_id,
        top_k_pages=body.top_k_pages,
        doc_id=body.doc_id,
    )
    sufficiency = retriever.evaluate_sufficiency(
        query_plan=query_plan, evidences=evidences
    )
    retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return ws_cfg, query_plan, evidences, sufficiency, retrieval_ms


def _resolve_effective_writer(
    request: Request,
    injected_writer: GroundedContentWriter,
    ws_cfg: RAGConfig,
    *,
    llm_guard: Any | None = None,
) -> GroundedContentWriter:
    if get_writer in request.app.dependency_overrides:
        return injected_writer
    if type(injected_writer) is GroundedContentWriter:
        return GroundedContentWriter(ws_cfg, llm_guard=llm_guard)
    return injected_writer


def _finalize_insufficient_artifacts(
    *,
    ws_cfg: RAGConfig,
    body: GenerateRequest,
    evidences: list[RetrievedEvidence],
    sufficiency: SufficiencyReport,
    retrieval_ms: float,
    t_total: float,
) -> tuple[str, GroundingVerification, dict[str, Any], dict[str, float]]:
    t_ver = time.perf_counter()
    refusal_md = build_insufficient_refusal_markdown(
        topic=body.topic,
        reason=sufficiency.reason,
        missing_aspects=sufficiency.missing_aspects,
        brand_name=ws_cfg.brand_name,
        document_title=ws_cfg.document_title,
    )
    verification = GroundingVerifier().verify(
        markdown_content=refusal_md,
        evidences=evidences,
        sufficiency=sufficiency,
    )
    json_ld = build_json_ld(
        markdown_content=refusal_md,
        topic=body.topic,
        content_type=body.content_type,
        cited_pages=verification.valid_cited_pages,
        sufficiency=sufficiency,
        brand_name=ws_cfg.brand_name,
        brand_url=ws_cfg.brand_url,
        brand_email=ws_cfg.brand_email,
        document_title=ws_cfg.document_title,
    )
    verification_ms = round((time.perf_counter() - t_ver) * 1000.0, 2)
    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
    timings_ms = {
        "retrieval_ms": retrieval_ms,
        "generation_ms": 0.0,
        "verification_ms": verification_ms,
        "total_ms": total_ms,
    }
    return refusal_md, verification, json_ld, timings_ms


async def _record_generation_audit_and_log(
    state: AppState,
    *,
    request_id: str,
    tenant_id: str,
    body: GenerateRequest,
    sufficiency: SufficiencyReport,
    verification: GroundingVerification,
    cited_pages_count: int,
    timings_ms: dict[str, float],
    token_usage: dict[str, int],
    stream: bool,
) -> None:
    event_type = "generate_stream" if stream else "generate"
    prompt_tokens = int(token_usage.get("prompt_tokens", 0))
    completion_tokens = int(token_usage.get("completion_tokens", 0))
    total_tokens = int(token_usage.get("total_tokens", 0))
    await state.db.insert_audit_log(
        request_id=request_id,
        tenant_id=tenant_id,
        workspace_id=body.workspace_id,
        doc_id=body.doc_id or "",
        event_type=event_type,
        status=sufficiency.level.value,
        detail={"content_type": body.content_type, "cited_pages": cited_pages_count},
        latency_ms=timings_ms["total_ms"],
        retrieve_ms=timings_ms["retrieval_ms"],
        generate_ms=timings_ms["generation_ms"],
        verify_ms=timings_ms["verification_ms"],
        sufficiency_level=sufficiency.level.value,
        metric_pass_rate=verification.metric_pass_rate,
        all_citations_valid=verification.all_citations_valid,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )
    log_structured_event(
        "rag_generation_completed",
        stream=stream,
        doc_id=body.doc_id or "",
        content_type=body.content_type,
        sufficiency_level=sufficiency.level.value,
        metric_pass_rate=verification.metric_pass_rate,
        all_citations_valid=verification.all_citations_valid,
        cited_pages_count=cited_pages_count,
        retrieve_ms=timings_ms["retrieval_ms"],
        generate_ms=timings_ms["generation_ms"],
        verify_ms=timings_ms["verification_ms"],
        total_ms=timings_ms["total_ms"],
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


@router.post("/generate", response_model=GenerateResponse)
async def generate_content(
    body: GenerateRequest,
    request: Request,
    tenant_id: str = Depends(get_current_tenant),
    state: AppState = Depends(get_app_state),
    writer: GroundedContentWriter = Depends(get_writer),
) -> GenerateResponse:
    """同步多租户隔离 RAG 生成与三道防线核验接口。"""
    t_total = time.perf_counter()
    req_id = get_request_id()
    try:
        ws_cfg, _query_plan, evidences, sufficiency, retrieval_ms = (
            await _prepare_generation_context(state, tenant_id, body)
        )
    except CircuitBreakerOpenError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        log_structured_event(
            "rag_generation_upstream_failed",
            level="ERROR",
            error_type=type(exc).__name__,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Upstream generation failed: {exc}",
        ) from exc

    if sufficiency.level == SufficiencyLevel.INSUFFICIENT:
        refusal_md, verification, json_ld, timings_ms = _finalize_insufficient_artifacts(
            ws_cfg=ws_cfg,
            body=body,
            evidences=evidences,
            sufficiency=sufficiency,
            retrieval_ms=retrieval_ms,
            t_total=t_total,
        )
        zero_tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        await _record_generation_audit_and_log(
            state,
            request_id=req_id,
            tenant_id=tenant_id,
            body=body,
            sufficiency=sufficiency,
            verification=verification,
            cited_pages_count=0,
            timings_ms=timings_ms,
            token_usage=zero_tokens,
            stream=False,
        )
        return GenerateResponse(
            topic=body.topic,
            workspace_id=body.workspace_id,
            doc_id=body.doc_id,
            content_type=body.content_type,
            include_faq=body.include_faq,
            markdown_content=refusal_md,
            json_ld=json_ld,
            cited_pages=[],
            sufficiency=sufficiency,
            verification=verification,
            evidences=evidences,
            timings_ms=timings_ms,
            token_usage=zero_tokens,
            milvus_backend_used=state.milvus_store.backend_label,
            embedding_backend_used=state.embedder.active_backend,
        )

    eff_writer = _resolve_effective_writer(request, writer, ws_cfg, llm_guard=None)

    t_gen = time.perf_counter()
    try:
        async with state.generate_semaphore:
            markdown_content, _sys_prompt, _usr_prompt, token_usage = (
                await state.llm_guard.call(
                    eff_writer.generate_async,
                    topic=body.topic,
                    content_type=body.content_type,
                    include_faq=body.include_faq,
                    evidences=evidences,
                    sufficiency=sufficiency,
                )
            )
    except CircuitBreakerOpenError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        log_structured_event(
            "rag_generation_upstream_failed",
            level="ERROR",
            error_type=type(exc).__name__,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Upstream generation failed: {exc}",
        ) from exc
    generation_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)

    t_ver = time.perf_counter()
    verification = GroundingVerifier().verify(
        markdown_content=markdown_content,
        evidences=evidences,
        sufficiency=sufficiency,
    )
    json_ld = build_json_ld(
        markdown_content=markdown_content,
        topic=body.topic,
        content_type=body.content_type,
        cited_pages=verification.valid_cited_pages,
        sufficiency=sufficiency,
        brand_name=ws_cfg.brand_name,
        brand_url=ws_cfg.brand_url,
        brand_email=ws_cfg.brand_email,
        document_title=ws_cfg.document_title,
    )
    cited_pages = _build_cited_pages(evidences, verification.valid_cited_pages)
    verification_ms = round((time.perf_counter() - t_ver) * 1000.0, 2)
    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)

    timings_ms = {
        "retrieval_ms": retrieval_ms,
        "generation_ms": generation_ms,
        "verification_ms": verification_ms,
        "total_ms": total_ms,
    }

    await _record_generation_audit_and_log(
        state,
        request_id=req_id,
        tenant_id=tenant_id,
        body=body,
        sufficiency=sufficiency,
        verification=verification,
        cited_pages_count=len(cited_pages),
        timings_ms=timings_ms,
        token_usage=token_usage,
        stream=False,
    )

    return GenerateResponse(
        topic=body.topic,
        workspace_id=body.workspace_id,
        doc_id=body.doc_id,
        content_type=body.content_type,
        include_faq=body.include_faq,
        markdown_content=markdown_content,
        json_ld=json_ld,
        cited_pages=cited_pages,
        sufficiency=sufficiency,
        verification=verification,
        evidences=evidences,
        timings_ms=timings_ms,
        token_usage=token_usage,
        milvus_backend_used=state.milvus_store.backend_label,
        embedding_backend_used=state.embedder.active_backend,
    )


@router.post("/generate/stream")
async def generate_content_stream(
    body: GenerateRequest,
    request: Request,
    tenant_id: str = Depends(get_current_tenant),
    state: AppState = Depends(get_app_state),
    writer: GroundedContentWriter = Depends(get_writer),
) -> StreamingResponse:
    """SSE 流式品牌内容生成：stage -> gate -> delta -> schema -> verification -> done/error。"""
    t_total = time.perf_counter()
    req_id = get_request_id()
    sse_headers = {
        "Cache-Control": "no-cache, no-transform",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }

    try:
        ws_cfg, _query_plan, evidences, sufficiency, retrieval_ms = (
            await _prepare_generation_context(state, tenant_id, body)
        )
    except CircuitBreakerOpenError as exc:

        async def _breaker_error_stream() -> AsyncIterator[str]:
            yield _sse_event(
                "error",
                {
                    "error_code": "SERVICE_UNAVAILABLE",
                    "message": str(exc),
                    "request_id": req_id,
                },
            )

        return StreamingResponse(
            _breaker_error_stream(),
            media_type="text/event-stream",
            headers=sse_headers,
        )

    if sufficiency.level == SufficiencyLevel.INSUFFICIENT:
        refusal_md, verification, json_ld, timings_ms = _finalize_insufficient_artifacts(
            ws_cfg=ws_cfg,
            body=body,
            evidences=evidences,
            sufficiency=sufficiency,
            retrieval_ms=retrieval_ms,
            t_total=t_total,
        )
        zero_tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        async def _insufficient_stream() -> AsyncIterator[str]:
            yield _sse_event(
                "stage",
                {
                    "stage": "retrieval",
                    "status": "completed",
                    "timings_ms": {"retrieval_ms": retrieval_ms},
                },
            )
            yield _sse_event(
                "gate",
                {
                    "level": sufficiency.level.value,
                    "confidence": sufficiency.confidence,
                    "covered_aspects": sufficiency.covered_aspects,
                    "missing_aspects": sufficiency.missing_aspects,
                    "reason": sufficiency.reason,
                },
            )
            yield _sse_event("delta", {"content": refusal_md})
            yield _sse_event(
                "schema",
                {
                    "json_ld": json_ld,
                    "cited_pages": [],
                },
            )
            yield _sse_event("verification", verification.model_dump())
            yield _sse_event(
                "done",
                {
                    "sufficiency": sufficiency.level.value,
                    "timings_ms": timings_ms,
                    "token_usage": zero_tokens,
                },
            )
            await _record_generation_audit_and_log(
                state,
                request_id=req_id,
                tenant_id=tenant_id,
                body=body,
                sufficiency=sufficiency,
                verification=verification,
                cited_pages_count=0,
                timings_ms=timings_ms,
                token_usage=zero_tokens,
                stream=True,
            )

        return StreamingResponse(
            _insufficient_stream(),
            media_type="text/event-stream",
            headers=sse_headers,
        )

    eff_writer = _resolve_effective_writer(
        request, writer, ws_cfg, llm_guard=state.llm_guard
    )

    async def event_stream() -> AsyncIterator[str]:
        acquired = False
        stream_iter: Any = None
        next_task: asyncio.Task[Any] | None = None
        token_usage: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        delta_parts: list[str] = []
        full_markdown = ""

        def _consume_stream_item(item: dict[str, Any]) -> str | None:
            nonlocal token_usage, full_markdown
            item_type = item.get("type")
            if item_type == "delta":
                chunk_text = str(item.get("content") or "")
                if chunk_text:
                    delta_parts.append(chunk_text)
                    return _sse_event("delta", {"content": chunk_text})
            elif item_type == "usage":
                if isinstance(item.get("usage"), dict):
                    token_usage = {
                        "prompt_tokens": int(item["usage"].get("prompt_tokens", 0)),
                        "completion_tokens": int(
                            item["usage"].get("completion_tokens", 0)
                        ),
                        "total_tokens": int(item["usage"].get("total_tokens", 0)),
                    }
                if item.get("full_markdown") is not None:
                    full_markdown = str(item.get("full_markdown") or "")
            return None

        try:
            yield _sse_event(
                "stage",
                {
                    "stage": "retrieval",
                    "status": "completed",
                    "timings_ms": {"retrieval_ms": retrieval_ms},
                },
            )
            yield _sse_event(
                "gate",
                {
                    "level": sufficiency.level.value,
                    "confidence": sufficiency.confidence,
                    "covered_aspects": sufficiency.covered_aspects,
                    "missing_aspects": sufficiency.missing_aspects,
                    "reason": sufficiency.reason,
                },
            )

            while not acquired:
                if await request.is_disconnected():
                    return
                try:
                    await asyncio.wait_for(
                        state.generate_semaphore.acquire(), timeout=15.0
                    )
                    acquired = True
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        return
                    yield ": keep-alive\n\n"

            yield _sse_event(
                "stage",
                {"stage": "generation", "status": "started"},
            )

            t_gen = time.perf_counter()
            if getattr(eff_writer, "llm_guard", None) is not None:
                stream_iter = eff_writer.stream_generate_async(
                    topic=body.topic,
                    content_type=body.content_type,
                    include_faq=body.include_faq,
                    evidences=evidences,
                    sufficiency=sufficiency,
                )
                first_item = _STOP_SENTINEL
            else:

                async def _open_and_pull_first() -> tuple[Any, Any]:
                    it = eff_writer.stream_generate_async(
                        topic=body.topic,
                        content_type=body.content_type,
                        include_faq=body.include_faq,
                        evidences=evidences,
                        sufficiency=sufficiency,
                    )
                    try:
                        first = await it.__anext__()
                        return it, first
                    except StopAsyncIteration:
                        return it, _STOP_SENTINEL
                    except BaseException:
                        aclose_fn = getattr(it, "aclose", None)
                        if aclose_fn is not None:
                            try:
                                await aclose_fn()
                            except Exception:
                                pass
                        raise

                stream_iter, first_item = await state.llm_guard.call(
                    _open_and_pull_first
                )

            if first_item is not _STOP_SENTINEL:
                if isinstance(first_item, dict):
                    sse_chunk = _consume_stream_item(first_item)
                    if sse_chunk is not None:
                        yield sse_chunk
                if not await request.is_disconnected():
                    next_task = asyncio.create_task(stream_iter.__anext__())
            elif getattr(eff_writer, "llm_guard", None) is not None:
                next_task = asyncio.create_task(stream_iter.__anext__())

            while next_task is not None:
                done, _ = await asyncio.wait({next_task}, timeout=15.0)
                if not done:
                    if await request.is_disconnected():
                        return
                    yield ": keep-alive\n\n"
                    continue
                try:
                    item = next_task.result()
                except StopAsyncIteration:
                    next_task = None
                    break

                if isinstance(item, dict):
                    sse_chunk = _consume_stream_item(item)
                    if sse_chunk is not None:
                        yield sse_chunk

                if await request.is_disconnected():
                    next_task = None
                    return
                next_task = asyncio.create_task(stream_iter.__anext__())

            generation_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)
            markdown_content = (full_markdown or "".join(delta_parts)).strip()

            t_ver = time.perf_counter()
            verification: GroundingVerification = GroundingVerifier().verify(
                markdown_content=markdown_content,
                evidences=evidences,
                sufficiency=sufficiency,
            )
            json_ld = build_json_ld(
                markdown_content=markdown_content,
                topic=body.topic,
                content_type=body.content_type,
                cited_pages=verification.valid_cited_pages,
                sufficiency=sufficiency,
                brand_name=ws_cfg.brand_name,
                brand_url=ws_cfg.brand_url,
                brand_email=ws_cfg.brand_email,
                document_title=ws_cfg.document_title,
            )
            cited_pages = _build_cited_pages(evidences, verification.valid_cited_pages)
            verification_ms = round((time.perf_counter() - t_ver) * 1000.0, 2)
            total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
            timings_ms = {
                "retrieval_ms": retrieval_ms,
                "generation_ms": generation_ms,
                "verification_ms": verification_ms,
                "total_ms": total_ms,
            }

            yield _sse_event(
                "schema",
                {
                    "json_ld": json_ld,
                    "cited_pages": [c.model_dump() for c in cited_pages],
                },
            )
            yield _sse_event("verification", verification.model_dump())
            yield _sse_event(
                "done",
                {
                    "sufficiency": sufficiency.level.value,
                    "timings_ms": timings_ms,
                    "token_usage": token_usage,
                },
            )

            await _record_generation_audit_and_log(
                state,
                request_id=req_id,
                tenant_id=tenant_id,
                body=body,
                sufficiency=sufficiency,
                verification=verification,
                cited_pages_count=len(cited_pages),
                timings_ms=timings_ms,
                token_usage=token_usage,
                stream=True,
            )
        except asyncio.CancelledError:
            raise
        except CircuitBreakerOpenError as exc:
            yield _sse_event(
                "error",
                {
                    "error_code": "SERVICE_UNAVAILABLE",
                    "message": str(exc),
                    "request_id": req_id,
                },
            )
        except Exception as exc:
            yield _sse_event(
                "error",
                {
                    "error_code": "STREAM_GENERATION_FAILED",
                    "message": str(exc),
                    "request_id": req_id,
                },
            )
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    if next_task is not None and not next_task.done():
                        next_task.cancel()
                        try:
                            await next_task
                        except (Exception, asyncio.CancelledError):
                            pass
                    if stream_iter is not None:
                        aclose_fn = getattr(stream_iter, "aclose", None)
                        if aclose_fn is not None:
                            try:
                                await aclose_fn()
                            except Exception:
                                pass
                finally:
                    if acquired:
                        state.generate_semaphore.release()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers=sse_headers,
    )
