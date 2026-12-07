"""应用生命周期状态管理与后台 PDF 解析调度。"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.api.auth import TenantKeyResolver, set_active_key_resolver
from src.api.db import SQLiteManager
from src.api.logging_utils import (
    log_structured_event,
    reset_log_context,
    set_log_context,
)
from src.api.middleware import TokenBucketLimiter
from src.config import RAGConfig
from src.indexing.bm25_store import BM25LexicalStore
from src.indexing.embedder import EmbeddingService
from src.indexing.milvus_store import MilvusVectorStore
from src.models import Chunk
from src.services.parse_worker import ParseProcessPool
from src.services.resilience import OutboundCallGuard
from src.services.task_queue import TaskQueueBackend, build_task_queue

logger = logging.getLogger(__name__)


@dataclass
class AppState:
    """FastAPI 共享运行态容器。"""

    config: RAGConfig
    db: SQLiteManager
    key_resolver: TenantKeyResolver
    rate_limiter: TokenBucketLimiter
    milvus_store: MilvusVectorStore
    embedder: EmbeddingService
    parse_pool: ParseProcessPool
    llm_guard: OutboundCallGuard = field(default_factory=OutboundCallGuard)
    task_queue: TaskQueueBackend | None = None
    milvus_write_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    workspace_bm25_locks: dict[tuple[str, str], asyncio.Lock] = field(
        default_factory=dict
    )
    generate_semaphore: asyncio.Semaphore = field(
        default_factory=lambda: asyncio.Semaphore(4)
    )
    background_tasks: set[asyncio.Task[Any]] = field(default_factory=set)

    def get_workspace_bm25_lock(self, tenant_id: str, workspace_id: str) -> asyncio.Lock:
        key = (tenant_id, workspace_id)
        lock = self.workspace_bm25_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self.workspace_bm25_locks[key] = lock
        return lock


async def startup_app_state(config: RAGConfig | None = None) -> AppState:
    """初始化数据库、恢复僵尸任务、同步租户密钥、初始化向量库、任务队列与出口熔断器。"""
    cfg = config or RAGConfig.from_env()
    cfg.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.tenants_root_dir.mkdir(parents=True, exist_ok=True)

    db = SQLiteManager(cfg.sqlite_db_path)
    await db.init_db()
    await db.recover_zombie_tasks()

    key_resolver = TenantKeyResolver()
    allow_dev_default = bool(getattr(cfg, "allow_dev_default_key", False))
    await key_resolver.sync_from_config_and_db(
        db,
        cfg.tenant_api_keys_raw,
        allow_dev_default=allow_dev_default,
    )
    set_active_key_resolver(key_resolver)

    rate_limiter = TokenBucketLimiter(
        rpm=cfg.rate_limit_rpm,
        burst=cfg.rate_limit_burst,
        redis_url=cfg.redis_url,
    )
    milvus_store = await asyncio.to_thread(MilvusVectorStore, cfg)
    embedder = EmbeddingService(cfg)
    parse_pool = ParseProcessPool(max_workers=1)
    max_gen = max(1, int(getattr(cfg, "max_concurrent_generations", 4)))
    llm_guard = OutboundCallGuard(
        max_concurrency=max_gen,
        timeout_seconds=float(getattr(cfg, "upstream_timeout_seconds", 60.0)),
        max_attempts=max(1, int(getattr(cfg, "upstream_max_retries", 3))),
        failure_threshold=max(1, int(getattr(cfg, "circuit_breaker_threshold", 5))),
        recovery_timeout=float(
            getattr(cfg, "circuit_breaker_recovery_seconds", 30.0)
        ),
    )

    state = AppState(
        config=cfg,
        db=db,
        key_resolver=key_resolver,
        rate_limiter=rate_limiter,
        milvus_store=milvus_store,
        embedder=embedder,
        parse_pool=parse_pool,
        llm_guard=llm_guard,
        task_queue=None,
        generate_semaphore=asyncio.Semaphore(max_gen),
    )

    async def _job_handler(payload: dict[str, Any]) -> None:
        tenant_id = str(payload["tenant_id"])
        workspace_id = str(payload["workspace_id"])
        req_id = str(payload.get("request_id") or "")
        tokens = set_log_context(
            request_id=req_id,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
        )
        try:
            await _run_parse_pipeline_task(
                state,
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                doc_id=str(payload["doc_id"]),
                task_id=str(payload["task_id"]),
                pdf_path=Path(str(payload["pdf_path"])),
                brand_name=payload.get("brand_name"),
                brand_url=payload.get("brand_url"),
                brand_email=payload.get("brand_email"),
                document_title=payload.get("document_title"),
                request_id=req_id,
            )
        finally:
            reset_log_context(tokens)

    async def _on_timeout(task_id: str, doc_id: str, error_code: str) -> None:
        await db.mark_task_timeout(
            task_id,
            doc_id,
            error_code=error_code or "TASK_TIMEOUT",
            error_message="Document processing timed out",
        )
        log_structured_event(
            "document_ingest_timeout",
            level="WARNING",
            task_id=task_id,
            doc_id=doc_id,
            error_code=error_code or "TASK_TIMEOUT",
        )

    milvus_mode = milvus_store.backend_label
    if getattr(milvus_store, "_local_backend", None) is not None and "lite" not in milvus_mode.lower():
        milvus_mode = f"lite_fallback ({milvus_mode})"

    state.task_queue = await build_task_queue(
        cfg,
        milvus_mode,
        _job_handler,
        on_timeout=_on_timeout,
    )
    return state


async def shutdown_app_state(state: AppState) -> None:
    """优雅关闭任务队列、后台任务、进程池、限流器与 SQLite 连接。"""
    if state.task_queue is not None:
        await state.task_queue.close()

    pending = list(state.background_tasks)
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)

    if state.parse_pool is not None:
        await state.parse_pool.shutdown(wait=True)

    await state.rate_limiter.close()
    set_active_key_resolver(None)
    await state.db.close()


def _load_chunks_from_json(chunks_json_path: Path, doc_id: str) -> list[Chunk]:
    raw_items = json.loads(chunks_json_path.read_text(encoding="utf-8"))
    chunks: list[Chunk] = []
    for item in raw_items:
        chunk = Chunk.model_validate(item)
        if not chunk.doc_id or chunk.doc_id == "default":
            chunk.doc_id = doc_id
        chunks.append(chunk)
    return chunks


async def _cleanup_aborted_doc_indexes(
    state: AppState,
    *,
    tenant_id: str,
    workspace_id: str,
    doc_id: str,
    scoped_cfg: RAGConfig,
) -> None:
    async with state.milvus_write_lock:
        await asyncio.to_thread(
            state.milvus_store.delete_document_chunks,
            tenant_id,
            workspace_id,
            doc_id,
        )
    bm25_lock = state.get_workspace_bm25_lock(tenant_id, workspace_id)
    async with bm25_lock:
        bm25_store = BM25LexicalStore(scoped_cfg)
        await asyncio.to_thread(bm25_store.delete_document_chunks, doc_id)


async def _run_parse_pipeline_task(
    state: AppState,
    *,
    tenant_id: str,
    workspace_id: str,
    doc_id: str,
    task_id: str,
    pdf_path: Path,
    brand_name: str | None = None,
    brand_url: str | None = None,
    brand_email: str | None = None,
    document_title: str | None = None,
    request_id: str = "",
) -> None:
    scoped_cfg = state.config.scoped_copy(
        tenant_id,
        workspace_id,
        doc_id,
        pdf_path=pdf_path,
        brand_name=brand_name,
        brand_url=brand_url,
        brand_email=brand_email,
        document_title=document_title,
    )
    t_parse = time.perf_counter()
    try:
        if await state.db.is_document_aborting(doc_id):
            return

        await state.db.update_task_progress(
            task_id,
            status="PROCESSING",
            stage="parsing_pdf",
            progress_pct=15,
        )
        parse_res = await state.parse_pool.run_parse(
            scoped_cfg,
            enable_ocr=True,
            enable_vlm=False,
        )

        if await state.db.is_document_aborting(doc_id):
            return

        chunks_json_path = Path(
            str(parse_res.get("chunks_json_path") or scoped_cfg.chunks_json_path)
        )
        pages_count = int(parse_res.get("pages_count") or 0)
        chunks = await asyncio.to_thread(_load_chunks_from_json, chunks_json_path, doc_id)

        await state.db.update_task_progress(
            task_id,
            status="PROCESSING",
            stage="embedding",
            progress_pct=55,
        )
        texts = [c.contextual_text for c in chunks]
        vectors, dim, emb_backend = await asyncio.to_thread(
            state.embedder.embed_documents, texts
        )

        if await state.db.is_document_aborting(doc_id):
            return

        await state.db.update_task_progress(
            task_id,
            status="PROCESSING",
            stage="indexing",
            progress_pct=80,
        )

        async with state.milvus_write_lock:
            if await state.db.is_document_aborting(doc_id):
                return
            await asyncio.to_thread(
                state.milvus_store.upsert_document_chunks,
                tenant_id,
                workspace_id,
                doc_id,
                chunks,
                vectors,
                dim,
                emb_backend,
            )

        bm25_lock = state.get_workspace_bm25_lock(tenant_id, workspace_id)
        async with bm25_lock:
            if await state.db.is_document_aborting(doc_id):
                await _cleanup_aborted_doc_indexes(
                    state,
                    tenant_id=tenant_id,
                    workspace_id=workspace_id,
                    doc_id=doc_id,
                    scoped_cfg=scoped_cfg,
                )
                return
            bm25_store = BM25LexicalStore(scoped_cfg)
            await asyncio.to_thread(bm25_store.upsert_document_chunks, doc_id, chunks)

        if await state.db.is_document_aborting(doc_id):
            await _cleanup_aborted_doc_indexes(
                state,
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                doc_id=doc_id,
                scoped_cfg=scoped_cfg,
            )
            return

        parse_ms = round((time.perf_counter() - t_parse) * 1000.0, 2)
        await state.db.mark_document_completed(
            doc_id,
            pages_count=pages_count,
            chunks_count=len(chunks),
        )
        await state.db.update_task_progress(
            task_id,
            status="COMPLETED",
            stage="completed",
            progress_pct=100,
        )
        await state.db.insert_audit_log(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            doc_id=doc_id,
            request_id=request_id,
            event_type="document_parse",
            status="COMPLETED",
            detail={"pages_count": pages_count, "chunks_count": len(chunks)},
            latency_ms=parse_ms,
            parse_ms=parse_ms,
        )
        log_structured_event(
            "document_ingest_completed",
            doc_id=doc_id,
            task_id=task_id,
            parse_ms=parse_ms,
            pages_count=pages_count,
            chunks_count=len(chunks),
            queue_mode=state.task_queue.mode if state.task_queue is not None else "in_process",
        )
    except asyncio.CancelledError:
        logger.info("Background parse task cancelled: doc_id=%s task_id=%s", doc_id, task_id)
        raise
    except Exception as exc:
        logger.exception("Background parse task failed: doc_id=%s task_id=%s", doc_id, task_id)
        if not await state.db.is_document_aborting(doc_id):
            await state.db.mark_document_failed(doc_id, str(exc))
            await state.db.update_task_progress(
                task_id,
                status="FAILED",
                stage="failed",
                progress_pct=100,
                error_code="PARSE_FAILED",
                error_message=str(exc),
            )


def enqueue_parse_task(
    state: AppState,
    *,
    tenant_id: str,
    workspace_id: str,
    doc_id: str,
    task_id: str,
    pdf_path: Path,
    brand_name: str | None = None,
    brand_url: str | None = None,
    brand_email: str | None = None,
    document_title: str | None = None,
    request_id: str = "",
) -> asyncio.Task[Any]:
    """登记并调度后台异步解析任务。"""
    task = asyncio.create_task(
        _run_parse_pipeline_task(
            state,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            doc_id=doc_id,
            task_id=task_id,
            pdf_path=pdf_path,
            brand_name=brand_name,
            brand_url=brand_url,
            brand_email=brand_email,
            document_title=document_title,
            request_id=request_id,
        )
    )
    state.background_tasks.add(task)
    task.add_done_callback(state.background_tasks.discard)
    return task
