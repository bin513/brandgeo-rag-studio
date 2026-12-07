"""双模任务队列（arq + Redis / 进程内 asyncio.Queue）与 Milvus Lite 单进程拓扑保护。"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Awaitable, Callable

from arq import create_pool
from arq.connections import ArqRedis, RedisSettings

from src.api.logging_utils import log_structured_event, set_log_context
from src.config import RAGConfig
from src.models import Chunk

logger = logging.getLogger(__name__)

JobHandler = Callable[[dict[str, Any]], Awaitable[None]]
TimeoutCallback = Callable[[str, str, str], Awaitable[None]]


class TaskQueueBackend(ABC):
    """异步文档解析任务队列抽象基类。"""

    @property
    @abstractmethod
    def mode(self) -> str:
        """队列运行模式标识（in_process 或 arq_redis）。"""

    @property
    @abstractmethod
    def topology_guard_triggered(self) -> bool:
        """是否触发了 Milvus Lite 单进程锁拓扑保护强制降级。"""

    @abstractmethod
    async def start(self) -> None:
        """启动队列消费或连接池。"""

    @abstractmethod
    async def enqueue_parse_job(self, payload: dict[str, Any]) -> str:
        """投递文档解析任务并返回任务 ID。"""

    @abstractmethod
    async def probe_health(self) -> dict[str, Any]:
        """探活当前队列后端并返回健康状态字典。"""

    @abstractmethod
    async def close(self) -> None:
        """优雅关闭队列消费者与底层连接池。"""


class InProcessTaskQueue(TaskQueueBackend):
    """进程内 asyncio.Queue 异步消费队列（支持单任务超时熔断与优雅停机）。"""

    def __init__(
        self,
        job_handler: JobHandler,
        task_timeout_seconds: float | int = 300,
        on_timeout: TimeoutCallback | None = None,
        topology_guard_triggered: bool = False,
    ) -> None:
        self._job_handler = job_handler
        self.task_timeout_seconds = max(0.01, float(task_timeout_seconds))
        self._on_timeout = on_timeout
        self._topology_guard_triggered = bool(topology_guard_triggered)
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None
        self._in_flight_task: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def mode(self) -> str:
        return "in_process"

    @property
    def topology_guard_triggered(self) -> bool:
        return self._topology_guard_triggered

    async def start(self) -> None:
        if self._closed:
            self._closed = False
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(
                self._consume_loop(),
                name="brandgeo-inprocess-queue-worker",
            )

    async def _consume_loop(self) -> None:
        try:
            while not self._closed:
                payload = await self._queue.get()
                task_id = str(payload.get("task_id") or "")
                doc_id = str(payload.get("doc_id") or "")
                try:
                    self._in_flight_task = asyncio.create_task(
                        self._job_handler(payload)
                    )
                    try:
                        await asyncio.wait_for(
                            self._in_flight_task,
                            timeout=self.task_timeout_seconds,
                        )
                    except asyncio.TimeoutError:
                        log_structured_event(
                            "task_execution_timeout",
                            level="WARNING",
                            task_id=task_id,
                            doc_id=doc_id,
                            tenant_id=str(payload.get("tenant_id") or ""),
                            workspace_id=str(payload.get("workspace_id") or ""),
                            timeout_seconds=self.task_timeout_seconds,
                        )
                        if self._on_timeout is not None:
                            try:
                                await self._on_timeout(
                                    task_id, doc_id, "TASK_TIMEOUT"
                                )
                            except Exception:
                                logger.exception(
                                    "on_timeout callback failed for task_id=%s doc_id=%s",
                                    task_id,
                                    doc_id,
                                )
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.exception(
                            "InProcessTaskQueue job_handler raised unhandled error for task_id=%s",
                            task_id,
                        )
                    finally:
                        self._in_flight_task = None
                finally:
                    self._queue.task_done()
        except asyncio.CancelledError:
            in_flight = self._in_flight_task
            if in_flight is not None and not in_flight.done():
                in_flight.cancel()
                await asyncio.gather(in_flight, return_exceptions=True)
            self._in_flight_task = None
            raise

    async def enqueue_parse_job(self, payload: dict[str, Any]) -> str:
        if self._closed:
            raise RuntimeError("InProcessTaskQueue 已关闭，无法入队新任务")
        if self._worker_task is None or self._worker_task.done():
            await self.start()
        job_payload = dict(payload)
        task_id = str(job_payload.get("task_id") or uuid.uuid4().hex)
        job_payload.setdefault("task_id", task_id)
        await self._queue.put(job_payload)
        return task_id

    async def probe_health(self) -> dict[str, Any]:
        return {
            "mode": "in_process",
            "healthy": True,
            "topology_guard_triggered": self._topology_guard_triggered,
            "queued_jobs": self._queue.qsize(),
        }

    async def close(self) -> None:
        self._closed = True
        in_flight = self._in_flight_task
        worker = self._worker_task
        if in_flight is not None and not in_flight.done():
            in_flight.cancel()
        if worker is not None and not worker.done():
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        if in_flight is not None and not in_flight.done():
            await asyncio.gather(in_flight, return_exceptions=True)
        self._worker_task = None
        self._in_flight_task = None


class ArqRedisTaskQueue(TaskQueueBackend):
    """基于 arq + Redis 的分布式持久化异步解析任务队列。"""

    def __init__(
        self,
        redis_url: str,
        *,
        topology_guard_triggered: bool = False,
        probe_timeout: float = 1.2,
    ) -> None:
        self.redis_url = redis_url.strip()
        self._topology_guard_triggered = bool(topology_guard_triggered)
        self.probe_timeout = max(0.2, float(probe_timeout))
        self._pool: ArqRedis | None = None

    @property
    def mode(self) -> str:
        return "arq_redis"

    @property
    def topology_guard_triggered(self) -> bool:
        return self._topology_guard_triggered

    async def start(self) -> None:
        if self._pool is None:
            settings = RedisSettings.from_dsn(self.redis_url)
            self._pool = await asyncio.wait_for(
                create_pool(settings),
                timeout=self.probe_timeout,
            )

    async def enqueue_parse_job(self, payload: dict[str, Any]) -> str:
        if self._pool is None:
            await self.start()
        assert self._pool is not None
        job_payload = dict(payload)
        job = await self._pool.enqueue_job("arq_ingest_document", job_payload)
        return str(
            getattr(job, "job_id", None)
            or job_payload.get("task_id")
            or ""
        )

    async def probe_health(self) -> dict[str, Any]:
        try:
            if self._pool is not None:
                pong = await asyncio.wait_for(
                    self._pool.ping(),
                    timeout=self.probe_timeout,
                )
            else:
                import redis.asyncio as aioredis

                client = aioredis.from_url(
                    self.redis_url,
                    socket_connect_timeout=self.probe_timeout,
                    socket_timeout=self.probe_timeout,
                )
                try:
                    pong = await asyncio.wait_for(
                        client.ping(),
                        timeout=self.probe_timeout,
                    )
                finally:
                    await client.aclose()
            return {
                "mode": "arq_redis",
                "healthy": bool(pong),
                "topology_guard_triggered": self._topology_guard_triggered,
            }
        except Exception as exc:
            return {
                "mode": "arq_redis",
                "healthy": False,
                "topology_guard_triggered": self._topology_guard_triggered,
                "error": str(exc),
            }

    async def close(self) -> None:
        if self._pool is not None:
            pool = self._pool
            self._pool = None
            try:
                if hasattr(pool, "aclose"):
                    await pool.aclose()
                else:
                    await pool.close()
            except Exception:
                pass


async def build_task_queue(
    config: RAGConfig,
    milvus_mode: str,
    job_handler: JobHandler,
    on_timeout: TimeoutCallback | None = None,
) -> TaskQueueBackend:
    """根据 Milvus 运行拓扑与 Redis 可用性构造安全任务队列，必要时触发单进程保护降级。"""
    task_timeout = float(getattr(config, "task_timeout_seconds", 300) or 300)
    redis_url = (config.redis_url or "").strip()

    if redis_url and "lite" in (milvus_mode or "").lower():
        log_structured_event(
            "milvus_lite_single_process_lock_protection",
            level="WARNING",
            milvus_mode=milvus_mode,
            reason="Redis queue disabled because Milvus Lite only supports single-process access",
            fallback_mode="in_process",
        )
        queue = InProcessTaskQueue(
            job_handler=job_handler,
            task_timeout_seconds=task_timeout,
            on_timeout=on_timeout,
            topology_guard_triggered=True,
        )
        await queue.start()
        return queue

    if redis_url:
        try:
            import redis.asyncio as aioredis

            client = aioredis.from_url(
                redis_url,
                socket_connect_timeout=1.2,
                socket_timeout=1.2,
            )
            try:
                pong = await asyncio.wait_for(client.ping(), timeout=1.2)
                if not pong:
                    raise ConnectionError("Redis ping returned falsy")
            finally:
                await client.aclose()

            arq_queue = ArqRedisTaskQueue(redis_url=redis_url)
            await arq_queue.start()
            return arq_queue
        except Exception as exc:
            log_structured_event(
                "redis_unavailable_fallback_in_process",
                level="WARNING",
                error=str(exc),
                fallback_mode="in_process",
            )
            queue = InProcessTaskQueue(
                job_handler=job_handler,
                task_timeout_seconds=task_timeout,
                on_timeout=on_timeout,
                topology_guard_triggered=False,
            )
            await queue.start()
            return queue

    queue = InProcessTaskQueue(
        job_handler=job_handler,
        task_timeout_seconds=task_timeout,
        on_timeout=on_timeout,
        topology_guard_triggered=False,
    )
    await queue.start()
    return queue


def _load_chunks_from_json(chunks_json_path: Path, doc_id: str) -> list[Chunk]:
    raw_items = json.loads(chunks_json_path.read_text(encoding="utf-8"))
    chunks: list[Chunk] = []
    for item in raw_items:
        chunk = Chunk.model_validate(item)
        if not chunk.doc_id or chunk.doc_id == "default":
            chunk.doc_id = doc_id
        chunks.append(chunk)
    return chunks


async def _worker_startup(ctx: dict[str, Any]) -> None:
    from src.api.db import SQLiteManager
    from src.indexing.embedder import EmbeddingService
    from src.indexing.milvus_store import MilvusVectorStore
    from src.services.parse_worker import ParseProcessPool

    cfg = RAGConfig.from_env()
    db = SQLiteManager(cfg.sqlite_db_path)
    await db.init_db()
    ctx["config"] = cfg
    ctx["db"] = db
    ctx["milvus_store"] = await asyncio.to_thread(MilvusVectorStore, cfg)
    ctx["embedder"] = EmbeddingService(cfg)
    ctx["parse_pool"] = ParseProcessPool(max_workers=1)


async def _worker_shutdown(ctx: dict[str, Any]) -> None:
    parse_pool = ctx.get("parse_pool")
    if parse_pool is not None:
        await parse_pool.shutdown(wait=True)
    db = ctx.get("db")
    if db is not None:
        await db.close()


async def arq_ingest_document(ctx: dict[str, Any], payload: dict[str, Any]) -> None:
    """arq Worker 消费的独立文档解析与双路索引任务入口。"""
    from src.api.db import SQLiteManager
    from src.indexing.bm25_store import BM25LexicalStore
    from src.indexing.embedder import EmbeddingService
    from src.indexing.milvus_store import MilvusVectorStore
    from src.services.parse_worker import ParseProcessPool

    tenant_id = str(payload["tenant_id"])
    workspace_id = str(payload["workspace_id"])
    doc_id = str(payload["doc_id"])
    task_id = str(payload["task_id"])
    pdf_path = Path(str(payload["pdf_path"]))
    request_id = str(payload.get("request_id") or "")

    set_log_context(
        request_id=request_id,
        tenant_id=tenant_id,
        workspace_id=workspace_id,
    )

    cfg: RAGConfig = ctx.get("config") or RAGConfig.from_env()
    own_db = False
    db: SQLiteManager | None = ctx.get("db")
    if db is None:
        db = SQLiteManager(cfg.sqlite_db_path)
        await db.init_db()
        own_db = True

    milvus_store: MilvusVectorStore = ctx.get("milvus_store") or await asyncio.to_thread(
        MilvusVectorStore, cfg
    )
    embedder: EmbeddingService = ctx.get("embedder") or EmbeddingService(cfg)
    own_pool = False
    parse_pool: ParseProcessPool | None = ctx.get("parse_pool")
    if parse_pool is None:
        parse_pool = ParseProcessPool(max_workers=1)
        own_pool = True

    scoped_cfg = cfg.scoped_copy(
        tenant_id,
        workspace_id,
        doc_id,
        pdf_path=pdf_path,
        brand_name=payload.get("brand_name"),
        brand_url=payload.get("brand_url"),
        brand_email=payload.get("brand_email"),
        document_title=payload.get("document_title"),
    )
    t_start = time.perf_counter()

    try:
        if await db.is_document_aborting(doc_id):
            return

        await db.update_task_progress(
            task_id,
            status="PROCESSING",
            stage="parsing_pdf",
            progress_pct=15,
        )
        parse_res = await parse_pool.run_parse(
            scoped_cfg,
            enable_ocr=True,
            enable_vlm=False,
        )
        if await db.is_document_aborting(doc_id):
            return

        chunks_json_path = Path(
            str(parse_res.get("chunks_json_path") or scoped_cfg.chunks_json_path)
        )
        pages_count = int(parse_res.get("pages_count") or 0)
        chunks = await asyncio.to_thread(_load_chunks_from_json, chunks_json_path, doc_id)

        await db.update_task_progress(
            task_id,
            status="PROCESSING",
            stage="embedding",
            progress_pct=55,
        )
        texts = [c.contextual_text for c in chunks]
        vectors, dim, emb_backend = await asyncio.to_thread(
            embedder.embed_documents, texts
        )
        if await db.is_document_aborting(doc_id):
            return

        await db.update_task_progress(
            task_id,
            status="PROCESSING",
            stage="indexing",
            progress_pct=80,
        )
        await asyncio.to_thread(
            milvus_store.upsert_document_chunks,
            tenant_id,
            workspace_id,
            doc_id,
            chunks,
            vectors,
            dim,
            emb_backend,
        )
        bm25_store = BM25LexicalStore(scoped_cfg)
        await asyncio.to_thread(bm25_store.upsert_document_chunks, doc_id, chunks)

        if await db.is_document_aborting(doc_id):
            await asyncio.to_thread(
                milvus_store.delete_document_chunks,
                tenant_id,
                workspace_id,
                doc_id,
            )
            await asyncio.to_thread(bm25_store.delete_document_chunks, doc_id)
            return

        parse_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        await db.mark_document_completed(
            doc_id,
            pages_count=pages_count,
            chunks_count=len(chunks),
        )
        await db.update_task_progress(
            task_id,
            status="COMPLETED",
            stage="completed",
            progress_pct=100,
        )
        audit_kwargs: dict[str, Any] = {
            "tenant_id": tenant_id,
            "workspace_id": workspace_id,
            "doc_id": doc_id,
            "request_id": request_id,
            "event_type": "document_parse",
            "status": "COMPLETED",
            "detail": {"pages_count": pages_count, "chunks_count": len(chunks)},
            "latency_ms": parse_ms,
        }
        if "parse_ms" in inspect.signature(db.insert_audit_log).parameters:
            audit_kwargs["parse_ms"] = parse_ms
        await db.insert_audit_log(**audit_kwargs)
        log_structured_event(
            "document_ingest_completed",
            doc_id=doc_id,
            task_id=task_id,
            parse_ms=parse_ms,
            pages_count=pages_count,
            chunks_count=len(chunks),
            queue_mode="arq_redis",
        )
    except Exception as exc:
        logger.exception("arq_ingest_document failed: doc_id=%s task_id=%s", doc_id, task_id)
        if not await db.is_document_aborting(doc_id):
            await db.mark_document_failed(doc_id, str(exc))
            await db.update_task_progress(
                task_id,
                status="FAILED",
                stage="failed",
                progress_pct=100,
                error_code="PARSE_FAILED",
                error_message=str(exc),
            )
        raise
    finally:
        if own_pool:
            await parse_pool.shutdown(wait=True)
        if own_db:
            await db.close()


class WorkerSettings:
    """arq Worker 进程启动配置（用于 arq src.services.task_queue.WorkerSettings）。"""

    functions = [arq_ingest_document]
    on_startup = _worker_startup
    on_shutdown = _worker_shutdown
    job_timeout = int(os.getenv("TASK_TIMEOUT_SECONDS", "300") or "300")
    max_jobs = 2
    redis_settings = RedisSettings.from_dsn(
        os.getenv("REDIS_URL", "").strip() or "redis://localhost:6379/0"
    )
