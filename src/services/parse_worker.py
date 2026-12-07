"""基于 spawn 上下文的 PDF 解析隔离进程池（严格控制 BLAS 线程数并防止内存膨胀）。"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import json
import multiprocessing
import os
from pathlib import Path
from typing import Any


def _init_worker() -> None:
    """在子进程导入任何 C 扩展前限制底层数学/推理库线程数。"""
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def run_parse_pdf_task(
    config_dict: dict[str, Any],
    *,
    enable_ocr: bool = True,
    enable_vlm: bool = False,
) -> dict[str, Any]:
    """在独立进程中执行单文档 PDF 解析与双层切片，返回轻量元数据摘要。"""
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    from src.config import RAGConfig
    from src.parser.chunker import SlideHierarchicalChunker
    from src.parser.pdf_parser import BrochurePDFParser

    cfg = RAGConfig.model_validate(config_dict)
    cfg.ensure_dirs()

    parser = BrochurePDFParser(cfg)
    pages = parser.parse(
        force_reparse=True,
        enable_ocr=enable_ocr,
        enable_vlm=enable_vlm,
    )
    for page in pages:
        page.doc_id = cfg.doc_id
    cfg.pages_json_path.write_text(
        json.dumps([p.model_dump() for p in pages], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    chunker = SlideHierarchicalChunker(cfg)
    chunks = chunker.chunk_pages(pages, persist=True, doc_id=cfg.doc_id)

    return {
        "doc_id": cfg.doc_id,
        "tenant_id": cfg.tenant_id,
        "workspace_id": cfg.workspace_id,
        "pages_count": len(pages),
        "chunks_count": len(chunks),
        "pages_json_path": str(cfg.pages_json_path),
        "chunks_json_path": str(cfg.chunks_json_path),
    }


class ParseProcessPool:
    """生命周期受控的 spawn 解析进程池，在受限环境自动降级为单工作线程。"""

    def __init__(self, max_workers: int = 1) -> None:
        self.max_workers = max(1, int(max_workers))
        self._executor: concurrent.futures.Executor | None = None
        self._is_thread_fallback = False
        self._closed = False
        self._init_executor()

    @property
    def mode(self) -> str:
        return "thread_fallback" if self._is_thread_fallback else "spawn_process"

    def _init_executor(self) -> None:
        if self._executor is not None or self._closed:
            return
        try:
            ctx = multiprocessing.get_context("spawn")
            self._executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=self.max_workers,
                mp_context=ctx,
                initializer=_init_worker,
            )
            self._is_thread_fallback = False
        except (PermissionError, OSError):
            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
                initializer=_init_worker,
            )
            self._is_thread_fallback = True

    def _switch_to_thread_fallback(self) -> None:
        old = self._executor
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            initializer=_init_worker,
        )
        self._is_thread_fallback = True
        if old is not None:
            try:
                old.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass

    async def run_parse(
        self,
        config: Any,
        *,
        enable_ocr: bool = True,
        enable_vlm: bool = False,
    ) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("ParseProcessPool 已关闭，无法提交新任务")
        if self._executor is None:
            self._init_executor()
        assert self._executor is not None

        if isinstance(config, dict):
            config_dict = dict(config)
        elif hasattr(config, "model_dump"):
            config_dict = config.model_dump(mode="json")
        else:
            raise TypeError("config 必须为 RAGConfig 或 dict")

        # 确保目录字段为可序列化字符串
        for key, val in list(config_dict.items()):
            if isinstance(val, Path):
                config_dict[key] = str(val)

        fn = functools.partial(
            run_parse_pdf_task,
            config_dict,
            enable_ocr=enable_ocr,
            enable_vlm=enable_vlm,
        )
        loop = asyncio.get_running_loop()
        try:
            return await loop.run_in_executor(self._executor, fn)
        except (PermissionError, OSError):
            if self._is_thread_fallback:
                raise
            self._switch_to_thread_fallback()
            assert self._executor is not None
            return await loop.run_in_executor(self._executor, fn)

    async def shutdown(self, wait: bool = True) -> None:
        self._closed = True
        executor = self._executor
        self._executor = None
        if executor is not None:
            await asyncio.to_thread(
                executor.shutdown, wait=wait, cancel_futures=True
            )
