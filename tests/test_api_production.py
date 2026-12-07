"""模块 2～4 生产级多租户异步 RAG 微服务全量离线验收测试套件。"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, AsyncIterator

import aiosqlite
import httpx
import pymupdf
import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport

from api_server import create_app
from src.api.db import SQLiteManager
from src.api.deps import get_writer
from src.api.logging_utils import (
    log_structured_event,
    redact_sensitive_data,
    reset_log_context,
    set_log_context,
)
from src.config import RAGConfig
from src.generation.writer import GroundedContentWriter, ThinkTagStreamFilter
from src.indexing.bm25_store import BM25LexicalStore
from src.indexing.milvus_store import build_safe_tenant_filter
from src.models import RetrievedEvidence, SufficiencyLevel, SufficiencyReport
from src.services.resilience import (
    CircuitBreaker,
    CircuitBreakerOpenError,
    OutboundCallGuard,
)
from src.services.task_queue import InProcessTaskQueue, build_task_queue

TENANT_A_KEY = "bgk_prod_tenant_a_alpha_101"
TENANT_B_KEY = "bgk_prod_tenant_b_beta_202"
INVALID_KEY = "bgk_prod_invalid_key_999"


def _make_config(tmp_path: Path, **overrides: Any) -> RAGConfig:
    """构建完全离线、路径隔离在 tmp_path 的生产级测试配置。"""
    base_kwargs: dict[str, Any] = {
        "project_root": tmp_path,
        "pdf_path": tmp_path / "placeholder.pdf",
        "parsed_dir": tmp_path / "parsed",
        "index_dir": tmp_path / "index",
        "outputs_dir": tmp_path / "outputs",
        "sqlite_db_path": tmp_path / "runtime" / "brandgeo.sqlite3",
        "tenants_root_dir": tmp_path / "tenants",
        "milvus_uri": "http://127.0.0.1:19999",
        "milvus_lite_path": tmp_path / "index" / "prod_milvus.db",
        "milvus_collection": "brand_rag_prod_test",
        "llm_api_key": "",
        "embedding_provider": "hash",
        "enable_vlm_enrichment": False,
        "enable_reranker": False,
        "min_dense_score_threshold": 0.05,
        "min_rrf_score_threshold": 0.001,
        "redis_url": "",
        "rate_limit_rpm": 1200,
        "rate_limit_burst": 200,
        "max_pdf_pages": 50,
        "max_upload_mb": 10,
        "task_timeout_seconds": 30,
        "upstream_timeout_seconds": 10.0,
        "upstream_max_retries": 2,
        "circuit_breaker_threshold": 3,
        "circuit_breaker_recovery_seconds": 30.0,
        "max_concurrent_generations": 4,
        "allow_dev_default_key": False,
        "tenant_api_keys_raw": f"tenant_a:{TENANT_A_KEY},tenant_b:{TENANT_B_KEY}",
    }
    base_kwargs.update(overrides)
    return RAGConfig(**base_kwargs)


def _make_pdf_bytes(
    pages_text: list[str] | None = None,
    *,
    encrypt: bool = False,
) -> bytes:
    """使用 PyMuPDF 在内存中生成合法 PDF（可选多页或 AES-256 加密）。"""
    texts = pages_text or [
        (
            "SolarPulse Inverter Whitepaper\n"
            "SolarPulse achieved TOP 1 AI citation and 98.5% conversion efficiency.\n"
            "Verified 42% sales growth with 6.5x organic traffic across 1200 sites."
        )
    ]
    doc = pymupdf.open()
    for body in texts:
        page = doc.new_page(width=960, height=540)
        page.insert_text((60, 100), body, fontsize=16)

    if encrypt:
        return doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner_pw_test",
            user_pw="user_pw_test",
        )
    return doc.tobytes()


class _RecordingMockWriter(GroundedContentWriter):
    """可控离线 Mock Writer：记录非 INSUFFICIENT 场景下的真实 LLM 调用次数。"""

    def __init__(
        self,
        config: RAGConfig,
        *,
        markdown_override: str | None = None,
    ) -> None:
        super().__init__(config)
        self.llm_calls = 0
        self.markdown_override = markdown_override

    def _build_mock_markdown(self, evidences: list[RetrievedEvidence]) -> str:
        if self.markdown_override is not None:
            return self.markdown_override
        pnum = evidences[0].page_num if evidences else 1
        snippet = (evidences[0].full_page_text.splitlines()[0] if evidences else "Brand Metrics").strip()
        return (
            f"# {snippet} Brief\n\n"
            f"> **导语**：{snippet} verified with strict page grounding.\n\n"
            "## Core Metrics\n"
            f"SolarPulse achieved TOP 1 AI citation and 98.5% efficiency with 42% sales growth [P{pnum}].\n"
        )

    async def generate_async(
        self,
        topic: str,
        content_type: str,
        include_faq: bool,
        evidences: list[RetrievedEvidence],
        sufficiency: SufficiencyReport,
    ) -> tuple[str, str, str, dict[str, int]]:
        system_prompt, user_prompt, refusal_md = self.build_prompts(
            topic=topic,
            content_type=content_type,
            include_faq=include_faq,
            evidences=evidences,
            sufficiency=sufficiency,
        )
        if refusal_md is not None:
            return (
                refusal_md,
                system_prompt,
                user_prompt,
                {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            )
        self.llm_calls += 1
        md = self._build_mock_markdown(evidences)
        return (
            md,
            system_prompt,
            user_prompt,
            {"prompt_tokens": 110, "completion_tokens": 70, "total_tokens": 180},
        )

    async def stream_generate_async(
        self,
        topic: str,
        content_type: str,
        include_faq: bool,
        evidences: list[RetrievedEvidence],
        sufficiency: SufficiencyReport,
    ) -> AsyncIterator[dict[str, Any]]:
        system_prompt, user_prompt, refusal_md = self.build_prompts(
            topic=topic,
            content_type=content_type,
            include_faq=include_faq,
            evidences=evidences,
            sufficiency=sufficiency,
        )
        if refusal_md is not None:
            yield {"type": "delta", "content": refusal_md}
            yield {
                "type": "usage",
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "full_markdown": refusal_md,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
            return

        self.llm_calls += 1
        md = self._build_mock_markdown(evidences)
        raw_stream = f"<think>hidden reasoning draft</think>\n```markdown\n{md}\n```"
        flt = ThinkTagStreamFilter()
        emitted: list[str] = []
        for idx in range(0, len(raw_stream), 9):
            piece = flt.feed(raw_stream[idx : idx + 9])
            if piece:
                emitted.append(piece)
                yield {"type": "delta", "content": piece}
        tail = flt.flush()
        if tail:
            emitted.append(tail)
            yield {"type": "delta", "content": tail}

        yield {
            "type": "usage",
            "usage": {"prompt_tokens": 130, "completion_tokens": 90, "total_tokens": 220},
            "full_markdown": "".join(emitted).strip(),
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
        }


class _SlowDisconnectMockWriter(GroundedContentWriter):
    """在首个 delta 后挂起等待的流式 Mock Writer，用于模拟客户端中途断连。"""

    def __init__(self, config: RAGConfig) -> None:
        super().__init__(config)
        self.closed_event = asyncio.Event()

    async def stream_generate_async(
        self,
        topic: str,
        content_type: str,
        include_faq: bool,
        evidences: list[RetrievedEvidence],
        sufficiency: SufficiencyReport,
    ) -> AsyncIterator[dict[str, Any]]:
        pnum = evidences[0].page_num if evidences else 1
        try:
            yield {"type": "delta", "content": f"first-chunk [P{pnum}] "}
            await asyncio.sleep(30.0)
            yield {"type": "delta", "content": "unreachable-tail"}
        finally:
            self.closed_event.set()


class _FailingMockWriter(GroundedContentWriter):
    """每次调用都抛出指定上游异常的 Mock Writer，用于触发重试与熔断。"""

    def __init__(self, config: RAGConfig, exc_factory: Any) -> None:
        super().__init__(config)
        self.exc_factory = exc_factory
        self.attempts = 0

    async def generate_async(
        self,
        topic: str,
        content_type: str,
        include_faq: bool,
        evidences: list[RetrievedEvidence],
        sufficiency: SufficiencyReport,
    ) -> tuple[str, str, str, dict[str, int]]:
        self.attempts += 1
        raise self.exc_factory()


async def _poll_task_until_terminal(
    client: httpx.AsyncClient,
    task_id: str,
    api_key: str,
    *,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while loop.time() < deadline:
        resp = await client.get(
            f"/api/v1/tasks/{task_id}",
            headers={"X-API-Key": api_key},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        if data["status"] in ("COMPLETED", "FAILED"):
            return data
        await asyncio.sleep(0.05)
    raise AssertionError(f"Task {task_id} did not reach terminal state within {timeout_s}s")


def _parse_sse_events(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.split("\n\n"):
        lines = [ln for ln in block.splitlines() if ln.strip() and not ln.startswith(":")]
        if not lines:
            continue
        ev_type = ""
        data_lines: list[str] = []
        for ln in lines:
            if ln.startswith("event:"):
                ev_type = ln[len("event:") :].strip()
            elif ln.startswith("data:"):
                data_lines.append(ln[len("data:") :].strip())
        if ev_type and data_lines:
            events.append((ev_type, json.loads("\n".join(data_lines))))
    return events


def _assert_error(resp: httpx.Response, expected_status: int, expected_code: str) -> dict[str, Any]:
    assert resp.status_code == expected_status, resp.text
    req_id = resp.headers.get("X-Request-ID")
    assert req_id
    body = resp.json()
    assert set(body.keys()) == {"error_code", "message", "request_id"}
    assert body["error_code"] == expected_code
    assert body["request_id"] == req_id
    return body


def test_config_resilience_env_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证模块 2 新增韧性与任务调度环境变量加载及 scoped_copy 兼容性。"""
    monkeypatch.setenv("TASK_TIMEOUT_SECONDS", "180")
    monkeypatch.setenv("UPSTREAM_TIMEOUT_SECONDS", "45.5")
    monkeypatch.setenv("UPSTREAM_MAX_RETRIES", "4")
    monkeypatch.setenv("CIRCUIT_BREAKER_THRESHOLD", "7")
    monkeypatch.setenv("CIRCUIT_BREAKER_RECOVERY_SECONDS", "12.5")
    monkeypatch.setenv("MAX_CONCURRENT_GENERATIONS", "6")
    monkeypatch.setenv("ALLOW_DEV_DEFAULT_KEY", "false")

    cfg = RAGConfig.from_env()
    assert cfg.task_timeout_seconds == 180
    assert cfg.upstream_timeout_seconds == pytest.approx(45.5)
    assert cfg.upstream_max_retries == 4
    assert cfg.circuit_breaker_threshold == 7
    assert cfg.circuit_breaker_recovery_seconds == pytest.approx(12.5)
    assert cfg.max_concurrent_generations == 6
    assert cfg.allow_dev_default_key is False

    scoped = cfg.scoped_copy("tenant_x", "ws_y", "doc_z")
    assert scoped.task_timeout_seconds == 180
    assert scoped.circuit_breaker_threshold == 7
    assert scoped.max_concurrent_generations == 6


@pytest.mark.asyncio
async def test_security_auth_idor_filter_injection_and_screenshot_traversal(
    tmp_path: Path,
) -> None:
    """验证 401 鉴权、跨租户 IDOR 403/404、过滤表达式注入拦截、路由 422 与截图路径穿越防护。"""
    # 1) build_safe_tenant_filter 注入拦截校验
    valid_expr = build_safe_tenant_filter("tenant_a", "ws_01", "doc_99")
    assert valid_expr == 'tenant_id == "tenant_a" and workspace_id == "ws_01" and doc_id == "doc_99"'

    for bad_id in (
        'tenant_a" or 1==1',
        "ws; drop table",
        "../../etc/passwd",
        "bad$id",
        "",
        "x" * 65,
    ):
        with pytest.raises(ValueError):
            build_safe_tenant_filter(bad_id)
        with pytest.raises(ValueError):
            build_safe_tenant_filter("tenant_a", workspace_id=bad_id)
        with pytest.raises(ValueError):
            build_safe_tenant_filter("tenant_a", workspace_id="default", doc_id=bad_id)

    # 2) API 鉴权、422 参数拦截、跨租户 IDOR 与截图越权校验
    cfg = _make_config(tmp_path)
    app = create_app(cfg)
    pdf_bytes = _make_pdf_bytes()

    async with LifespanManager(app):
        state = app.state.app_state
        async with httpx.AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 401 未授权（缺 Key 与非法 Key）
            _assert_error(await client.get("/api/v1/workspaces"), 401, "UNAUTHORIZED")
            _assert_error(
                await client.get("/api/v1/workspaces", headers={"X-API-Key": INVALID_KEY}),
                401,
                "UNAUTHORIZED",
            )

            # 路由 422 注入字符串拦截
            _assert_error(
                await client.get(
                    "/api/v1/workspaces/ws;drop",
                    headers={"X-API-Key": TENANT_A_KEY},
                ),
                422,
                "VALIDATION_ERROR",
            )
            _assert_error(
                await client.get(
                    "/api/v1/tasks/task$bad",
                    headers={"X-API-Key": TENANT_A_KEY},
                ),
                422,
                "VALIDATION_ERROR",
            )
            _assert_error(
                await client.delete(
                    "/api/v1/documents/doc!bad",
                    headers={"X-API-Key": TENANT_A_KEY},
                ),
                422,
                "VALIDATION_ERROR",
            )
            _assert_error(
                await client.post(
                    "/api/v1/generate",
                    headers={"X-API-Key": TENANT_A_KEY},
                    json={"topic": "test", "workspace_id": "bad ws", "doc_id": "doc_1"},
                ),
                422,
                "VALIDATION_ERROR",
            )

            # Tenant A 创建私有工作空间并上传文档
            r_ws = await client.post(
                "/api/v1/workspaces",
                headers={"X-API-Key": TENANT_A_KEY},
                json={"workspace_id": "ws_alpha", "brand_name": "SolarPulse"},
            )
            assert r_ws.status_code == 201

            r_up = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                data={"workspace_id": "ws_alpha"},
                files={"file": ("alpha.pdf", pdf_bytes, "application/pdf")},
            )
            assert r_up.status_code == 202
            doc_id = r_up.json()["doc_id"]
            task_id = r_up.json()["task_id"]
            done = await _poll_task_until_terminal(client, task_id, TENANT_A_KEY)
            assert done["status"] == "COMPLETED"

            # Tenant B 跨租户 IDOR 拦截（workspace_id / doc_id / task_id 全返回 403）
            _assert_error(
                await client.get(
                    "/api/v1/workspaces/ws_alpha",
                    headers={"X-API-Key": TENANT_B_KEY},
                ),
                403,
                "FORBIDDEN",
            )
            _assert_error(
                await client.get(
                    "/api/v1/workspaces/ws_alpha/documents",
                    headers={"X-API-Key": TENANT_B_KEY},
                ),
                403,
                "FORBIDDEN",
            )
            _assert_error(
                await client.post(
                    "/api/v1/documents/upload",
                    headers={"X-API-Key": TENANT_B_KEY},
                    data={"workspace_id": "ws_alpha"},
                    files={"file": ("hijack.pdf", pdf_bytes, "application/pdf")},
                ),
                403,
                "FORBIDDEN",
            )
            _assert_error(
                await client.get(
                    f"/api/v1/tasks/{task_id}",
                    headers={"X-API-Key": TENANT_B_KEY},
                ),
                403,
                "FORBIDDEN",
            )
            _assert_error(
                await client.delete(
                    f"/api/v1/documents/{doc_id}",
                    headers={"X-API-Key": TENANT_B_KEY},
                ),
                403,
                "FORBIDDEN",
            )
            _assert_error(
                await client.get(
                    f"/api/v1/documents/{doc_id}/pages/1/image",
                    headers={"X-API-Key": TENANT_B_KEY},
                ),
                403,
                "FORBIDDEN",
            )
            _assert_error(
                await client.post(
                    "/api/v1/generate",
                    headers={"X-API-Key": TENANT_B_KEY},
                    json={"topic": "SolarPulse", "workspace_id": "ws_alpha"},
                ),
                403,
                "FORBIDDEN",
            )
            _assert_error(
                await client.post(
                    "/api/v1/generate",
                    headers={"X-API-Key": TENANT_B_KEY},
                    json={"topic": "SolarPulse", "workspace_id": "default", "doc_id": doc_id},
                ),
                403,
                "FORBIDDEN",
            )

            # 不存在资源返回 404
            _assert_error(
                await client.get(
                    "/api/v1/workspaces/ws_nonexistent",
                    headers={"X-API-Key": TENANT_A_KEY},
                ),
                404,
                "NOT_FOUND",
            )
            _assert_error(
                await client.get(
                    "/api/v1/tasks/task_nonexistent",
                    headers={"X-API-Key": TENANT_A_KEY},
                ),
                404,
                "NOT_FOUND",
            )
            _assert_error(
                await client.delete(
                    "/api/v1/documents/doc_nonexistent",
                    headers={"X-API-Key": TENANT_A_KEY},
                ),
                404,
                "NOT_FOUND",
            )

            # 截图端点正常访问、非法页码与路径穿越拦截
            r_img = await client.get(
                f"/api/v1/documents/{doc_id}/pages/1/image",
                headers={"X-API-Key": TENANT_A_KEY},
            )
            assert r_img.status_code == 200
            assert r_img.headers["content-type"].startswith("image/png")

            _assert_error(
                await client.get(
                    f"/api/v1/documents/{doc_id}/pages/0/image",
                    headers={"X-API-Key": TENANT_A_KEY},
                ),
                422,
                "VALIDATION_ERROR",
            )
            _assert_error(
                await client.get(
                    f"/api/v1/documents/{doc_id}/pages/999/image",
                    headers={"X-API-Key": TENANT_A_KEY},
                ),
                404,
                "NOT_FOUND",
            )

            scoped_cfg = state.config.scoped_copy("tenant_a", "ws_alpha", doc_id)
            pages_payload = json.loads(scoped_cfg.pages_json_path.read_text(encoding="utf-8"))
            pages_payload[0]["image_path"] = "../../../../etc/passwd"
            scoped_cfg.pages_json_path.write_text(
                json.dumps(pages_payload, ensure_ascii=False), encoding="utf-8"
            )
            _assert_error(
                await client.get(
                    f"/api/v1/documents/{doc_id}/pages/1/image",
                    headers={"X-API-Key": TENANT_A_KEY},
                ),
                403,
                "FORBIDDEN",
            )


@pytest.mark.asyncio
async def test_two_level_isolation_upload_dedup_conflict_and_cascade_delete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证两级隔离、415/413 上传校验、SHA-256 幂等复用、409 处理中删除拦截及三方删除一致性。"""
    cfg = _make_config(tmp_path, max_pdf_pages=2, max_upload_mb=1)
    app = create_app(cfg)
    mock_writer = _RecordingMockWriter(cfg)
    app.dependency_overrides[get_writer] = lambda: mock_writer

    pdf_ws1 = _make_pdf_bytes(
        [
            "SolarPulse Inverter Whitepaper\n"
            "SolarPulse achieved TOP 1 AI citation and 98.5% efficiency with 42% sales growth."
        ]
    )
    pdf_ws2 = _make_pdf_bytes(
        [
            "AquaGrid Turbine Handbook\n"
            "AquaGrid hydro turbine delivers 72% energy yield and 12x lifespan."
        ]
    )
    pdf_tb = _make_pdf_bytes(
        [
            "QuantumVault Storage Architecture\n"
            "QuantumVault NVMe array reaches 40x throughput and 99.99% uptime."
        ]
    )

    async with LifespanManager(app):
        state = app.state.app_state
        async with httpx.AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 创建同租户两工作空间 ws_one / ws_two，以及租户 B 的同名 ws_one
            for key, wid in (
                (TENANT_A_KEY, "ws_one"),
                (TENANT_A_KEY, "ws_two"),
                (TENANT_B_KEY, "ws_one"),
            ):
                resp = await client.post(
                    "/api/v1/workspaces",
                    headers={"X-API-Key": key},
                    json={"workspace_id": wid},
                )
                assert resp.status_code == 201

            # 415 校验：非 PDF / 损坏 PDF / 加密 PDF
            _assert_error(
                await client.post(
                    "/api/v1/documents/upload",
                    headers={"X-API-Key": TENANT_A_KEY},
                    data={"workspace_id": "ws_one"},
                    files={"file": ("bad.txt", b"plain text content", "application/pdf")},
                ),
                415,
                "UNSUPPORTED_MEDIA_TYPE",
            )
            _assert_error(
                await client.post(
                    "/api/v1/documents/upload",
                    headers={"X-API-Key": TENANT_A_KEY},
                    data={"workspace_id": "ws_one"},
                    files={"file": ("corrupt.pdf", b"%PDF-1.7\nbroken", "application/pdf")},
                ),
                415,
                "UNSUPPORTED_MEDIA_TYPE",
            )
            _assert_error(
                await client.post(
                    "/api/v1/documents/upload",
                    headers={"X-API-Key": TENANT_A_KEY},
                    data={"workspace_id": "ws_one"},
                    files={
                        "file": (
                            "enc.pdf",
                            _make_pdf_bytes(encrypt=True),
                            "application/pdf",
                        )
                    },
                ),
                415,
                "UNSUPPORTED_MEDIA_TYPE",
            )

            # 413 校验：页数超限与体积超限
            _assert_error(
                await client.post(
                    "/api/v1/documents/upload",
                    headers={"X-API-Key": TENANT_A_KEY},
                    data={"workspace_id": "ws_one"},
                    files={
                        "file": (
                            "too_many_pages.pdf",
                            _make_pdf_bytes(["p1", "p2", "p3"]),
                            "application/pdf",
                        )
                    },
                ),
                413,
                "PAYLOAD_TOO_LARGE",
            )
            _assert_error(
                await client.post(
                    "/api/v1/documents/upload",
                    headers={"X-API-Key": TENANT_A_KEY},
                    data={"workspace_id": "ws_one"},
                    files={
                        "file": (
                            "oversize.pdf",
                            b"%PDF-1.4\n" + b"0" * (1024 * 1024 + 512),
                            "application/pdf",
                        )
                    },
                ),
                413,
                "PAYLOAD_TOO_LARGE",
            )

            # 分别上传至 tenant_a/ws_one, tenant_a/ws_two, tenant_b/ws_one
            r_a1 = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                data={"workspace_id": "ws_one"},
                files={"file": ("solar.pdf", pdf_ws1, "application/pdf")},
            )
            r_a2 = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                data={"workspace_id": "ws_two"},
                files={"file": ("aqua.pdf", pdf_ws2, "application/pdf")},
            )
            r_b1 = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_B_KEY},
                data={"workspace_id": "ws_one"},
                files={"file": ("quantum.pdf", pdf_tb, "application/pdf")},
            )
            assert r_a1.status_code == 202
            assert r_a2.status_code == 202
            assert r_b1.status_code == 202
            doc_a1 = r_a1.json()["doc_id"]
            doc_a2 = r_a2.json()["doc_id"]
            doc_b1 = r_b1.json()["doc_id"]

            for key, tid in (
                (TENANT_A_KEY, r_a1.json()["task_id"]),
                (TENANT_A_KEY, r_a2.json()["task_id"]),
                (TENANT_B_KEY, r_b1.json()["task_id"]),
            ):
                res = await _poll_task_until_terminal(client, tid, key)
                assert res["status"] == "COMPLETED"

            # SHA-256 幂等复用：同空间二次上传返回 200 + reused=True；force=true 强制新建；异空间不复用
            r_reuse = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                data={"workspace_id": "ws_one"},
                files={"file": ("solar_dup.pdf", pdf_ws1, "application/pdf")},
            )
            assert r_reuse.status_code == 200
            assert r_reuse.json()["reused"] is True
            assert r_reuse.json()["doc_id"] == doc_a1

            r_force = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                data={"workspace_id": "ws_one", "force": "true"},
                files={"file": ("solar_force.pdf", pdf_ws1, "application/pdf")},
            )
            assert r_force.status_code == 202
            assert r_force.json()["reused"] is False
            assert r_force.json()["doc_id"] != doc_a1
            force_done = await _poll_task_until_terminal(
                client, r_force.json()["task_id"], TENANT_A_KEY
            )
            assert force_done["status"] == "COMPLETED"

            r_cross_ws = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                data={"workspace_id": "ws_two"},
                files={"file": ("solar_in_ws2.pdf", pdf_ws1, "application/pdf")},
            )
            assert r_cross_ws.status_code == 202
            assert r_cross_ws.json()["doc_id"] != doc_a1
            cross_ws_done = await _poll_task_until_terminal(
                client, r_cross_ws.json()["task_id"], TENANT_A_KEY
            )
            assert cross_ws_done["status"] == "COMPLETED"

            # 两级隔离校验：
            # tenant_a/ws_one 能命中 SolarPulse，不能命中 QuantumVault；
            # tenant_b/ws_one 不能命中 SolarPulse
            r_hit_a1 = await client.post(
                "/api/v1/generate",
                headers={"X-API-Key": TENANT_A_KEY},
                json={
                    "topic": "SolarPulse Inverter 98.5% conversion efficiency",
                    "workspace_id": "ws_one",
                    "doc_id": doc_a1,
                },
            )
            assert r_hit_a1.status_code == 200
            assert r_hit_a1.json()["sufficiency"]["level"] in ("SUFFICIENT", "PARTIAL")
            assert all(ev["doc_id"] == doc_a1 for ev in r_hit_a1.json()["evidences"])

            r_miss_b = await client.post(
                "/api/v1/generate",
                headers={"X-API-Key": TENANT_B_KEY},
                json={
                    "topic": "SolarPulse Inverter conversion efficiency",
                    "workspace_id": "ws_one",
                },
            )
            assert r_miss_b.status_code == 200
            assert all(ev["doc_id"] == doc_b1 for ev in r_miss_b.json()["evidences"])

            r_miss_a2 = await client.post(
                "/api/v1/generate",
                headers={"X-API-Key": TENANT_A_KEY},
                json={
                    "topic": "QuantumVault NVMe array throughput",
                    "workspace_id": "ws_two",
                    "doc_id": doc_a2,
                },
            )
            assert r_miss_a2.status_code == 200
            assert all(ev["doc_id"] == doc_a2 for ev in r_miss_a2.json()["evidences"])

            # 409 Conflict 处理中删除拦截 + 删除后 Milvus/BM25/磁盘/SQLite 四方全清
            gate_event = asyncio.Event()
            orig_run_parse = state.parse_pool.run_parse

            async def _paused_parse(*args: Any, **kwargs: Any) -> dict[str, Any]:
                await gate_event.wait()
                return await orig_run_parse(*args, **kwargs)

            monkeypatch.setattr(state.parse_pool, "run_parse", _paused_parse)
            slow_pdf = _make_pdf_bytes(["WindCore Offshore Rotor 18MW capacity."])
            r_slow_up = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                data={"workspace_id": "ws_two"},
                files={"file": ("windcore.pdf", slow_pdf, "application/pdf")},
            )
            assert r_slow_up.status_code == 202
            slow_doc_id = r_slow_up.json()["doc_id"]
            slow_task_id = r_slow_up.json()["task_id"]

            _assert_error(
                await client.delete(
                    f"/api/v1/documents/{slow_doc_id}",
                    headers={"X-API-Key": TENANT_A_KEY},
                ),
                409,
                "CONFLICT",
            )
            gate_event.set()
            slow_done = await _poll_task_until_terminal(client, slow_task_id, TENANT_A_KEY)
            assert slow_done["status"] == "COMPLETED"

            scoped_slow = state.config.scoped_copy("tenant_a", "ws_two", slow_doc_id)
            q_vec, _, _ = state.embedder.embed_query("WindCore Offshore Rotor")
            assert state.milvus_store.search_scoped(
                q_vec, "tenant_a", "ws_two", top_k=5, doc_id=slow_doc_id
            )
            assert BM25LexicalStore(scoped_slow).search_scoped(
                "WindCore", top_k=5, doc_id=slow_doc_id
            )
            slow_doc_dir = (
                state.config.tenants_root_dir
                / "tenant_a"
                / "workspaces"
                / "ws_two"
                / "docs"
                / slow_doc_id
            )
            assert slow_doc_dir.exists()

            r_del = await client.delete(
                f"/api/v1/documents/{slow_doc_id}",
                headers={"X-API-Key": TENANT_A_KEY},
            )
            assert r_del.status_code == 200
            del_body = r_del.json()
            assert del_body["status"] == "DELETED"
            assert del_body["deleted_milvus_chunks"] >= 1
            assert del_body["deleted_bm25_chunks"] >= 1
            assert (
                state.milvus_store.search_scoped(
                    q_vec, "tenant_a", "ws_two", top_k=5, doc_id=slow_doc_id
                )
                == []
            )
            assert (
                BM25LexicalStore(scoped_slow).search_scoped(
                    "WindCore", top_k=5, doc_id=slow_doc_id
                )
                == []
            )
            assert not slow_doc_dir.exists()
            listed_ids = {
                d["doc_id"]
                for d in (
                    await client.get(
                        "/api/v1/workspaces/ws_two/documents",
                        headers={"X-API-Key": TENANT_A_KEY},
                    )
                ).json()["documents"]
            }
            assert slow_doc_id not in listed_ids


@pytest.mark.asyncio
async def test_sse_stream_short_circuit_and_semaphore_recovery_on_disconnect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 SSE 分型事件序列、INSUFFICIENT 零 LLM 短路及客户端中途断连后并发信号量立即释放。"""
    cfg = _make_config(tmp_path, max_concurrent_generations=1)
    app = create_app(cfg)
    mock_writer = _RecordingMockWriter(cfg)
    app.dependency_overrides[get_writer] = lambda: mock_writer

    pdf_bytes = _make_pdf_bytes()
    async with LifespanManager(app):
        state = app.state.app_state
        async with httpx.AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 1) INSUFFICIENT 短路：Mock Writer 0 次调用 & 不实例化 AsyncOpenAI
            import openai

            def _forbid_openai(*args: Any, **kwargs: Any) -> Any:
                raise AssertionError("OpenAI client must not be constructed on INSUFFICIENT")

            monkeypatch.setattr(openai, "AsyncOpenAI", _forbid_openai)

            async with client.stream(
                "POST",
                "/api/v1/generate/stream",
                headers={"X-API-Key": TENANT_A_KEY},
                json={"topic": "SolarPulse Inverter efficiency"},
            ) as r_insuf:
                assert r_insuf.status_code == 200
                raw_insuf = (await r_insuf.aread()).decode("utf-8")

            insuf_events = _parse_sse_events(raw_insuf)
            insuf_types = [t for t, _ in insuf_events]
            assert insuf_types == ["stage", "gate", "delta", "schema", "verification", "done"]
            assert next(d for t, d in insuf_events if t == "gate")["level"] == "INSUFFICIENT"
            assert mock_writer.llm_calls == 0

            # 上传并解析文档使后续检索达到 SUFFICIENT
            r_up = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                files={"file": ("solar.pdf", pdf_bytes, "application/pdf")},
            )
            assert r_up.status_code == 202
            doc_id = r_up.json()["doc_id"]
            done = await _poll_task_until_terminal(client, r_up.json()["task_id"], TENANT_A_KEY)
            assert done["status"] == "COMPLETED"

            # 2) 完整 SSE 流式事件序列校验
            async with client.stream(
                "POST",
                "/api/v1/generate/stream",
                headers={"X-API-Key": TENANT_A_KEY},
                json={"topic": "SolarPulse TOP 1 98.5% efficiency", "doc_id": doc_id},
            ) as r_ok:
                assert r_ok.status_code == 200
                raw_ok = (await r_ok.aread()).decode("utf-8")

            events = _parse_sse_events(raw_ok)
            collapsed: list[str] = []
            for t, _ in events:
                if not collapsed or collapsed[-1] != t:
                    collapsed.append(t)
            assert collapsed == ["stage", "gate", "stage", "delta", "schema", "verification", "done"]
            merged_md = "".join(d["content"] for t, d in events if t == "delta")
            assert "<think" not in merged_md.lower()
            assert "hidden reasoning" not in merged_md
            assert mock_writer.llm_calls == 1

            # 3) 客户端中途断连取消后，生成并发信号量 (size=1) 必须立即释放且后续请求不死锁
            slow_writer = _SlowDisconnectMockWriter(cfg)
            app.dependency_overrides[get_writer] = lambda: slow_writer

            async with client.stream(
                "POST",
                "/api/v1/generate/stream",
                headers={"X-API-Key": TENANT_A_KEY},
                json={"topic": "SolarPulse TOP 1 98.5% efficiency", "doc_id": doc_id},
            ) as r_abort:
                assert r_abort.status_code == 200
                saw_first_delta = False
                async for line in r_abort.aiter_lines():
                    if "first-chunk" in line:
                        saw_first_delta = True
                        break
                assert saw_first_delta is True

            await asyncio.wait_for(slow_writer.closed_event.wait(), timeout=3.0)
            await asyncio.sleep(0.05)
            assert not state.generate_semaphore.locked()

            # 换回正常 Writer，连续发起流式与同步请求验证无死锁
            app.dependency_overrides[get_writer] = lambda: mock_writer
            async with client.stream(
                "POST",
                "/api/v1/generate/stream",
                headers={"X-API-Key": TENANT_A_KEY},
                json={"topic": "SolarPulse TOP 1 98.5% efficiency", "doc_id": doc_id},
            ) as r_follow_stream:
                assert r_follow_stream.status_code == 200
                follow_events = _parse_sse_events(
                    (await r_follow_stream.aread()).decode("utf-8")
                )
            assert follow_events[-1][0] == "done"

            r_follow_sync = await client.post(
                "/api/v1/generate",
                headers={"X-API-Key": TENANT_A_KEY},
                json={"topic": "SolarPulse TOP 1 98.5% efficiency", "doc_id": doc_id},
            )
            assert r_follow_sync.status_code == 200
            assert mock_writer.llm_calls == 3


@pytest.mark.asyncio
async def test_dual_mode_queue_topology_guard_and_task_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """验证 REDIS_URL 非空 + Milvus Lite 拓扑保护自动降级及 InProcessTaskQueue 任务超时 TASK_TIMEOUT。"""
    caplog.set_level(logging.INFO, logger="brandgeo.telemetry")

    # 1) 单元测试 build_task_queue 的 Milvus Lite 单进程拓扑保护
    async def _noop_handler(_payload: dict[str, Any]) -> None:
        return None

    cfg_guard = _make_config(tmp_path / "unit_guard", redis_url="redis://127.0.0.1:6379/0")
    q_guard = await build_task_queue(cfg_guard, "lite", _noop_handler)
    try:
        assert q_guard.mode == "in_process"
        assert q_guard.topology_guard_triggered is True
        health_info = await q_guard.probe_health()
        assert health_info["mode"] == "in_process"
        assert health_info["topology_guard_triggered"] is True
    finally:
        await q_guard.close()

    # 2) 单元测试 InProcessTaskQueue 超时回调触发 TASK_TIMEOUT
    timed_out: list[tuple[str, str, str]] = []

    async def _slow_job(_payload: dict[str, Any]) -> None:
        await asyncio.sleep(5.0)

    async def _on_timeout(task_id: str, doc_id: str, code: str) -> None:
        timed_out.append((task_id, doc_id, code))

    q_timeout = InProcessTaskQueue(
        _slow_job,
        task_timeout_seconds=0.08,
        on_timeout=_on_timeout,
    )
    await q_timeout.start()
    try:
        await q_timeout.enqueue_parse_job(
            {"task_id": "t_timeout_1", "doc_id": "d_timeout_1", "tenant_id": "t1", "workspace_id": "w1"}
        )
        await asyncio.sleep(0.25)
        assert timed_out == [("t_timeout_1", "d_timeout_1", "TASK_TIMEOUT")]
    finally:
        await q_timeout.close()

    # 3) 端到端 Lifespan 启动：REDIS_URL 非空 + 本地回退拓扑触发保护，/readyz 暴露 topology_guard_triggered=True
    cfg_api = _make_config(
        tmp_path / "api_guard",
        redis_url="redis://127.0.0.1:6379/0",
        milvus_uri="http://127.0.0.1:19999",
    )
    app = create_app(cfg_api)
    async with LifespanManager(app):
        state = app.state.app_state
        assert state.task_queue is not None
        assert state.task_queue.mode == "in_process"
        assert state.task_queue.topology_guard_triggered is True

        async with httpx.AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            r_ready = await client.get("/readyz")
            assert r_ready.status_code == 200
            ready = r_ready.json()
            assert ready["status"] == "ready"
            assert ready["queue"]["mode"] == "in_process"
            assert ready["queue"]["topology_guard_triggered"] is True

            # 4) 端到端任务超时：缩短队列超时并阻塞解析，任务与文档应自动标记 FAILED (TASK_TIMEOUT)
            assert isinstance(state.task_queue, InProcessTaskQueue)
            state.task_queue.task_timeout_seconds = 0.12

            async def _hanging_parse(*args: Any, **kwargs: Any) -> dict[str, Any]:
                await asyncio.sleep(5.0)
                return {}

            monkeypatch.setattr(state.parse_pool, "run_parse", _hanging_parse)
            r_up = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                files={"file": ("timeout.pdf", _make_pdf_bytes(), "application/pdf")},
            )
            assert r_up.status_code == 202
            doc_id = r_up.json()["doc_id"]
            task_id = r_up.json()["task_id"]

            term = await _poll_task_until_terminal(client, task_id, TENANT_A_KEY, timeout_s=5.0)
            assert term["status"] == "FAILED"
            assert term["error_code"] == "TASK_TIMEOUT"

            doc_row = await state.db.get_document(doc_id)
            assert doc_row is not None
            assert doc_row["status"] == "FAILED"

    guard_events = [
        json.loads(rec.message)
        for rec in caplog.records
        if rec.name == "brandgeo.telemetry"
        and '"event":"milvus_lite_single_process_lock_protection"' in rec.message
    ]
    assert len(guard_events) >= 1


@pytest.mark.asyncio
async def test_outbound_call_guard_retries_and_circuit_breaker_lifecycle(
    tmp_path: Path,
) -> None:
    """验证 OutboundCallGuard 退避重试、4xx 不重试、熔断器三态转换及 API 503/SSE error 映射。"""
    req = httpx.Request("POST", "https://api.example.invalid/v1/chat/completions")

    def _http_status_err(code: int) -> httpx.HTTPStatusError:
        resp = httpx.Response(code, request=req)
        return httpx.HTTPStatusError(f"HTTP {code}", request=req, response=resp)

    # 1) 429 / 503 / Timeout 自动退避重试并成功（async call & sync call_sync）
    guard_ok = OutboundCallGuard(
        max_concurrency=2,
        timeout_seconds=1.0,
        max_attempts=3,
        failure_threshold=3,
        recovery_timeout=0.2,
    )
    async_attempts = 0

    async def _flaky_async() -> str:
        nonlocal async_attempts
        async_attempts += 1
        if async_attempts == 1:
            raise _http_status_err(429)
        if async_attempts == 2:
            raise _http_status_err(503)
        return "ok-async"

    assert await guard_ok.call(_flaky_async) == "ok-async"
    assert async_attempts == 3
    assert guard_ok.circuit_breaker.state == "CLOSED"
    assert guard_ok.circuit_breaker.failure_count == 0

    timeout_attempts = 0

    async def _flaky_timeout() -> str:
        nonlocal timeout_attempts
        timeout_attempts += 1
        if timeout_attempts == 1:
            await asyncio.sleep(0.2)
        return "ok-after-timeout"

    guard_timeout = OutboundCallGuard(
        max_concurrency=2,
        timeout_seconds=0.05,
        max_attempts=2,
        failure_threshold=3,
        recovery_timeout=0.2,
    )
    assert await guard_timeout.call(_flaky_timeout) == "ok-after-timeout"
    assert timeout_attempts == 2

    sync_attempts = 0

    def _flaky_sync() -> str:
        nonlocal sync_attempts
        sync_attempts += 1
        if sync_attempts == 1:
            raise _http_status_err(503)
        return "ok-sync"

    assert guard_ok.call_sync(_flaky_sync) == "ok-sync"
    assert sync_attempts == 2

    # 2) 401 / 400 不重试直接抛出，且不累加熔断失败计数
    for non_retry_code in (401, 400):
        calls = 0

        async def _client_err(code: int = non_retry_code) -> None:
            nonlocal calls
            calls += 1
            raise _http_status_err(code)

        with pytest.raises(httpx.HTTPStatusError):
            await guard_ok.call(_client_err)
        assert calls == 1
    assert guard_ok.circuit_breaker.failure_count == 0
    assert guard_ok.circuit_breaker.state == "CLOSED"

    # 3) 连续故障打开熔断器 -> 快速拒绝 -> 冷却后 HALF_OPEN 探测恢复 CLOSED
    guard_cb = OutboundCallGuard(
        max_concurrency=2,
        timeout_seconds=1.0,
        max_attempts=1,
        failure_threshold=2,
        recovery_timeout=0.12,
    )

    async def _always_503() -> str:
        raise _http_status_err(503)

    for _ in range(2):
        with pytest.raises(httpx.HTTPStatusError):
            await guard_cb.call(_always_503)

    assert guard_cb.circuit_breaker.state == "OPEN"
    probe_invoked = 0

    async def _should_not_run() -> str:
        nonlocal probe_invoked
        probe_invoked += 1
        return "never"

    with pytest.raises(CircuitBreakerOpenError):
        await guard_cb.call(_should_not_run)
    assert probe_invoked == 0

    await asyncio.sleep(0.15)
    assert guard_cb.circuit_breaker.state == "HALF_OPEN"

    # HALF_OPEN 探测失败应重新回到 OPEN
    with pytest.raises(httpx.HTTPStatusError):
        await guard_cb.call(_always_503)
    assert guard_cb.circuit_breaker.state == "OPEN"

    # 再次冷却后 HALF_OPEN 探测成功，恢复 CLOSED
    await asyncio.sleep(0.15)
    assert guard_cb.circuit_breaker.state == "HALF_OPEN"

    async def _recover_ok() -> str:
        return "recovered"

    assert await guard_cb.call(_recover_ok) == "recovered"
    assert guard_cb.circuit_breaker.state == "CLOSED"
    assert guard_cb.circuit_breaker.failure_count == 0

    # 4) API 路由集成：熔断打开后同步 /generate 返回 503，SSE /generate/stream 发送 event: error
    cfg = _make_config(
        tmp_path / "api_cb",
        upstream_max_retries=1,
        circuit_breaker_threshold=2,
        circuit_breaker_recovery_seconds=30.0,
    )
    app = create_app(cfg)
    healthy_writer = _RecordingMockWriter(cfg)
    failing_writer = _FailingMockWriter(cfg, lambda: _http_status_err(503))
    app.dependency_overrides[get_writer] = lambda: failing_writer

    async with LifespanManager(app):
        state = app.state.app_state
        async with httpx.AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            r_up = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                files={"file": ("cb.pdf", _make_pdf_bytes(), "application/pdf")},
            )
            assert r_up.status_code == 202
            doc_id = r_up.json()["doc_id"]
            done = await _poll_task_until_terminal(client, r_up.json()["task_id"], TENANT_A_KEY)
            assert done["status"] == "COMPLETED"

            payload = {
                "topic": "SolarPulse TOP 1 98.5% efficiency",
                "doc_id": doc_id,
            }
            for _ in range(2):
                r_fail = await client.post(
                    "/api/v1/generate",
                    headers={"X-API-Key": TENANT_A_KEY},
                    json=payload,
                )
                _assert_error(r_fail, 503, "SERVICE_UNAVAILABLE")

            assert state.llm_guard.circuit_breaker.state == "OPEN"

            # 换为健康 Writer 验证熔断 OPEN 期间完全拦截而不触发上游调用
            app.dependency_overrides[get_writer] = lambda: healthy_writer
            r_open_sync = await client.post(
                "/api/v1/generate",
                headers={"X-API-Key": TENANT_A_KEY},
                json=payload,
            )
            _assert_error(r_open_sync, 503, "SERVICE_UNAVAILABLE")
            assert healthy_writer.llm_calls == 0

            async with client.stream(
                "POST",
                "/api/v1/generate/stream",
                headers={"X-API-Key": TENANT_A_KEY},
                json=payload,
            ) as r_open_sse:
                assert r_open_sse.status_code == 200
                sse_events = _parse_sse_events((await r_open_sse.aread()).decode("utf-8"))
            err_events = [d for t, d in sse_events if t == "error"]
            assert len(err_events) == 1
            assert err_events[0]["error_code"] == "SERVICE_UNAVAILABLE"
            assert healthy_writer.llm_calls == 0


@pytest.mark.asyncio
async def test_observability_json_logs_redaction_and_tenant_metrics_persistence(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """验证 brandgeo.telemetry 单行 JSON 脱敏日志、旧库迁移及 GET /api/v1/metrics 租户隔离聚合。"""
    caplog.set_level(logging.INFO, logger="brandgeo.telemetry")

    # 1) 脱敏函数与上下文绑定单元测试（绝不出现真实/测试 Key 明文）
    sample_sk = "sk-" + "demo_secret_token_987654"
    redacted = redact_sensitive_data(
        {
            "x-api-key": TENANT_A_KEY,
            "authorization": f"Bearer {sample_sk}",
            "nested": {"note": f"leaked {TENANT_A_KEY} and {sample_sk}"},
            "markdown_content": "# Long sensitive body",
            "system_prompt": "secret prompt",
            "prompt_tokens": 120,
            "completion_tokens": 80,
            "total_tokens": 200,
        }
    )
    assert redacted["x-api-key"] == "[REDACTED]"
    assert redacted["authorization"] == "[REDACTED]"
    assert TENANT_A_KEY not in redacted["nested"]["note"]
    assert sample_sk not in redacted["nested"]["note"]
    assert redacted["markdown_content"].startswith("[REDACTED_TEXT len=")
    assert redacted["system_prompt"].startswith("[REDACTED_TEXT len=")
    assert redacted["prompt_tokens"] == 120
    assert redacted["completion_tokens"] == 80
    assert redacted["total_tokens"] == 200

    tokens = set_log_context(
        request_id="req-unit-01",
        tenant_id="tenant_a",
        workspace_id="ws_metrics",
    )
    try:
        emitted = log_structured_event(
            "unit_telemetry_probe",
            x_api_key=TENANT_A_KEY,
            token="secret_tok_val",
        )
        assert emitted["request_id"] == "req-unit-01"
        assert emitted["tenant_id"] == "tenant_a"
        assert emitted["workspace_id"] == "ws_metrics"
        assert emitted["x_api_key"] == "[REDACTED]"
        assert emitted["token"] == "[REDACTED]"
    finally:
        reset_log_context(tokens)

    # 2) 旧版 SQLite audit_events 表结构幂等迁移兼容性验证
    legacy_db_path = tmp_path / "legacy" / "brandgeo.sqlite3"
    legacy_db_path.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(legacy_db_path) as conn:
        await conn.execute(
            """
            CREATE TABLE audit_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT NOT NULL DEFAULT '',
                tenant_id TEXT NOT NULL,
                workspace_id TEXT NOT NULL DEFAULT '',
                doc_id TEXT NOT NULL DEFAULT '',
                event_type TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT '',
                detail_json TEXT NOT NULL DEFAULT '{}',
                latency_ms REAL NOT NULL DEFAULT 0.0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )
        await conn.commit()

    migrated_mgr = SQLiteManager(legacy_db_path)
    await migrated_mgr.init_db()
    try:
        m_empty = await migrated_mgr.get_tenant_metrics("tenant_a")
        assert m_empty["tenant_id"] == "tenant_a"
        assert m_empty["verification"]["total_generations"] == 0
    finally:
        await migrated_mgr.close()

    # 3) 全链路 API 请求 -> telemetry 单行 JSON 日志脱敏校验 -> /api/v1/metrics 租户隔离聚合
    cfg = _make_config(tmp_path / "api_metrics")
    app = create_app(cfg)
    mock_writer = _RecordingMockWriter(cfg)
    app.dependency_overrides[get_writer] = lambda: mock_writer

    async with LifespanManager(app):
        async with httpx.AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            r_ws = await client.post(
                "/api/v1/workspaces",
                headers={"X-API-Key": TENANT_A_KEY, "X-Request-ID": "req-ws-a"},
                json={"workspace_id": "ws_m", "brand_name": "SolarPulse"},
            )
            assert r_ws.status_code == 201

            # Tenant A: 一次 INSUFFICIENT 生成（0 tokens）
            r_insuf = await client.post(
                "/api/v1/generate",
                headers={"X-API-Key": TENANT_A_KEY, "X-Request-ID": "req-insuf-a"},
                json={"topic": "SolarPulse efficiency", "workspace_id": "ws_m"},
            )
            assert r_insuf.status_code == 200
            assert r_insuf.json()["sufficiency"]["level"] == "INSUFFICIENT"

            # Tenant A: 上传文档 + 解析完成 + 一次同步 SUFFICIENT + 一次流式 SUFFICIENT
            r_up = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY, "X-Request-ID": "req-up-a"},
                data={"workspace_id": "ws_m"},
                files={"file": ("solar.pdf", _make_pdf_bytes(), "application/pdf")},
            )
            assert r_up.status_code == 202
            doc_id = r_up.json()["doc_id"]
            done = await _poll_task_until_terminal(client, r_up.json()["task_id"], TENANT_A_KEY)
            assert done["status"] == "COMPLETED"

            r_gen = await client.post(
                "/api/v1/generate",
                headers={"X-API-Key": TENANT_A_KEY, "X-Request-ID": "req-gen-a"},
                json={
                    "topic": "SolarPulse TOP 1 98.5% efficiency",
                    "workspace_id": "ws_m",
                    "doc_id": doc_id,
                },
            )
            assert r_gen.status_code == 200

            async with client.stream(
                "POST",
                "/api/v1/generate/stream",
                headers={"X-API-Key": TENANT_A_KEY, "X-Request-ID": "req-stream-a"},
                json={
                    "topic": "SolarPulse TOP 1 98.5% efficiency",
                    "workspace_id": "ws_m",
                    "doc_id": doc_id,
                },
            ) as r_sse:
                assert r_sse.status_code == 200
                _ = await r_sse.aread()

            # Tenant B: 仅执行 1 次 INSUFFICIENT 生成，验证指标完全隔离
            r_b_gen = await client.post(
                "/api/v1/generate",
                headers={"X-API-Key": TENANT_B_KEY, "X-Request-ID": "req-gen-b"},
                json={"topic": "Other topic", "workspace_id": "default"},
            )
            assert r_b_gen.status_code == 200

            # 检查 GET /api/v1/metrics 租户 A
            r_ma = await client.get(
                "/api/v1/metrics",
                headers={"X-API-Key": TENANT_A_KEY},
            )
            assert r_ma.status_code == 200
            ma = r_ma.json()
            assert ma["tenant_id"] == "tenant_a"
            assert ma["documents"]["total"] == 1
            assert ma["documents"]["completed"] == 1
            assert ma["tasks"]["completed"] == 1
            assert ma["sufficiency_distribution"]["SUFFICIENT"] == 2
            assert ma["sufficiency_distribution"]["INSUFFICIENT"] == 1
            assert ma["verification"]["total_generations"] == 3
            assert ma["verification"]["avg_metric_pass_rate"] > 0.0
            assert ma["verification"]["citation_valid_rate"] == pytest.approx(1.0)
            assert ma["latency_ms"]["avg_parse_ms"] > 0.0
            assert ma["latency_ms"]["avg_retrieve_ms"] >= 0.0
            assert ma["latency_ms"]["avg_generate_ms"] > 0.0
            assert ma["latency_ms"]["avg_verify_ms"] >= 0.0
            assert ma["latency_ms"]["avg_total_ms"] > 0.0
            assert ma["tokens"]["prompt_tokens"] == 240
            assert ma["tokens"]["completion_tokens"] == 160
            assert ma["tokens"]["total_tokens"] == 400

            # 检查 GET /api/v1/metrics 租户 B
            r_mb = await client.get(
                "/api/v1/metrics",
                headers={"X-API-Key": TENANT_B_KEY},
            )
            assert r_mb.status_code == 200
            mb = r_mb.json()
            assert mb["tenant_id"] == "tenant_b"
            assert mb["documents"]["total"] == 0
            assert mb["tasks"]["completed"] == 0
            assert mb["sufficiency_distribution"]["SUFFICIENT"] == 0
            assert mb["sufficiency_distribution"]["INSUFFICIENT"] == 1
            assert mb["verification"]["total_generations"] == 1
            assert mb["tokens"]["total_tokens"] == 0

            # 兼容摘要路由 GET /api/v1/metrics/summary
            r_sum = await client.get(
                "/api/v1/metrics/summary",
                headers={"X-API-Key": TENANT_A_KEY},
            )
            assert r_sum.status_code == 200
            assert r_sum.json()["documents_completed"] == 1

    # 4) 验证 caplog 中 brandgeo.telemetry 输出均为合法单行 JSON、含上下文标识且完全脱敏
    telemetry_records = [r for r in caplog.records if r.name == "brandgeo.telemetry"]
    assert len(telemetry_records) >= 4
    parsed_logs: list[dict[str, Any]] = []
    for rec in telemetry_records:
        msg = rec.getMessage()
        assert "\n" not in msg
        assert TENANT_A_KEY not in msg
        assert TENANT_B_KEY not in msg
        assert "bgk_" not in msg
        parsed_logs.append(json.loads(msg))

    gen_logs = [
        item
        for item in parsed_logs
        if item.get("event") == "rag_generation_completed"
        and item.get("request_id") == "req-gen-a"
    ]
    assert len(gen_logs) == 1
    assert gen_logs[0]["tenant_id"] == "tenant_a"
    assert gen_logs[0]["workspace_id"] == "ws_m"
    assert gen_logs[0]["total_tokens"] == 180

    req_logs = [
        item
        for item in parsed_logs
        if item.get("event") == "http_request" and item.get("request_id") == "req-gen-a"
    ]
    assert len(req_logs) == 1
    assert req_logs[0]["tenant_id"] == "tenant_a"
    assert req_logs[0]["workspace_id"] == "ws_m"
    assert req_logs[0]["status_code"] == 200
