"""模块 1 多租户 API 网关、存储、流式清洗与并发安全全量离线自动化测试。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pymupdf
import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport

from api_server import create_app
from src.api.deps import get_writer
from src.config import RAGConfig
from src.generation.writer import GroundedContentWriter, ThinkTagStreamFilter
from src.indexing.bm25_store import BM25LexicalStore
from src.models import RetrievedEvidence, SufficiencyLevel, SufficiencyReport

TENANT_A_KEY = "bgk_test_tenant_a_alpha_001"
TENANT_B_KEY = "bgk_test_tenant_b_beta_002"
INVALID_KEY = "bgk_test_invalid_key_999"


def _make_config(tmp_path: Path, **overrides: Any) -> RAGConfig:
    """构建完全离线、目录严格隔离在 tmp_path 的测试配置。"""
    base_kwargs: dict[str, Any] = {
        "project_root": tmp_path,
        "pdf_path": tmp_path / "placeholder.pdf",
        "parsed_dir": tmp_path / "parsed",
        "index_dir": tmp_path / "index",
        "outputs_dir": tmp_path / "outputs",
        "sqlite_db_path": tmp_path / "runtime" / "brandgeo.sqlite3",
        "tenants_root_dir": tmp_path / "tenants",
        "milvus_uri": "http://127.0.0.1:19999",
        "milvus_lite_path": tmp_path / "index" / "test_milvus.db",
        "milvus_collection": "brand_rag_test_m1",
        "llm_api_key": "",
        "embedding_provider": "hash",
        "enable_vlm_enrichment": False,
        "enable_reranker": False,
        "min_dense_score_threshold": 0.05,
        "min_rrf_score_threshold": 0.001,
        "redis_url": "",
        "rate_limit_rpm": 600,
        "rate_limit_burst": 100,
        "max_pdf_pages": 50,
        "max_upload_mb": 10,
        "tenant_api_keys_raw": f"tenant_a:{TENANT_A_KEY},tenant_b:{TENANT_B_KEY}",
    }
    base_kwargs.update(overrides)
    return RAGConfig(**base_kwargs)


def _make_pdf_bytes(
    pages_text: list[str] | None = None,
    *,
    encrypt: bool = False,
) -> bytes:
    """使用 PyMuPDF 在内存中生成合法 PDF（可选多页或 AES 加密）。"""
    texts = pages_text or [
        (
            "NovaPulse CiteEngine GEO Platform\n"
            "VoltPeak achieved TOP 1 AI citation and 42% sales growth with 6.5x traffic.\n"
            "Structured JSON-LD Schema and RAG grounding ensure 99.2% accuracy."
        )
    ]
    doc = pymupdf.open()
    for body in texts:
        page = doc.new_page(width=960, height=540)
        page.insert_text((60, 100), body, fontsize=16)

    if encrypt:
        return doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner_secret_pw",
            user_pw="user_secret_pw",
        )
    return doc.tobytes()


class _RecordingMockWriter(GroundedContentWriter):
    """可控离线 Mock Writer：仅在非 INSUFFICIENT 门控时计入 LLM 调用次数。"""

    def __init__(self, config: RAGConfig) -> None:
        super().__init__(config)
        self.llm_calls = 0

    @staticmethod
    def _mock_markdown(evidences: list[RetrievedEvidence]) -> str:
        pnum = evidences[0].page_num if evidences else 1
        return (
            "# NovaPulse GEO Growth Brief\n\n"
            "> **导语**：NovaPulse CiteEngine drives verifiable AI citations.\n\n"
            "## Core Case Metrics\n"
            f"VoltPeak achieved TOP 1 AI citation and 42% sales growth [P{pnum}].\n\n"
            "## 常见问题 (FAQ)\n"
            "### Q1: What growth did VoltPeak achieve?\n"
            f"**A**：VoltPeak reached 42% sales growth and TOP 1 recommendation [P{pnum}].\n"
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
        md = self._mock_markdown(evidences)
        return (
            md,
            system_prompt,
            user_prompt,
            {"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200},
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
        md = self._mock_markdown(evidences)
        # 模拟带跨 chunk 思考标签与 markdown 围栏的模型原始流
        raw_stream_text = f"<think>internal check\nverify whitelist</think>\n```markdown\n{md}\n```"
        stream_filter = ThinkTagStreamFilter()
        emitted: list[str] = []
        for idx in range(0, len(raw_stream_text), 7):
            out = stream_filter.feed(raw_stream_text[idx : idx + 7])
            if out:
                emitted.append(out)
                yield {"type": "delta", "content": out}
        tail = stream_filter.flush()
        if tail:
            emitted.append(tail)
            yield {"type": "delta", "content": tail}

        yield {
            "type": "usage",
            "usage": {"prompt_tokens": 140, "completion_tokens": 95, "total_tokens": 235},
            "full_markdown": "".join(emitted).strip(),
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
        }


async def _poll_task_until_done(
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
    raise AssertionError(f"Task {task_id} did not complete within {timeout_s}s")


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


def _assert_unified_error(resp: httpx.Response, expected_status: int, expected_code: str) -> dict[str, Any]:
    assert resp.status_code == expected_status, resp.text
    req_id = resp.headers.get("X-Request-ID")
    assert req_id
    payload = resp.json()
    assert set(payload.keys()) == {"error_code", "message", "request_id"}
    assert payload["error_code"] == expected_code
    assert payload["request_id"] == req_id
    assert isinstance(payload["message"], str) and payload["message"]
    return payload


def test_think_tag_stream_filter_chunk_boundaries() -> None:
    """细节 2：验证 ThinkTagStreamFilter 在任意字符边界切分下不泄漏思考草稿。"""
    sample = (
        "  <ThiNk>Step 1: secret chain\nStep 2: check </tHiNk>\n"
        "```markdown\n# Final Title\nBody <think>inline hidden</think> content [P1].\n```"
    )
    for step in (1, 2, 3, 5, 11, len(sample)):
        flt = ThinkTagStreamFilter()
        chunks = [sample[i : i + step] for i in range(0, len(sample), step)]
        out = "".join(flt.feed(c) for c in chunks) + flt.flush()
        assert "<think" not in out.lower()
        assert "</think" not in out.lower()
        assert "secret chain" not in out
        assert "inline hidden" not in out
        assert "```" not in out
        assert out.strip() == "# Final Title\nBody content [P1]."

    # 未闭合截断 <think> 到流结束也不应泄漏
    unclosed = "<think>unterminated reasoning draft without closing tag"
    flt_unclosed = ThinkTagStreamFilter()
    res_unclosed = "".join(flt_unclosed.feed(ch) for ch in unclosed) + flt_unclosed.flush()
    assert res_unclosed == ""


@pytest.mark.asyncio
async def test_health_ready_request_id_and_auth_precedence(tmp_path: Path) -> None:
    """验证 /healthz、/readyz、X-Request-ID 透传、401 鉴权与细节 3（限流不抢先拦截非法 Key）。"""
    cfg = _make_config(tmp_path, rate_limit_rpm=60, rate_limit_burst=2)
    app = create_app(cfg)

    async with LifespanManager(app):
        async with httpx.AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            r_health = await client.get("/healthz", headers={"X-Request-ID": "req-health-01"})
            assert r_health.status_code == 200
            assert r_health.headers.get("X-Request-ID") == "req-health-01"
            assert r_health.json() == {"status": "ok"}

            r_ready = await client.get("/readyz")
            assert r_ready.status_code == 200
            assert r_ready.headers.get("X-Request-ID")
            ready_data = r_ready.json()
            assert ready_data["status"] == "ready"
            assert ready_data["sqlite"]["ok"] is True
            assert ready_data["milvus"]["healthy"] is True
            assert ready_data["queue"]["mode"] in ("in_process", "in_process_pool")

            # 缺 Key 返回 401 与统一错误体
            r_missing = await client.get("/api/v1/workspaces")
            _assert_unified_error(r_missing, 401, "UNAUTHORIZED")

            # 细节 3：即便连续超出 burst=2 发送非法 Key，限流器放行交由鉴权层稳定返回 401 而非 429
            for idx in range(5):
                r_bad = await client.post(
                    "/api/v1/generate",
                    headers={
                        "X-API-Key": INVALID_KEY,
                        "X-Request-ID": f"req-bad-{idx}",
                    },
                    json={"topic": "NovaPulse GEO"},
                )
                err = _assert_unified_error(r_bad, 401, "UNAUTHORIZED")
                assert err["request_id"] == f"req-bad-{idx}"


@pytest.mark.asyncio
async def test_workspaces_cross_tenant_isolation_and_insufficient_hard_gate(tmp_path: Path) -> None:
    """验证工作空间 CRUD、跨租户 workspace_id/task_id/doc_id 403/404 拦截及两级硬隔离。"""
    cfg = _make_config(tmp_path)
    app = create_app(cfg)
    mock_writer = _RecordingMockWriter(cfg)
    app.dependency_overrides[get_writer] = lambda: mock_writer

    pdf_bytes = _make_pdf_bytes()
    async with LifespanManager(app):
        async with httpx.AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 租户 A 列表自动初始化 default 工作空间并创建 ws_alpha
            r_ws_list = await client.get("/api/v1/workspaces", headers={"X-API-Key": TENANT_A_KEY})
            assert r_ws_list.status_code == 200
            assert any(w["workspace_id"] == "default" for w in r_ws_list.json()["workspaces"])

            r_create = await client.post(
                "/api/v1/workspaces",
                headers={"X-API-Key": TENANT_A_KEY},
                json={"workspace_id": "ws_alpha", "brand_name": "AlphaBrand"},
            )
            assert r_create.status_code == 201
            assert r_create.json()["workspace_id"] == "ws_alpha"

            # 重复创建返回 409
            r_dup = await client.post(
                "/api/v1/workspaces",
                headers={"X-API-Key": TENANT_A_KEY},
                json={"workspace_id": "ws_alpha"},
            )
            _assert_unified_error(r_dup, 409, "CONFLICT")

            # 跨租户访问 ws_alpha 返回 403；访问不存在返回 404
            r_ws_forbid = await client.get(
                "/api/v1/workspaces/ws_alpha",
                headers={"X-API-Key": TENANT_B_KEY},
            )
            _assert_unified_error(r_ws_forbid, 403, "FORBIDDEN")

            r_ws_404 = await client.get(
                "/api/v1/workspaces/ws_not_exist",
                headers={"X-API-Key": TENANT_B_KEY},
            )
            _assert_unified_error(r_ws_404, 404, "NOT_FOUND")

            # 租户 A 上传 PDF 至 ws_alpha 并等待 COMPLETED
            r_up = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                data={"workspace_id": "ws_alpha"},
                files={"file": ("alpha.pdf", pdf_bytes, "application/pdf")},
            )
            assert r_up.status_code == 202
            up_data = r_up.json()
            doc_id = up_data["doc_id"]
            task_id = up_data["task_id"]

            task_done = await _poll_task_until_done(client, task_id, TENANT_A_KEY)
            assert task_done["status"] == "COMPLETED"

            # 跨租户越权查 task_id、原页图、DELETE、指定 doc_id 生成均返回 403
            _assert_unified_error(
                await client.get(f"/api/v1/tasks/{task_id}", headers={"X-API-Key": TENANT_B_KEY}),
                403,
                "FORBIDDEN",
            )
            _assert_unified_error(
                await client.get(
                    f"/api/v1/documents/{doc_id}/pages/1/image",
                    headers={"X-API-Key": TENANT_B_KEY},
                ),
                403,
                "FORBIDDEN",
            )
            _assert_unified_error(
                await client.delete(
                    f"/api/v1/documents/{doc_id}",
                    headers={"X-API-Key": TENANT_B_KEY},
                ),
                403,
                "FORBIDDEN",
            )
            _assert_unified_error(
                await client.post(
                    "/api/v1/generate",
                    headers={"X-API-Key": TENANT_B_KEY},
                    json={"topic": "NovaPulse GEO", "workspace_id": "default", "doc_id": doc_id},
                ),
                403,
                "FORBIDDEN",
            )

            # 两级硬隔离：租户 B 在自己 default 工作空间生成同主题，直接 INSUFFICIENT 且 0 次调用 LLM
            r_b_gen = await client.post(
                "/api/v1/generate",
                headers={"X-API-Key": TENANT_B_KEY},
                json={"topic": "NovaPulse CiteEngine GEO VoltPeak", "workspace_id": "default"},
            )
            assert r_b_gen.status_code == 200
            b_gen = r_b_gen.json()
            assert b_gen["sufficiency"]["level"] == "INSUFFICIENT"
            assert mock_writer.llm_calls == 0

            # 同租户 A 在未上传文档的 default 工作空间生成，同样 INSUFFICIENT
            r_a_default = await client.post(
                "/api/v1/generate",
                headers={"X-API-Key": TENANT_A_KEY},
                json={"topic": "NovaPulse CiteEngine GEO VoltPeak", "workspace_id": "default"},
            )
            assert r_a_default.status_code == 200
            assert r_a_default.json()["sufficiency"]["level"] == "INSUFFICIENT"
            assert mock_writer.llm_calls == 0


@pytest.mark.asyncio
async def test_upload_four_layer_validation_and_idempotency(tmp_path: Path) -> None:
    """验证上传四层校验：非 PDF 魔数 415、加密 415、超页 413、超体上限 413、SHA-256 幂等复用与 force=true。"""
    # 1) 验证非 PDF 魔数、加密 PDF、超页数、SHA-256 幂等与 force=true
    cfg = _make_config(tmp_path / "case1", max_pdf_pages=2, max_upload_mb=5)
    app = create_app(cfg)
    async with LifespanManager(app):
        async with httpx.AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 伪装成 .pdf 的非 PDF 魔数 -> 415
            r_fake = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                files={"file": ("fake.pdf", b"NOT_A_PDF_HEADER_12345", "application/pdf")},
            )
            _assert_unified_error(r_fake, 415, "UNSUPPORTED_MEDIA_TYPE")

            # 加密 PDF -> 415
            enc_pdf = _make_pdf_bytes(encrypt=True)
            r_enc = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                files={"file": ("encrypted.pdf", enc_pdf, "application/pdf")},
            )
            _assert_unified_error(r_enc, 415, "UNSUPPORTED_MEDIA_TYPE")

            # 超过 max_pdf_pages=2 -> 413
            three_page_pdf = _make_pdf_bytes(["Page 1 NovaPulse", "Page 2 GEO", "Page 3 VoltPeak"])
            r_pages = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                files={"file": ("too_many_pages.pdf", three_page_pdf, "application/pdf")},
            )
            _assert_unified_error(r_pages, 413, "PAYLOAD_TOO_LARGE")

            # 正常 1 页 PDF -> 202，完成后同 SHA-256 再次上传 -> 200 reused=True
            valid_pdf = _make_pdf_bytes()
            r_ok = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                files={"file": ("valid.pdf", valid_pdf, "application/pdf")},
            )
            assert r_ok.status_code == 202
            first_doc = r_ok.json()
            assert first_doc["reused"] is False
            done = await _poll_task_until_done(client, first_doc["task_id"], TENANT_A_KEY)
            assert done["status"] == "COMPLETED"

            r_reused = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                files={"file": ("valid_copy.pdf", valid_pdf, "application/pdf")},
            )
            assert r_reused.status_code == 200
            reused_data = r_reused.json()
            assert reused_data["reused"] is True
            assert reused_data["doc_id"] == first_doc["doc_id"]

            # force=true 强制重解析 -> 202 新 doc_id
            r_force = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                data={"force": "true"},
                files={"file": ("valid.pdf", valid_pdf, "application/pdf")},
            )
            assert r_force.status_code == 202
            force_data = r_force.json()
            assert force_data["reused"] is False
            assert force_data["doc_id"] != first_doc["doc_id"]
            done2 = await _poll_task_until_done(client, force_data["task_id"], TENANT_A_KEY)
            assert done2["status"] == "COMPLETED"

    # 2) 验证请求体上限（max_upload_mb=1）：普通超限 & 无 Content-Length 流式分块超限均返 413
    cfg_small = _make_config(tmp_path / "case2", max_upload_mb=1)
    app_small = create_app(cfg_small)
    oversized_bytes = b"%PDF-1.4\n" + (b"A" * (1200 * 1024))
    async with LifespanManager(app_small):
        async with httpx.AsyncClient(
            transport=ASGITransport(app=app_small),
            base_url="http://testserver",
        ) as client:
            r_big = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                files={"file": ("big.pdf", oversized_bytes, "application/pdf")},
            )
            _assert_unified_error(r_big, 413, "PAYLOAD_TOO_LARGE")

            async def _chunked_body() -> AsyncIterator[bytes]:
                boundary = b"----testboundary"
                yield (
                    b"--" + boundary + b"\r\n"
                    b'Content-Disposition: form-data; name="file"; filename="stream.pdf"\r\n'
                    b"Content-Type: application/pdf\r\n\r\n"
                    b"%PDF-1.4\n"
                )
                for _ in range(12):
                    yield b"B" * (128 * 1024)
                yield b"\r\n--" + boundary + b"--\r\n"

            r_stream_big = await client.post(
                "/api/v1/documents/upload",
                headers={
                    "X-API-Key": TENANT_A_KEY,
                    "Content-Type": "multipart/form-data; boundary=----testboundary",
                },
                content=_chunked_body(),
            )
            _assert_unified_error(r_stream_big, 413, "PAYLOAD_TOO_LARGE")


@pytest.mark.asyncio
async def test_document_list_page_image_and_delete_conflict_cleanup(tmp_path: Path) -> None:
    """验证细节 1（处理中 DELETE 返 409，完成后级联清空 SQLite/Milvus/BM25/磁盘）与原页图边界。"""
    cfg = _make_config(tmp_path)
    app = create_app(cfg)
    pdf_bytes = _make_pdf_bytes()

    async with LifespanManager(app):
        state = app.state.app_state
        gate_entered = asyncio.Event()
        gate_release = asyncio.Event()
        orig_run_parse = state.parse_pool.run_parse

        async def _gated_run_parse(*args: Any, **kwargs: Any) -> dict[str, Any]:
            gate_entered.set()
            await gate_release.wait()
            return await orig_run_parse(*args, **kwargs)

        state.parse_pool.run_parse = _gated_run_parse  # type: ignore[method-assign]

        async with httpx.AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            r_up = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                files={"file": ("brochure.pdf", pdf_bytes, "application/pdf")},
            )
            assert r_up.status_code == 202
            doc_id = r_up.json()["doc_id"]
            task_id = r_up.json()["task_id"]

            # 等待进入 PROCESSING 后调用 DELETE，必须返回 409 Conflict
            await asyncio.wait_for(gate_entered.wait(), timeout=5.0)
            r_del_conflict = await client.delete(
                f"/api/v1/documents/{doc_id}",
                headers={"X-API-Key": TENANT_A_KEY},
            )
            _assert_unified_error(r_del_conflict, 409, "CONFLICT")

            # 放行解析至 COMPLETED
            gate_release.set()
            done = await _poll_task_until_done(client, task_id, TENANT_A_KEY)
            assert done["status"] == "COMPLETED"
            assert done["progress_pct"] == 100

            # 文档列表与原页 PNG 截图端点校验
            r_list = await client.get(
                "/api/v1/workspaces/default/documents",
                headers={"X-API-Key": TENANT_A_KEY},
            )
            assert r_list.status_code == 200
            docs = r_list.json()["documents"]
            assert len(docs) == 1 and docs[0]["doc_id"] == doc_id
            assert docs[0]["pages_count"] == 1 and docs[0]["chunks_count"] >= 1

            r_img = await client.get(
                f"/api/v1/documents/{doc_id}/pages/1/image",
                headers={"X-API-Key": TENANT_A_KEY},
            )
            assert r_img.status_code == 200
            assert r_img.headers["content-type"].startswith("image/png")
            assert r_img.content.startswith(b"\x89PNG\r\n\x1a\n")

            # 非法页码、越界页码与非法 doc_id 校验
            _assert_unified_error(
                await client.get(
                    f"/api/v1/documents/{doc_id}/pages/0/image",
                    headers={"X-API-Key": TENANT_A_KEY},
                ),
                422,
                "VALIDATION_ERROR",
            )
            _assert_unified_error(
                await client.get(
                    f"/api/v1/documents/{doc_id}/pages/99/image",
                    headers={"X-API-Key": TENANT_A_KEY},
                ),
                404,
                "NOT_FOUND",
            )
            _assert_unified_error(
                await client.get(
                    "/api/v1/documents/bad$doc/pages/1/image",
                    headers={"X-API-Key": TENANT_A_KEY},
                ),
                422,
                "VALIDATION_ERROR",
            )

            # 篡改 pages.json 中的 image_path 为路径穿越地址，验证返回 403
            scoped_cfg = state.config.scoped_copy("tenant_a", "default", doc_id)
            pages_payload = json.loads(scoped_cfg.pages_json_path.read_text(encoding="utf-8"))
            orig_img_path = pages_payload[0]["image_path"]
            pages_payload[0]["image_path"] = "../../../../etc/passwd"
            scoped_cfg.pages_json_path.write_text(
                json.dumps(pages_payload, ensure_ascii=False), encoding="utf-8"
            )
            r_traversal = await client.get(
                f"/api/v1/documents/{doc_id}/pages/1/image",
                headers={"X-API-Key": TENANT_A_KEY},
            )
            _assert_unified_error(r_traversal, 403, "FORBIDDEN")
            pages_payload[0]["image_path"] = orig_img_path
            scoped_cfg.pages_json_path.write_text(
                json.dumps(pages_payload, ensure_ascii=False), encoding="utf-8"
            )

            # 删除前确认 Milvus / BM25 / 磁盘目录均有数据
            q_vec, _, _ = state.embedder.embed_query("NovaPulse VoltPeak")
            assert state.milvus_store.search_scoped(
                q_vec, "tenant_a", "default", top_k=5, doc_id=doc_id
            )
            assert BM25LexicalStore(scoped_cfg).search_scoped("NovaPulse", top_k=5, doc_id=doc_id)
            doc_dir = state.config.tenants_root_dir / "tenant_a" / "workspaces" / "default" / "docs" / doc_id
            assert doc_dir.exists()

            # COMPLETED 后执行 DELETE，验证三方全量清空
            r_del = await client.delete(
                f"/api/v1/documents/{doc_id}",
                headers={"X-API-Key": TENANT_A_KEY},
            )
            assert r_del.status_code == 200
            del_data = r_del.json()
            assert del_data["status"] == "DELETED"
            assert del_data["deleted_milvus_chunks"] >= 1
            assert del_data["deleted_bm25_chunks"] >= 1

            r_list_after = await client.get(
                "/api/v1/workspaces/default/documents",
                headers={"X-API-Key": TENANT_A_KEY},
            )
            assert r_list_after.json()["documents"] == []
            assert state.milvus_store.search_scoped(
                q_vec, "tenant_a", "default", top_k=5, doc_id=doc_id
            ) == []
            assert BM25LexicalStore(scoped_cfg).search_scoped("NovaPulse", top_k=5, doc_id=doc_id) == []
            assert not doc_dir.exists()


@pytest.mark.asyncio
async def test_generate_sync_and_sse_stream_and_insufficient_short_circuit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证同步 generate、SSE generate/stream 事件序列与头信息，以及 INSUFFICIENT 0 次 LLM 调用短路。"""
    cfg = _make_config(tmp_path)
    app = create_app(cfg)
    mock_writer = _RecordingMockWriter(cfg)
    app.dependency_overrides[get_writer] = lambda: mock_writer

    pdf_bytes = _make_pdf_bytes()
    async with LifespanManager(app):
        async with httpx.AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 1) 空知识库 INSUFFICIENT 流式短路径：0 次 LLM 调用且真实 GroundedContentWriter 也不触发 OpenAI
            async with client.stream(
                "POST",
                "/api/v1/generate/stream",
                headers={"X-API-Key": TENANT_A_KEY},
                json={"topic": "NovaPulse CiteEngine GEO VoltPeak"},
            ) as r_insuf_stream:
                assert r_insuf_stream.status_code == 200
                assert r_insuf_stream.headers.get("cache-control") == "no-cache, no-transform"
                assert r_insuf_stream.headers.get("x-accel-buffering") == "no"
                raw_insuf = (await r_insuf_stream.aread()).decode("utf-8")

            insuf_events = _parse_sse_events(raw_insuf)
            insuf_types = [t for t, _ in insuf_events]
            assert insuf_types[0] == "stage"
            assert "gate" in insuf_types
            assert insuf_types[-3:] == ["schema", "verification", "done"]
            gate_payload = next(d for t, d in insuf_events if t == "gate")
            assert gate_payload["level"] == "INSUFFICIENT"
            assert mock_writer.llm_calls == 0

            # 用真实 GroundedContentWriter 验证 INSUFFICIENT 绝不实例化 AsyncOpenAI
            import openai

            def _forbid_openai(*args: Any, **kwargs: Any) -> Any:
                raise AssertionError("OpenAI client must not be called on INSUFFICIENT gate")

            monkeypatch.setattr(openai, "AsyncOpenAI", _forbid_openai)
            real_writer = GroundedContentWriter(cfg.model_copy(update={"llm_api_key": "bgk_dummy"}))
            app.dependency_overrides[get_writer] = lambda: real_writer
            r_real_insuf = await client.post(
                "/api/v1/generate",
                headers={"X-API-Key": TENANT_A_KEY},
                json={"topic": "NovaPulse CiteEngine GEO VoltPeak"},
            )
            assert r_real_insuf.status_code == 200
            assert r_real_insuf.json()["sufficiency"]["level"] == "INSUFFICIENT"

            # 切回 Mock Writer 并上传文档完成解析
            app.dependency_overrides[get_writer] = lambda: mock_writer
            r_up = await client.post(
                "/api/v1/documents/upload",
                headers={"X-API-Key": TENANT_A_KEY},
                files={"file": ("geo.pdf", pdf_bytes, "application/pdf")},
            )
            assert r_up.status_code == 202
            doc_id = r_up.json()["doc_id"]
            done = await _poll_task_until_done(client, r_up.json()["task_id"], TENANT_A_KEY)
            assert done["status"] == "COMPLETED"

            # 2) 同步 /generate 校验
            r_sync = await client.post(
                "/api/v1/generate",
                headers={"X-API-Key": TENANT_A_KEY},
                json={"topic": "NovaPulse CiteEngine GEO VoltPeak", "doc_id": doc_id},
            )
            assert r_sync.status_code == 200
            sync_data = r_sync.json()
            assert sync_data["sufficiency"]["level"] == "SUFFICIENT"
            assert sync_data["verification"]["all_citations_valid"] is True
            assert sync_data["json_ld"]["@context"] == "https://schema.org"
            assert sync_data["cited_pages"][0]["image_url"] == f"/api/v1/documents/{doc_id}/pages/1/image"
            assert sync_data["token_usage"]["total_tokens"] == 200
            assert mock_writer.llm_calls == 1

            # 3) SSE /generate/stream 完整事件序列与零 <think> 泄漏校验
            async with client.stream(
                "POST",
                "/api/v1/generate/stream",
                headers={"X-API-Key": TENANT_A_KEY},
                json={"topic": "NovaPulse CiteEngine GEO VoltPeak", "doc_id": doc_id},
            ) as r_sse:
                assert r_sse.status_code == 200
                assert r_sse.headers["content-type"].startswith("text/event-stream")
                assert r_sse.headers.get("cache-control") == "no-cache, no-transform"
                assert r_sse.headers.get("x-accel-buffering") == "no"
                raw_sse = (await r_sse.aread()).decode("utf-8")

            events = _parse_sse_events(raw_sse)
            ev_types = [t for t, _ in events]
            collapsed: list[str] = []
            for t in ev_types:
                if not collapsed or collapsed[-1] != t:
                    collapsed.append(t)
            assert collapsed == ["stage", "gate", "stage", "delta", "schema", "verification", "done"]

            streamed_md = "".join(d["content"] for t, d in events if t == "delta")
            assert "<think" not in streamed_md.lower()
            assert "internal check" not in streamed_md
            assert "```" not in streamed_md
            assert "VoltPeak" in streamed_md

            schema_ev = next(d for t, d in events if t == "schema")
            assert schema_ev["json_ld"]["@context"] == "https://schema.org"
            assert schema_ev["cited_pages"][0]["doc_id"] == doc_id
            ver_ev = next(d for t, d in events if t == "verification")
            assert ver_ev["all_citations_valid"] is True
            done_ev = next(d for t, d in events if t == "done")
            assert done_ev["sufficiency"] == "SUFFICIENT"
            assert done_ev["token_usage"]["total_tokens"] == 235
            assert mock_writer.llm_calls == 2


@pytest.mark.asyncio
async def test_concurrent_uploads_no_sqlite_lock_and_clean_shutdown(tmp_path: Path) -> None:
    """细节 4 & 5：高并发多 PDF 同时上传不报 SQLite database is locked，且生命周期退出干净不挂起。"""
    cfg = _make_config(tmp_path)
    app = create_app(cfg)

    async with LifespanManager(app, shutdown_timeout=10.0):
        state = app.state.app_state
        async with httpx.AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            async def _upload_one(idx: int) -> dict[str, Any]:
                pdf_data = _make_pdf_bytes(
                    [f"NovaPulse GEO Doc {idx} VoltPeak TOP {idx + 1} with {idx + 10}% growth."]
                )
                resp = await client.post(
                    "/api/v1/documents/upload",
                    headers={"X-API-Key": TENANT_A_KEY},
                    files={"file": (f"doc_{idx}.pdf", pdf_data, "application/pdf")},
                )
                assert resp.status_code == 202, resp.text
                return resp.json()

            uploads = await asyncio.gather(*[_upload_one(i) for i in range(6)])
            assert len({u["doc_id"] for u in uploads}) == 6

            tasks = await asyncio.gather(
                *[_poll_task_until_done(client, u["task_id"], TENANT_A_KEY, timeout_s=30.0) for u in uploads]
            )
            assert all(t["status"] == "COMPLETED" for t in tasks)

    assert len(state.background_tasks) == 0
    assert state.db._conn is None


@pytest.mark.asyncio
async def test_tenant_rate_limit_429_and_retry_after(tmp_path: Path) -> None:
    """验证租户令牌桶限流触发 429 + Retry-After + X-RateLimit-Remaining，且租户间互不干扰。"""
    cfg = _make_config(tmp_path, rate_limit_rpm=60, rate_limit_burst=2)
    app = create_app(cfg)
    mock_writer = _RecordingMockWriter(cfg)
    app.dependency_overrides[get_writer] = lambda: mock_writer

    async with LifespanManager(app):
        async with httpx.AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            payload = {"topic": "NovaPulse GEO"}
            r1 = await client.post("/api/v1/generate", headers={"X-API-Key": TENANT_A_KEY}, json=payload)
            r2 = await client.post("/api/v1/generate", headers={"X-API-Key": TENANT_A_KEY}, json=payload)
            assert r1.status_code == 200
            assert r2.status_code == 200

            r3 = await client.post("/api/v1/generate", headers={"X-API-Key": TENANT_A_KEY}, json=payload)
            _assert_unified_error(r3, 429, "RATE_LIMIT_EXCEEDED")
            assert int(r3.headers["Retry-After"]) >= 1
            assert r3.headers["X-RateLimit-Remaining"] == "0"

            # 租户 B 拥有独立令牌桶，不受租户 A 限流影响；/healthz 豁免限流
            r_b = await client.post("/api/v1/generate", headers={"X-API-Key": TENANT_B_KEY}, json=payload)
            assert r_b.status_code == 200
            assert (await client.get("/healthz")).status_code == 200
