"""BrandGEO RAG Studio 核心链路、UI 与开源安全卫生自动化测试。"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf
import pytest

from src.config import PROJECT_ROOT, RAGConfig
from src.generation.verifier import GroundingVerifier
from src.models import (
    RetrievedEvidence,
    SufficiencyLevel,
    SufficiencyReport,
)
from src.parser.chunker import SlideHierarchicalChunker
from src.parser.pdf_parser import BrochurePDFParser
from src.pipeline import BrandRAGPipeline


@pytest.fixture(scope="module")
def offline_config(tmp_path_factory: pytest.TempPathFactory) -> RAGConfig:
    tmp_dir = tmp_path_factory.mktemp("rag_test_data")
    base = RAGConfig.from_env()
    return base.model_copy(
        update={
            "llm_api_key": "",
            "embedding_provider": "hash",
            "enable_vlm_enrichment": False,
            "enable_reranker": False,
            "parsed_dir": tmp_dir / "parsed",
            "index_dir": tmp_dir / "index",
            "outputs_dir": tmp_dir / "outputs",
            "milvus_lite_path": tmp_dir / "index" / "test_milvus.db",
            # 强制走独立测试集合名，避免覆盖本地已构建索引
            "milvus_collection": "brand_rag_test",
            "milvus_uri": "http://127.0.0.1:19999",
        }
    )


def _resolve_img_path(raw_path: str, project_root: Path) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else project_root / p


def test_pdf_parsing_completeness_and_ocr(offline_config: RAGConfig) -> None:
    parser = BrochurePDFParser(offline_config)
    pages = parser.parse(force_reparse=True, enable_ocr=True, enable_vlm=False)

    assert len(pages) == 16
    assert pages[0].chapter.startswith("00")
    assert pages[2].chapter.startswith("00")  # P3 目录页不应提前跳转至 01/02/03
    assert pages[3].chapter.startswith("01")
    assert pages[7].chapter.startswith("02")
    assert pages[11].chapter.startswith("03")

    # 验证 XY-Cut 成功隔离 P5 多卡片（三栏独立指标互不串行）
    p5_cards = pages[4].cards
    assert any("ChatGPT Search" in c and "38.4亿" in c for c in p5_cards)
    assert any("Perplexity" in c and "4.6亿" in c for c in p5_cards)
    assert any("同义千问" in c and "3.2亿" in c for c in p5_cards)

    for p in pages:
        assert p.page_title
        assert _resolve_img_path(p.image_path, offline_config.project_root).exists()

    # 验证 OCR 成功从 P13 归因看板截图提取核心指标或品牌名
    p13_text = pages[12].merged_text
    assert "VoltPeak" in p13_text or "26,480" in p13_text or "42%" in p13_text


def test_slide_hierarchical_chunking(offline_config: RAGConfig) -> None:
    parser = BrochurePDFParser(offline_config)
    pages = parser.load_cached_pages()
    chunker = SlideHierarchicalChunker(offline_config)
    chunks = chunker.chunk_pages(pages, persist=True)

    parents = [c for c in chunks if c.chunk_type == "page_parent"]
    children = [c for c in chunks if c.chunk_type == "card_child"]

    assert len(parents) == 16
    assert len(children) >= 12
    for c in chunks:
        assert c.contextual_text.startswith(f"[章节: {c.chapter} | 页码: P{c.page_num}")


def test_hybrid_retrieval_and_sufficiency_gate(offline_config: RAGConfig) -> None:
    pipeline = BrandRAGPipeline(offline_config)
    stats = pipeline.ingest(force_reparse=False, enable_ocr=True, enable_vlm=False)
    assert stats["pages"] == 16
    assert stats["chunks_total"] >= 28

    from src.retrieval.hybrid_retriever import HybridRetriever

    retriever = HybridRetriever(
        config=offline_config,
        embedder=pipeline.embedder,
        milvus_store=pipeline.milvus_store,
        bm25_store=pipeline.bm25_store,
        pages=pipeline.get_pages(),
    )

    # 1. 出海品牌 GEO 检索应召回出海标杆案例与流量趋势页
    plan_ok = pipeline.planner.plan("为什么中国出海品牌需要进行 GEO 优化？", "blog")
    evs_ok = retriever.retrieve(plan_ok, top_k_pages=10)
    suf_ok = retriever.evaluate_sufficiency(plan_ok, evs_ok)
    hit_pages = {ev.page_num for ev in evs_ok}
    assert suf_ok.level == SufficiencyLevel.SUFFICIENT
    assert any(p in hit_pages for p in (13, 14, 15))
    assert any(p in hit_pages for p in (5, 6, 7, 10))

    # 2. 询问商业模式 + 具体年度订阅价格表 -> PARTIAL
    plan_partial = pipeline.planner.plan(
        "请介绍星澜智寻（NovaPulse）的商业合作模式以及各版本的具体年度订阅价格表",
        "blog",
    )
    evs_partial = retriever.retrieve(plan_partial, top_k_pages=8)
    suf_partial = retriever.evaluate_sufficiency(plan_partial, evs_partial)
    assert suf_partial.level == SufficiencyLevel.PARTIAL
    assert len(suf_partial.missing_aspects) >= 1

    # 3. 完全无关或超出手册范围的芯片流片良率案例 -> INSUFFICIENT + 自动生成拒答文本
    out_refuse = pipeline.generate(
        topic="请基于资料撰写星澜智寻（NovaPulse）在自动驾驶车载芯片流片良率优化领域的客户案例与技术指标",
        content_type="blog",
    )
    assert out_refuse.sufficiency.level == SufficiencyLevel.INSUFFICIENT
    assert "无法基于当前资料生成目标内容" in out_refuse.markdown_content
    assert out_refuse.verification.all_citations_valid is True


def test_grounding_verifier_detects_hallucinations() -> None:
    verifier = GroundingVerifier()
    evs = [
        RetrievedEvidence(
            page_num=6,
            chapter="01 生成式搜索变革与出海机遇",
            page_title="生成式 AI 重塑跨境采购与独立站增长",
            full_page_text="AI 搜索导流带动独立站高意向流量增长 6.5倍，询盘转化率提升 11倍，海外买家 AI 选品采纳率达 68%，2027 年全球生成式导购交易额预计达 USD 4.2万亿。",
        ),
        RetrievedEvidence(
            page_num=13,
            chapter="03 全球化标杆案例与合作模式",
            page_title="出海标杆案例：VoltPeak 北美便携储能品牌",
            full_page_text="VoltPeak 核心品类词获主流 AI 引擎 TOP 1 推荐，AI 渠道销售额增长 42%。",
        ),
    ]
    suf = SufficiencyReport(level=SufficiencyLevel.SUFFICIENT, confidence=0.95)

    # 合法文本应 100% 通过
    good_md = "据统计，AI 搜索导流带动高意向流量增长 6.5倍，询盘转化率提升 11倍 [P6]；VoltPeak 销售额增长 42%，斩获 TOP 1 推荐 [P13]。"
    res_good = verifier.verify(good_md, evs, suf)
    assert res_good.all_citations_valid is True
    assert res_good.hallucinated_pages == []
    assert res_good.metric_pass_rate == 1.0

    # 注入幽灵页码 [P99] 与编造指标 98.7% 必须被精准捕获
    bad_md = "据内部统计，品牌转化率提升 98.7% [P99]，询盘转化率提升 11倍 [P6]。"
    res_bad = verifier.verify(bad_md, evs, suf)
    assert res_bad.all_citations_valid is False
    assert 99 in res_bad.hallucinated_pages
    assert res_bad.metric_pass_rate < 1.0
    assert any(not m.verified and "98.7%" in m.metric_text for m in res_bad.metrics_checked)


def test_streamlit_workbench_ui() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=25).run()
    assert not at.exception
    assert len(at.metric) == 4
    # 验证预置实测 Blog 已在首屏呈现，且按钮与指标不含常见 AI emoji
    metric_labels = [m.label for m in at.metric]
    assert "充分性门控" in metric_labels
    assert all(
        not any(ch in lbl for ch in ("✨", "🚀", "🌏", "📝", "🔍", "🧠", "⛔", "🟢"))
        for lbl in metric_labels + [b.label for b in at.button]
    )
    # 切换至 JSON-LD 视图无报错
    at.segmented_control(key="output_view_mode").set_value("JSON-LD (AI 读)").run()
    assert not at.exception
    assert any('"@context": "https://schema.org"' in c.value for c in at.code)


def test_clean_llm_think_tags() -> None:
    from src.generation.writer import clean_llm_output

    s1 = "<think>内部推理过程\n1. 检查白名单</think>\n\n# 正式标题\n正文内容 [P6]。"
    assert clean_llm_output(s1) == "# 正式标题\n正文内容 [P6]。"

    s2 = "推理残留</think>\n```markdown\n# 正式标题\n内容\n```"
    assert clean_llm_output(s2) == "# 正式标题\n内容"

    s3 = "<think>未闭合的思考\n但后面输出了正文\n# 正式标题\n内容 [P13]。"
    assert clean_llm_output(s3) == "# 正式标题\n内容 [P13]。"


def test_repository_secret_and_path_hygiene() -> None:
    """校验 Git 忽略规则、密钥零硬编码与跨平台相对路径可移植性。"""
    gitignore_text = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore_text.splitlines()

    secret_pattern = re.compile(
        r"(sk-(?!x{6,})[A-Za-z0-9]{12,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"
    )
    local_path_pattern = re.compile(
        r"(" + chr(47) + r"Users" + chr(47) + r"[^\s\"']+|"
        + chr(47) + r"home" + chr(47) + r"[^\s\"']+|[A-Za-z]:\\\\Users\\\\)"
    )

    skip_dirs = {
        ".venv",
        "volumes",
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".agents",
        "custom_uploads",
        "parsed",
        "index",
    }
    binary_exts = {
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf",
        ".npz", ".db", ".pyc", ".whl", ".so", ".dylib", ".ico",
        ".woff", ".woff2", ".ttf", ".ttc",
    }

    secret_hits: list[str] = []
    for path in PROJECT_ROOT.rglob("*"):
        if any(part in skip_dirs for part in path.parts):
            continue
        if not path.is_file():
            continue
        if path.name == ".env" or path.name.startswith(".env.local") or path.name == ".DS_Store":
            continue
        if path.suffix.lower() in binary_exts:
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for m in secret_pattern.finditer(content):
            rel = path.relative_to(PROJECT_ROOT)
            secret_hits.append(f"{rel}: {m.group(0)[:8]}...")

    assert secret_hits == [], f"检测到疑似硬编码密钥: {secret_hits}"

    portable_targets = [
        *(PROJECT_ROOT / "outputs").glob("*"),
        *(PROJECT_ROOT / "src").rglob("*.py"),
        PROJECT_ROOT / "app.py",
        PROJECT_ROOT / "cli.py",
        PROJECT_ROOT / "README.md",
    ]
    abs_path_hits: list[str] = []
    for target in portable_targets:
        if not target.is_file():
            continue
        txt = target.read_text(encoding="utf-8")
        for m in local_path_pattern.finditer(txt):
            rel = target.relative_to(PROJECT_ROOT)
            abs_path_hits.append(f"{rel}: {m.group(0)}")

    assert abs_path_hits == [], f"检测到非可移植本机绝对路径: {abs_path_hits}"
