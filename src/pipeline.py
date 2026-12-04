"""端到端 BrandGEO RAG 品牌内容写作编排器。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import RAGConfig
from src.generation.verifier import GroundingVerifier
from src.generation.writer import GroundedContentWriter, build_json_ld
from src.indexing.bm25_store import BM25LexicalStore
from src.indexing.embedder import EmbeddingService
from src.indexing.milvus_store import MilvusVectorStore
from src.models import Chunk, GenerationOutput, PageDocument
from src.parser.chunker import SlideHierarchicalChunker
from src.parser.pdf_parser import BrochurePDFParser
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.query_planner import WritingQueryPlanner


class BrandRAGPipeline:
    """统一编排 PDF解析 -> 切片 -> Milvus/BM25索引 -> 检索门控 -> 生成 -> 核验。"""

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or RAGConfig.from_env()
        self.config.ensure_dirs()
        self.parser = BrochurePDFParser(self.config)
        self.chunker = SlideHierarchicalChunker(self.config)
        self.embedder = EmbeddingService(self.config)
        self.milvus_store = MilvusVectorStore(self.config)
        self.bm25_store = BM25LexicalStore(self.config)
        self.planner = WritingQueryPlanner(self.config)
        self.writer = GroundedContentWriter(self.config)
        self.verifier = GroundingVerifier()

        self._pages: list[PageDocument] | None = None
        self._chunks: list[Chunk] | None = None

    def ingest(
        self,
        force_reparse: bool = False,
        enable_ocr: bool = True,
        enable_vlm: bool | None = None,
    ) -> dict[str, Any]:
        """执行离线解析、切片与 Milvus + BM25 建库。"""
        pages = self.parser.parse(
            force_reparse=force_reparse,
            enable_ocr=enable_ocr,
            enable_vlm=enable_vlm,
        )
        chunks = self.chunker.chunk_pages(pages, persist=True)
        texts = [c.contextual_text for c in chunks]
        vectors, dim, emb_backend = self.embedder.embed_documents(texts)

        self.milvus_store.rebuild(
            chunks=chunks,
            vectors=vectors,
            dim=dim,
            embedding_backend=emb_backend,
        )
        self.bm25_store.rebuild(chunks)

        self._pages = pages
        self._chunks = chunks

        parent_count = sum(1 for c in chunks if c.chunk_type == "page_parent")
        child_count = sum(1 for c in chunks if c.chunk_type == "card_child")
        ocr_pages = sum(1 for p in pages if p.ocr_supplement)
        vlm_pages = sum(1 for p in pages if p.vlm_supplement)

        return {
            "pages": len(pages),
            "chunks_total": len(chunks),
            "parent_chunks": parent_count,
            "child_chunks": child_count,
            "ocr_enriched_pages": ocr_pages,
            "vlm_enriched_pages": vlm_pages,
            "embedding_dim": dim,
            "embedding_backend": emb_backend,
            "milvus_backend": self.milvus_store.backend_label,
        }

    def ensure_ready(self) -> None:
        """若尚未建库或向量维度与当前 Embedding 后端不一致，自动完成建库/对齐。"""
        if not self.config.pages_json_path.exists() or not self.config.chunks_json_path.exists():
            self.ingest(force_reparse=False)
            return

        if self._pages is None:
            self._pages = self.parser.load_cached_pages()
        if self._chunks is None:
            self._chunks = self.chunker.load_cached_chunks()

        if not self.milvus_store.has_index() or not self.bm25_store.has_index():
            texts = [c.contextual_text for c in self._chunks]
            vectors, dim, emb_backend = self.embedder.embed_documents(texts)
            self.milvus_store.rebuild(self._chunks, vectors, dim, emb_backend)
            self.bm25_store.rebuild(self._chunks)
            return

        # 维度自检：当用户从无 Key 本地向量切换为硅基流动 BAAI/bge-m3 (1024维) 时自动重建索引
        meta = self.milvus_store.get_index_meta()
        indexed_dim = meta.get("dim")
        _, q_dim, emb_backend = self.embedder.embed_query("维度探针")
        if indexed_dim != q_dim:
            texts = [c.contextual_text for c in self._chunks]
            vectors, dim, emb_backend = self.embedder.embed_documents(texts)
            self.milvus_store.rebuild(self._chunks, vectors, dim, emb_backend)

    def get_pages(self) -> list[PageDocument]:
        self.ensure_ready()
        assert self._pages is not None
        return self._pages

    def get_chunks(self) -> list[Chunk]:
        self.ensure_ready()
        assert self._chunks is not None
        return self._chunks

    def generate(
        self,
        topic: str,
        content_type: str = "blog",
        include_faq: bool = True,
        top_k_pages: int | None = None,
    ) -> GenerationOutput:
        """执行完整在线 RAG 写作与三道防线核验链路。"""
        self.ensure_ready()
        assert self._pages is not None

        query_plan = self.planner.plan(topic=topic, content_type=content_type)
        retriever = HybridRetriever(
            config=self.config,
            embedder=self.embedder,
            milvus_store=self.milvus_store,
            bm25_store=self.bm25_store,
            pages=self._pages,
        )
        evidences = retriever.retrieve(query_plan=query_plan, top_k_pages=top_k_pages)
        sufficiency = retriever.evaluate_sufficiency(
            query_plan=query_plan, evidences=evidences
        )

        markdown_content, sys_prompt, usr_prompt = self.writer.generate(
            topic=topic,
            content_type=content_type,
            include_faq=include_faq,
            evidences=evidences,
            sufficiency=sufficiency,
        )
        verification = self.verifier.verify(
            markdown_content=markdown_content,
            evidences=evidences,
            sufficiency=sufficiency,
        )
        json_ld = build_json_ld(
            markdown_content=markdown_content,
            topic=topic,
            content_type=content_type,
            cited_pages=verification.valid_cited_pages,
            sufficiency=sufficiency,
            brand_name=self.config.brand_name,
            brand_url=self.config.brand_url,
            brand_email=self.config.brand_email,
            document_title=self.config.document_title,
        )

        return GenerationOutput(
            topic=topic,
            content_type=content_type,
            include_faq=include_faq,
            markdown_content=markdown_content,
            json_ld=json_ld,
            query_plan=query_plan,
            sufficiency=sufficiency,
            evidences=evidences,
            verification=verification,
            system_prompt_used=sys_prompt,
            user_prompt_used=usr_prompt,
            milvus_backend_used=self.milvus_store.backend_label,
            embedding_backend_used=self.embedder.active_backend,
        )

    def export_output(
        self, result: GenerationOutput, output_prefix: str | Path
    ) -> dict[str, Path]:
        """将写作结果、引用溯源表、JSON-LD Schema 与审计轨迹落盘。"""
        prefix = Path(output_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)

        md_path = prefix.with_suffix(".md")
        schema_path = Path(f"{prefix}.schema.json")
        trace_path = Path(f"{prefix}.trace.json")

        # 拼接可读引用溯源清单与核验状态
        ev_by_page = {ev.page_num: ev for ev in result.evidences}
        ref_lines = [
            result.markdown_content.rstrip(),
            "",
            "---",
            "",
            "## 引用依据与事实核验摘要（系统自动生成）",
            "",
            f"- **检索充分性门控**: `{result.sufficiency.level.value}` — {result.sufficiency.reason}",
            f"- **引文角标合法性**: `{'全部合法' if result.verification.all_citations_valid else '存在需复核项'}` （共引用 {len(result.verification.cited_pages)} 页）",
            f"- **量化数值核验通过率**: `{result.verification.metric_pass_rate * 100:.1f}%` （核验 {len(result.verification.metrics_checked)} 项数值）",
            f"- **向量存储引擎**: `{result.milvus_backend_used}` | **向量模型**: `{result.embedding_backend_used}`",
            "",
        ]
        pages_to_list = result.verification.valid_cited_pages or [
            ev.page_num for ev in result.evidences[:5]
        ]
        if pages_to_list and result.evidences:
            ref_lines.append("| 页码 | 所属章节 | 页面标题 | 命中关键依据片段 |")
            ref_lines.append("| :--- | :--- | :--- | :--- |")
            for pnum in pages_to_list:
                ev = ev_by_page.get(pnum)
                if not ev:
                    continue
                snippet = (ev.matched_snippets[0] if ev.matched_snippets else ev.full_page_text)[:110].replace("\n", " ").replace("|", "\\|")
                title_clean = ev.page_title.replace("|", "\\|")
                ref_lines.append(
                    f"| **P{pnum}** | {ev.chapter} | {title_clean} | {snippet}... |"
                )

        md_path.write_text("\n".join(ref_lines) + "\n", encoding="utf-8")
        schema_path.write_text(
            json.dumps(result.json_ld, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        trace_path.write_text(
            result.model_dump_json(indent=2), encoding="utf-8"
        )
        return {
            "markdown": md_path,
            "schema": schema_path,
            "trace": trace_path,
        }
