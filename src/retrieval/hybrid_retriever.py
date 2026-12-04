"""混合检索器（Milvus 稠密向量 + Jieba-BM25 + RRF 融合 + BGE Reranker + 父页聚合 + 三级充分性门控）。"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import httpx

from src.config import RAGConfig
from src.indexing.bm25_store import BM25LexicalStore, tokenize_zh
from src.indexing.embedder import EmbeddingService
from src.indexing.milvus_store import MilvusVectorStore
from src.models import (
    PageDocument,
    QueryPlan,
    RetrievedEvidence,
    SufficiencyLevel,
    SufficiencyReport,
)


class HybridRetriever:
    """多路检索、融合精排与充分性门控核心引擎。"""

    def __init__(
        self,
        config: RAGConfig,
        embedder: EmbeddingService,
        milvus_store: MilvusVectorStore,
        bm25_store: BM25LexicalStore,
        pages: list[PageDocument],
    ) -> None:
        self.config = config
        self.embedder = embedder
        self.milvus_store = milvus_store
        self.bm25_store = bm25_store
        self.pages_by_num: dict[int, PageDocument] = {p.page_num: p for p in pages}

    def _call_reranker(
        self, query: str, documents: list[str]
    ) -> dict[int, float]:
        """调用硅基流动 /v1/rerank 接口（BAAI/bge-reranker-v2-m3），失败时静默降级。"""
        if not (
            self.config.enable_reranker
            and self.config.has_api_key
            and "siliconflow" in self.config.llm_base_url.lower()
            and documents
        ):
            return {}

        url = f"{self.config.llm_base_url.rstrip('/')}/rerank"
        headers = {
            "Authorization": f"Bearer {self.config.llm_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.config.reranker_model,
            "query": query,
            "documents": [d[:2000] for d in documents],
            "top_n": len(documents),
            "return_documents": False,
        }
        try:
            with httpx.Client(timeout=20.0) as client:
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code != 200:
                    return {}
                data = resp.json()
                scores: dict[int, float] = {}
                for item in data.get("results", []):
                    idx = int(item["index"])
                    scores[idx] = float(item["relevance_score"])
                return scores
        except Exception:
            return {}

    def retrieve(
        self,
        query_plan: QueryPlan,
        top_k_pages: int | None = None,
    ) -> list[RetrievedEvidence]:
        if not query_plan.in_domain:
            return []

        k_pages = top_k_pages or self.config.default_top_k_pages
        queries = list(dict.fromkeys([query_plan.original_topic] + query_plan.sub_queries))

        rrf_scores: dict[str, float] = defaultdict(float)
        dense_scores: dict[str, float] = defaultdict(float)
        bm25_scores: dict[str, float] = defaultdict(float)
        chunk_records: dict[str, dict[str, Any]] = {}
        chunk_queries: dict[str, list[str]] = defaultdict(list)

        for q in queries:
            q_vec, _, _ = self.embedder.embed_query(q)
            dense_hits = self.milvus_store.search(
                q_vec, top_k=self.config.top_k_per_subquery
            )
            for rank, hit in enumerate(dense_hits, start=1):
                cid = str(hit["chunk_id"])
                chunk_records[cid] = hit
                dense_scores[cid] = max(dense_scores[cid], float(hit["score"]))
                rrf_scores[cid] += 1.0 / (self.config.rrf_k + rank)
                if q not in chunk_queries[cid]:
                    chunk_queries[cid].append(q)

            sparse_hits = self.bm25_store.search(
                q, top_k=self.config.top_k_per_subquery
            )
            for rank, hit in enumerate(sparse_hits, start=1):
                cid = str(hit["chunk_id"])
                chunk_records[cid] = hit
                bm25_scores[cid] = max(bm25_scores[cid], float(hit["score"]))
                rrf_scores[cid] += 1.0 / (self.config.rrf_k + rank)
                if q not in chunk_queries[cid]:
                    chunk_queries[cid].append(q)

        if not chunk_records:
            return []

        # 按 RRF 初筛 Top 24 切片，送入可选 Reranker 精排
        sorted_cids = sorted(
            rrf_scores.keys(), key=lambda c: rrf_scores[c], reverse=True
        )[:24]
        rerank_docs = [chunk_records[cid]["text"] for cid in sorted_cids]
        rerank_map = self._call_reranker(query_plan.original_topic, rerank_docs)
        max_rrf = max(rrf_scores[c] for c in sorted_cids) or 1.0

        # 父页聚合：将同一页命中的多个 child/parent chunk 聚合回整页上下文
        page_agg: dict[int, dict[str, Any]] = {}
        for idx, cid in enumerate(sorted_cids):
            rec = chunk_records[cid]
            pnum = int(rec["page_num"])
            rerank_val = rerank_map.get(idx)
            norm_rrf = rrf_scores[cid] / max_rrf
            combined = (
                0.65 * rerank_val + 0.35 * norm_rrf
                if rerank_val is not None
                else rrf_scores[cid]
            )

            if pnum not in page_agg:
                page_agg[pnum] = {
                    "dense_score": dense_scores[cid],
                    "bm25_score": bm25_scores[cid],
                    "rrf_score": rrf_scores[cid],
                    "rerank_score": rerank_val,
                    "final_score": combined,
                    "snippets": [],
                    "queries": [],
                }
            entry = page_agg[pnum]
            entry["dense_score"] = max(entry["dense_score"], dense_scores[cid])
            entry["bm25_score"] = max(entry["bm25_score"], bm25_scores[cid])
            entry["rrf_score"] = max(entry["rrf_score"], rrf_scores[cid])
            if rerank_val is not None:
                entry["rerank_score"] = max(
                    entry["rerank_score"] if entry["rerank_score"] is not None else 0.0,
                    rerank_val,
                )
            entry["final_score"] = max(entry["final_score"], combined)

            snippet_body = rec["text"]
            if "\n" in snippet_body and snippet_body.startswith("[章节:"):
                snippet_body = snippet_body.split("\n", 1)[1].strip()
            if snippet_body and snippet_body not in entry["snippets"] and len(entry["snippets"]) < 3:
                entry["snippets"].append(snippet_body[:360])
            for q in chunk_queries[cid]:
                if q not in entry["queries"]:
                    entry["queries"].append(q)

        evidences: list[RetrievedEvidence] = []
        for pnum, info in sorted(
            page_agg.items(), key=lambda item: item[1]["final_score"], reverse=True
        )[:k_pages]:
            page_doc = self.pages_by_num.get(pnum)
            if not page_doc:
                continue
            evidences.append(
                RetrievedEvidence(
                    page_num=pnum,
                    chapter=page_doc.chapter,
                    page_title=page_doc.page_title,
                    full_page_text=page_doc.merged_text,
                    matched_snippets=info["snippets"],
                    matched_queries=info["queries"],
                    dense_score=round(info["dense_score"], 4),
                    bm25_score=round(info["bm25_score"], 4),
                    rrf_score=round(info["rrf_score"], 4),
                    rerank_score=(
                        round(info["rerank_score"], 4)
                        if info["rerank_score"] is not None
                        else None
                    ),
                    final_score=round(info["final_score"], 4),
                    image_path=page_doc.image_path,
                )
            )

        return evidences

    def evaluate_sufficiency(
        self, query_plan: QueryPlan, evidences: list[RetrievedEvidence]
    ) -> SufficiencyReport:
        """第一道防线：检索证据充分性三级门控。"""
        if not query_plan.in_domain or not evidences:
            return SufficiencyReport(
                level=SufficiencyLevel.INSUFFICIENT,
                confidence=0.0,
                covered_aspects=[],
                missing_aspects=[query_plan.original_topic],
                reason=query_plan.reasoning or "知识库中未检索到与该主题相关的有效依据，触发防幻觉拒答。",
            )

        max_dense = max(e.dense_score for e in evidences)
        max_bm25 = max(e.bm25_score for e in evidences)
        max_rrf = max(e.rrf_score for e in evidences)

        if max_dense < self.config.min_dense_score_threshold and max_bm25 < 1.2:
            return SufficiencyReport(
                level=SufficiencyLevel.INSUFFICIENT,
                confidence=round(max_dense, 3),
                covered_aspects=[],
                missing_aspects=[query_plan.original_topic],
                reason=(
                    f"最高向量相似度 ({max_dense:.3f}) 与 BM25 ({max_bm25:.2f}) "
                    "均低于可信阈值，无法支撑写作。"
                ),
            )

        combined_corpus = "\n".join(e.full_page_text for e in evidences)
        covered_aspects: list[str] = [
            f"命中 {len(evidences)} 页直接证据（覆盖 P{', P'.join(str(e.page_num) for e in evidences[:6])} 等）"
        ]
        missing_aspects: list[str] = []

        # 核查用户显式提出的细分信息要求是否在已检索页中有实质数字/条款依据
        for req in query_plan.explicit_requirements:
            req_lower = req.lower()
            # 对于明确已知手册未公开的报价数字/融资/SLA类诉求，检验原文是否真的存在货币价格数字或对应条款
            if any(k in req_lower for k in ["报价", "价格", "金额", "定价", "订阅"]):
                has_concrete_price = bool(
                    re.search(
                        r"(?:(?:￥|¥|rmb)\s*\d+|(?:\d+\s*(?:元|万)/(?:年|月|次|席位))|(?:usd\s*\d[\d,.]*\s*/\s*(?:mo|yr|month|year|seat|月|年))|(?:(?:年费|月费|单价|报价|售价|订阅费)\s*[:：为]?\s*\d+))",
                        combined_corpus.lower(),
                    )
                )
                if not has_concrete_price:
                    missing_aspects.append(req)
                    continue
            if any(k in req_lower for k in ["融资", "估值", "财报", "sla", "赔付", "违约"]):
                missing_aspects.append(req)
                continue

            req_tokens = [t for t in tokenize_zh(req) if len(t) >= 2]
            if req_tokens:
                hits = sum(1 for t in req_tokens if t in combined_corpus.lower())
                if hits / len(req_tokens) < 0.35:
                    missing_aspects.append(req)
                    continue
            covered_aspects.append(req)

        if missing_aspects:
            return SufficiencyReport(
                level=SufficiencyLevel.PARTIAL,
                confidence=round(min(0.85, max(max_dense, max_rrf * 10)), 3),
                covered_aspects=covered_aspects,
                missing_aspects=missing_aspects,
                reason="核心主题在 PDF 中有明确依据，但部分用户要求的细项（如具体价格数字或未披露指标）原文未提供，将仅围绕已证实部分撰写并明确声明缺失边界。",
            )

        return SufficiencyReport(
            level=SufficiencyLevel.SUFFICIENT,
            confidence=round(min(0.99, max(max_dense, 0.75)), 3),
            covered_aspects=covered_aspects,
            missing_aspects=[],
            reason=f"证据充足：已聚合 {len(evidences)} 页结构化品宣证据支撑本次创作。",
        )
