"""面向 GEO 领域词典增强与原文笔误同义归一化的 BM25 稀疏检索索引。"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from typing import Any

import jieba
from rank_bm25 import BM25Okapi

from src.config import RAGConfig
from src.models import Chunk

DOMAIN_TERMS = [
    "星澜智寻",
    "NovaPulse",
    "CiteEngine",
    "CiteRadar",
    "LLM-原生GEO",
    "LLM原生GEO",
    "原生GEO",
    "生成式引擎优化",
    "GEO",
    "JSON-LD",
    "Schema",
    "语料污染",
    "买家意图预测",
    "林知远",
    "Zhiyuan Lin",
    "苏沐晴",
    "Muqing Su",
    "VoltPeak",
    "ChatGPT",
    "Perplexity",
    "DeepSeek",
    "通义千问",
    "出海品牌",
    "跨境电商",
    "SaaS订阅",
    "敏捷共创",
    "全托管交付",
]

for _term in DOMAIN_TERMS:
    jieba.add_word(_term)

# 兼容原文 PPT 中少量错别字/形近词与标准词双向检索匹配
TYPO_SYNONYMS: dict[str, list[str]] = {
    "同义千问": ["通义千问"],
    "通义千问": ["同义千问"],
    "紫烟语言": ["自然语言"],
    "自然语言": ["紫烟语言"],
    "思维连": ["思维链"],
    "思维链": ["思维连"],
    "抓去": ["抓取"],
    "抓取": ["抓去"],
    "标竿": ["标杆"],
    "标杆": ["标竿"],
}

STOPWORDS = {
    "的",
    "了",
    "和",
    "与",
    "及",
    "在",
    "是",
    "为",
    "中",
    "对",
    "将",
    "通过",
    "进行",
    "一个",
    "什么",
    "为什么",
    "怎么",
    "如何",
    "我们",
    "可以",
    "需要",
}


def tokenize_zh(text: str) -> list[str]:
    """中文 + 英文缩写混合分词，并做领域同义词归一化扩展。"""
    norm_text = text.strip()
    tokens: list[str] = []
    for tok in jieba.cut_for_search(norm_text):
        t = tok.strip().lower()
        if not t or t in STOPWORDS:
            continue
        if re.fullmatch(r"[\W_]+", t):
            continue
        tokens.append(t)
        if t in TYPO_SYNONYMS:
            tokens.extend(TYPO_SYNONYMS[t])
    # 补充完整英文/数字组合词（如 json-ld / saas / b2b）
    for eng in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9\-+.]{1,}", norm_text.lower()):
        if eng not in tokens:
            tokens.append(eng)
    return tokens


class BM25LexicalStore:
    """持久化 Jieba-BM25 稀疏检索库（线程安全 + 原子写盘 + 多文档增量隔离）。"""

    def __init__(self, config: RAGConfig) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._records: list[dict[str, Any]] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        if self.config.bm25_index_path.exists():
            self.load()

    def has_index(self) -> bool:
        with self._lock:
            return self._bm25 is not None and len(self._records) > 0

    def _save_atomic_unlocked(self) -> None:
        self.config.ensure_dirs()
        target = self.config.bm25_index_path
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target.parent,
                prefix=".bm25_",
                suffix=".tmp",
                delete=False,
            ) as tf:
                tmp_path = tf.name
                json.dump(
                    {
                        "records": self._records,
                        "tokenized_corpus": self._tokenized_corpus,
                    },
                    tf,
                    ensure_ascii=False,
                )
                tf.flush()
                os.fsync(tf.fileno())
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            raise

    def _load_unlocked(self) -> None:
        if not self.config.bm25_index_path.exists():
            self._records = []
            self._tokenized_corpus = []
            self._bm25 = None
            return
        payload = json.loads(self.config.bm25_index_path.read_text(encoding="utf-8"))
        self._records = payload.get("records", [])
        self._tokenized_corpus = payload.get("tokenized_corpus", [])
        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None

    def rebuild(self, chunks: list[Chunk]) -> None:
        with self._lock:
            self._records = [
                {
                    "doc_id": getattr(c, "doc_id", "default"),
                    "chunk_id": c.chunk_id,
                    "page_num": c.page_num,
                    "chunk_type": c.chunk_type,
                    "chapter": c.chapter,
                    "page_title": c.page_title,
                    "text": c.contextual_text,
                }
                for c in chunks
            ]
            self._tokenized_corpus = [tokenize_zh(c.contextual_text) for c in chunks]
            self._bm25 = (
                BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None
            )
            self._save_atomic_unlocked()

    def load(self) -> None:
        with self._lock:
            self._load_unlocked()

    def upsert_document_chunks(self, doc_id: str, chunks: list[Chunk]) -> int:
        """原子增量更新单个文档的 BM25 切片，保留同工作空间下的其余文档。"""
        with self._lock:
            if self.config.bm25_index_path.exists():
                self._load_unlocked()

            kept_records: list[dict[str, Any]] = []
            kept_tokens: list[list[str]] = []
            for rec, toks in zip(self._records, self._tokenized_corpus):
                if rec.get("doc_id") != doc_id:
                    kept_records.append(rec)
                    kept_tokens.append(toks)

            for c in chunks:
                kept_records.append(
                    {
                        "doc_id": doc_id,
                        "chunk_id": c.chunk_id,
                        "page_num": c.page_num,
                        "chunk_type": c.chunk_type,
                        "chapter": c.chapter,
                        "page_title": c.page_title,
                        "text": c.contextual_text,
                    }
                )
                kept_tokens.append(tokenize_zh(c.contextual_text))

            self._records = kept_records
            self._tokenized_corpus = kept_tokens
            self._bm25 = (
                BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None
            )
            self._save_atomic_unlocked()
            return len(chunks)

    def delete_document_chunks(self, doc_id: str) -> int:
        """移除指定文档的所有 BM25 记录并原子重写索引文件。"""
        with self._lock:
            if self.config.bm25_index_path.exists():
                self._load_unlocked()

            if not self._records:
                return 0

            kept_records: list[dict[str, Any]] = []
            kept_tokens: list[list[str]] = []
            removed = 0
            for rec, toks in zip(self._records, self._tokenized_corpus):
                if rec.get("doc_id") == doc_id:
                    removed += 1
                else:
                    kept_records.append(rec)
                    kept_tokens.append(toks)

            if removed > 0:
                self._records = kept_records
                self._tokenized_corpus = kept_tokens
                self._bm25 = (
                    BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None
                )
                self._save_atomic_unlocked()
            return removed

    def search(self, query: str, top_k: int = 15) -> list[dict[str, Any]]:
        return self.search_scoped(query=query, top_k=top_k, doc_id=None)

    def search_scoped(
        self, query: str, top_k: int = 15, doc_id: str | None = None
    ) -> list[dict[str, Any]]:
        with self._lock:
            if self._bm25 is None or not self._records:
                return []
            q_tokens = tokenize_zh(query)
            if not q_tokens:
                return []
            scores = self._bm25.get_scores(q_tokens)
            # rank_bm25.BM25Okapi 在语料极小 (N <= 2) 时 IDF 可能 <= 0，退化为词项重叠度得分
            if len(self._records) <= 2:
                q_set = set(q_tokens)
                adjusted: list[float] = []
                for idx, sc in enumerate(scores):
                    if float(sc) > 0.0:
                        adjusted.append(float(sc))
                    else:
                        doc_tokens = set(self._tokenized_corpus[idx])
                        overlap = len(q_set & doc_tokens)
                        adjusted.append(
                            float(overlap) / len(q_set) if overlap > 0 else 0.0
                        )
                scores_iter = enumerate(adjusted)
            else:
                scores_iter = enumerate(scores)

            indexed = sorted(scores_iter, key=lambda x: x[1], reverse=True)
            results: list[dict[str, Any]] = []
            for idx, score in indexed:
                if float(score) <= 0.0:
                    continue
                rec = dict(self._records[idx])
                if doc_id is not None and rec.get("doc_id") != doc_id:
                    continue
                rec["score"] = float(score)
                results.append(rec)
                if len(results) >= top_k:
                    break
            return results
