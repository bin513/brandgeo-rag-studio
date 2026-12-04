"""面向 GEO 领域词典增强与原文笔误同义归一化的 BM25 稀疏检索索引。"""

from __future__ import annotations

import json
import re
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
    """持久化 Jieba-BM25 稀疏检索库。"""

    def __init__(self, config: RAGConfig) -> None:
        self.config = config
        self._records: list[dict[str, Any]] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        if self.config.bm25_index_path.exists():
            self.load()

    def has_index(self) -> bool:
        return self._bm25 is not None and len(self._records) > 0

    def rebuild(self, chunks: list[Chunk]) -> None:
        self.config.ensure_dirs()
        self._records = [
            {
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
        self._bm25 = BM25Okapi(self._tokenized_corpus)
        self.config.bm25_index_path.write_text(
            json.dumps(
                {
                    "records": self._records,
                    "tokenized_corpus": self._tokenized_corpus,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def load(self) -> None:
        payload = json.loads(self.config.bm25_index_path.read_text(encoding="utf-8"))
        self._records = payload.get("records", [])
        self._tokenized_corpus = payload.get("tokenized_corpus", [])
        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)

    def search(self, query: str, top_k: int = 15) -> list[dict[str, Any]]:
        if self._bm25 is None or not self._records:
            return []
        q_tokens = tokenize_zh(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        results: list[dict[str, Any]] = []
        for idx, score in indexed:
            if float(score) <= 0.0:
                continue
            rec = dict(self._records[idx])
            rec["score"] = float(score)
            results.append(rec)
        return results
