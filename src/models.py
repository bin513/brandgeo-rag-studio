"""系统核心强类型数据模型。"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class ContentType(str, Enum):
    BLOG = "blog"
    FAQ = "faq"
    BRAND_INTRO = "brand_intro"
    PRODUCT_INTRO = "product_intro"

    @property
    def label(self) -> str:
        mapping = {
            ContentType.BLOG: "官网 Blog",
            ContentType.FAQ: "FAQ 问答集",
            ContentType.BRAND_INTRO: "品牌介绍",
            ContentType.PRODUCT_INTRO: "产品介绍",
        }
        return mapping[self]


class PageDocument(BaseModel):
    """单页 PDF 解析结构化表示。"""

    doc_id: str = "default"
    page_num: int
    chapter: str
    page_title: str
    native_text: str
    ocr_supplement: str = ""
    vlm_supplement: str = ""
    merged_text: str
    cards: list[str] = Field(default_factory=list)
    image_path: str
    image_count: int = 0


class Chunk(BaseModel):
    """Slide-Aware 双层语义切片模型。"""

    doc_id: str = "default"
    chunk_id: str
    page_num: int
    chunk_type: Literal["page_parent", "card_child"]
    chapter: str
    page_title: str
    raw_text: str
    contextual_text: str
    char_count: int


class QueryPlan(BaseModel):
    """写作意图分析与多维子查询计划。"""

    original_topic: str
    content_type: str
    in_domain: bool = True
    sub_queries: list[str] = Field(default_factory=list)
    explicit_requirements: list[str] = Field(default_factory=list)
    reasoning: str = ""


class RetrievedEvidence(BaseModel):
    """父页聚合后的检索证据条目。"""

    doc_id: str = "default"
    page_num: int
    chapter: str
    page_title: str
    full_page_text: str
    matched_snippets: list[str] = Field(default_factory=list)
    matched_queries: list[str] = Field(default_factory=list)
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None
    final_score: float = 0.0
    image_path: str = ""


class SufficiencyLevel(str, Enum):
    SUFFICIENT = "SUFFICIENT"
    PARTIAL = "PARTIAL"
    INSUFFICIENT = "INSUFFICIENT"


class SufficiencyReport(BaseModel):
    """第一道防线：检索充分性三级门控报告。"""

    level: SufficiencyLevel
    confidence: float = 0.0
    covered_aspects: list[str] = Field(default_factory=list)
    missing_aspects: list[str] = Field(default_factory=list)
    reason: str = ""


class MetricCheckItem(BaseModel):
    """单个数值/指标后置核验记录。"""

    metric_text: str
    verified: bool
    matched_pages: list[int] = Field(default_factory=list)


class GroundingVerification(BaseModel):
    """第三道防线：生成后页码角标与数字事实核验结果。"""

    cited_pages: list[int] = Field(default_factory=list)
    valid_cited_pages: list[int] = Field(default_factory=list)
    hallucinated_pages: list[int] = Field(default_factory=list)
    metrics_checked: list[MetricCheckItem] = Field(default_factory=list)
    all_citations_valid: bool = True
    metric_pass_rate: float = 1.0
    warnings: list[str] = Field(default_factory=list)


class GenerationOutput(BaseModel):
    """端到端写作与溯源交付结果。"""

    topic: str
    content_type: str
    include_faq: bool = True
    markdown_content: str
    json_ld: dict[str, Any] = Field(default_factory=dict)
    query_plan: QueryPlan
    sufficiency: SufficiencyReport
    evidences: list[RetrievedEvidence] = Field(default_factory=list)
    verification: GroundingVerification
    system_prompt_used: str = ""
    user_prompt_used: str = ""
    milvus_backend_used: str = ""
    embedding_backend_used: str = ""
