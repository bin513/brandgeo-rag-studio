"""API 请求与响应强类型 Pydantic Schema 定义。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from src.models import (
    GroundingVerification,
    RetrievedEvidence,
    SufficiencyReport,
)


class ErrorResponse(BaseModel):
    """统一结构化错误响应体。"""

    error_code: str
    message: str
    request_id: str


class HealthResponse(BaseModel):
    """Liveness 探针响应。"""

    status: str = "ok"


class ReadyResponse(BaseModel):
    """Readiness 探针响应。"""

    status: str
    sqlite: dict[str, Any] = Field(default_factory=dict)
    milvus: dict[str, Any] = Field(default_factory=dict)
    queue: dict[str, Any] = Field(default_factory=dict)


class WorkspaceCreateRequest(BaseModel):
    """创建工作空间请求。"""

    workspace_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    name: str = Field(default="", max_length=128)
    brand_name: str = Field(default="", max_length=128)
    brand_url: str = Field(default="", max_length=256)
    brand_email: str = Field(default="", max_length=128)
    document_title: str = Field(default="", max_length=256)


class WorkspaceResponse(BaseModel):
    """工作空间详情响应。"""

    tenant_id: str
    workspace_id: str
    name: str = ""
    brand_name: str = ""
    brand_url: str = ""
    brand_email: str = ""
    document_title: str = ""
    created_at: str = ""
    updated_at: str = ""


class WorkspaceListResponse(BaseModel):
    """工作空间列表响应。"""

    workspaces: list[WorkspaceResponse] = Field(default_factory=list)


class DocumentUploadResponse(BaseModel):
    """PDF 文档上传受理或幂等复用响应。"""

    doc_id: str
    task_id: str
    tenant_id: str
    workspace_id: str
    status: str
    reused: bool = False
    sha256: str = ""
    original_filename: str = ""


class DocumentItem(BaseModel):
    """工作空间文档条目。"""

    doc_id: str
    tenant_id: str
    workspace_id: str
    sha256: str = ""
    original_filename: str = ""
    status: str
    pages_count: int = 0
    chunks_count: int = 0
    error_message: str | None = None
    created_at: str = ""
    updated_at: str = ""


class DocumentListResponse(BaseModel):
    """工作空间文档列表响应。"""

    workspace_id: str
    documents: list[DocumentItem] = Field(default_factory=list)


class DocumentDeleteResponse(BaseModel):
    """文档级联删除响应。"""

    doc_id: str
    status: str = "DELETED"
    deleted_milvus_chunks: int = 0
    deleted_bm25_chunks: int = 0


class TaskStatusResponse(BaseModel):
    """异步解析任务状态响应。"""

    task_id: str
    doc_id: str
    tenant_id: str
    workspace_id: str
    status: str
    stage: str = ""
    progress_pct: int = 0
    error_code: str | None = None
    error_message: str | None = None
    created_at: str = ""
    updated_at: str = ""


class GenerateRequest(BaseModel):
    """品牌内容生成请求。"""

    topic: str = Field(..., min_length=1, max_length=2000)
    workspace_id: str = Field(default="default", min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    doc_id: str | None = Field(default=None, max_length=64)
    content_type: Literal["blog", "faq", "brand_intro", "product_intro"] = "blog"
    include_faq: bool = True
    top_k_pages: int = Field(default=10, ge=1, le=50)


class CitedPageItem(BaseModel):
    """生成内容引用的原页元数据与受保护图片地址。"""

    doc_id: str
    page_num: int
    page_title: str = ""
    chapter: str = ""
    image_url: str


class GenerateResponse(BaseModel):
    """同步品牌内容生成响应。"""

    topic: str
    workspace_id: str
    doc_id: str | None = None
    content_type: str
    include_faq: bool
    markdown_content: str
    json_ld: dict[str, Any] = Field(default_factory=dict)
    cited_pages: list[CitedPageItem] = Field(default_factory=list)
    sufficiency: SufficiencyReport
    verification: GroundingVerification
    evidences: list[RetrievedEvidence] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    token_usage: dict[str, int] = Field(default_factory=dict)
    milvus_backend_used: str = ""
    embedding_backend_used: str = ""


class MetricsSummaryResponse(BaseModel):
    """租户级运行指标摘要骨架。"""

    tenant_id: str
    documents_total: int = 0
    documents_completed: int = 0
    tasks_pending: int = 0
    tasks_failed: int = 0
    extra: dict[str, Any] = Field(default_factory=dict)


class DocumentMetrics(BaseModel):
    """租户文档状态聚合指标。"""

    total: int = 0
    completed: int = 0
    processing: int = 0
    failed: int = 0
    by_status: dict[str, int] = Field(default_factory=dict)


class TaskMetrics(BaseModel):
    """租户任务状态聚合指标。"""

    pending: int = 0
    processing: int = 0
    completed: int = 0
    failed: int = 0
    by_status: dict[str, int] = Field(default_factory=dict)


class SufficiencyDistributionMetrics(BaseModel):
    """租户充分性门控分布统计。"""

    SUFFICIENT: int = 0
    PARTIAL: int = 0
    INSUFFICIENT: int = 0


class VerificationMetrics(BaseModel):
    """租户事实核验通过率统计。"""

    total_generations: int = 0
    avg_metric_pass_rate: float = 0.0
    citation_valid_rate: float = 0.0


class LatencyMetrics(BaseModel):
    """租户分阶段平均耗时（毫秒）。"""

    avg_parse_ms: float = 0.0
    avg_retrieve_ms: float = 0.0
    avg_generate_ms: float = 0.0
    avg_verify_ms: float = 0.0
    avg_total_ms: float = 0.0


class TokenMetrics(BaseModel):
    """租户累计 Token 消耗统计。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class TenantMetricsResponse(BaseModel):
    """租户持久化全量运行指标响应。"""

    tenant_id: str
    documents: DocumentMetrics = Field(default_factory=DocumentMetrics)
    tasks: TaskMetrics = Field(default_factory=TaskMetrics)
    sufficiency_distribution: SufficiencyDistributionMetrics = Field(
        default_factory=SufficiencyDistributionMetrics
    )
    verification: VerificationMetrics = Field(default_factory=VerificationMetrics)
    latency_ms: LatencyMetrics = Field(default_factory=LatencyMetrics)
    tokens: TokenMetrics = Field(default_factory=TokenMetrics)
