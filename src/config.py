"""全局配置与运行时设置管理。"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def validate_safe_id(val: str, field_name: str = "id") -> str:
    """校验租户/工作空间/文档 ID 格式，防止路径穿越与 Milvus 过滤表达式注入。"""
    if not isinstance(val, str) or not SAFE_ID_RE.fullmatch(val):
        raise ValueError(
            f"非法的 {field_name}: 仅允许 1-64 位字母、数字、下划线或短横线"
        )
    return val


def _load_env_file() -> None:
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)


def _resolve_env_path(env_key: str, default: Path) -> Path:
    raw = os.getenv(env_key, "").strip()
    if not raw:
        return default
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()


def _parse_int_env(env_key: str, default: int) -> int:
    raw = os.getenv(env_key, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _parse_float_env(env_key: str, default: float) -> float:
    raw = os.getenv(env_key, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _parse_bool_env(env_key: str, default: bool) -> bool:
    raw = os.getenv(env_key, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return default


class RAGConfig(BaseModel):
    """系统运行配置，默认针对硅基流动 SiliconFlow 与 Docker Milvus Standalone 优化。"""

    project_root: Path = Field(default=PROJECT_ROOT)
    pdf_path: Path = Field(default=PROJECT_ROOT / "data" / "novapulse_brochure.pdf")
    parsed_dir: Path = Field(default=PROJECT_ROOT / "data" / "parsed")
    index_dir: Path = Field(default=PROJECT_ROOT / "data" / "index")
    outputs_dir: Path = Field(default=PROJECT_ROOT / "outputs")

    # 品牌与知识库元数据配置（支持通过环境变量或运行时覆盖切换任意品牌）
    brand_name: str = Field(default="星澜智寻（NovaPulse）")
    brand_url: str = Field(default="https://novapulse.example.com")
    brand_email: str = Field(default="hello@novapulse.example.com")
    document_title: str = Field(
        default="星澜智寻（NovaPulse）CiteEngine 原生 GEO 品宣白皮书"
    )

    # LLM / VLM / Reranker 接口配置
    llm_api_key: str = Field(default="")
    llm_base_url: str = Field(default="https://api.siliconflow.cn/v1")
    llm_model: str = Field(default="deepseek-ai/DeepSeek-V3")
    llm_temperature: float = Field(default=0.2)

    # Embedding 配置
    embedding_provider: str = Field(default="auto")  # auto | api | local
    embedding_model: str = Field(default="BAAI/bge-m3")
    local_embedding_model: str = Field(default="BAAI/bge-small-zh-v1.5")

    # VLM 图表识图补全配置
    enable_vlm_enrichment: bool = Field(default=True)
    vlm_model: str = Field(default="Qwen/Qwen2.5-VL-72B-Instruct")

    # Reranker 精排配置
    enable_reranker: bool = Field(default=True)
    reranker_model: str = Field(default="BAAI/bge-reranker-v2-m3")

    # Milvus 向量库配置
    milvus_uri: str = Field(default="http://localhost:19530")
    milvus_token: str = Field(default="")
    milvus_lite_path: Path = Field(
        default=PROJECT_ROOT / "data" / "index" / "brand_milvus.db"
    )
    milvus_collection: str = Field(default="brand_rag_chunks")

    # 检索与门控阈值
    top_k_per_subquery: int = Field(default=15)
    default_top_k_pages: int = Field(default=10)
    rrf_k: int = Field(default=60)
    min_dense_score_threshold: float = Field(default=0.28)
    min_rrf_score_threshold: float = Field(default=0.012)

    # 多租户隔离、API 网关与持久化配置
    tenant_id: str = Field(default="default")
    workspace_id: str = Field(default="default")
    doc_id: str = Field(default="default")
    sqlite_db_path: Path = Field(
        default=PROJECT_ROOT / "data" / "runtime" / "brandgeo.sqlite3"
    )
    tenants_root_dir: Path = Field(default=PROJECT_ROOT / "data" / "tenants")
    max_pdf_pages: int = Field(default=200)
    max_upload_mb: int = Field(default=50)
    redis_url: str = Field(default="")
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8501", "http://localhost:3000"]
    )
    rate_limit_rpm: int = Field(default=60)
    rate_limit_burst: int = Field(default=20)
    tenant_api_keys_raw: str = Field(default="")

    # 韧性、并发与任务调度配置
    task_timeout_seconds: int = Field(default=300)
    upstream_timeout_seconds: float = Field(default=60.0)
    upstream_max_retries: int = Field(default=3)
    circuit_breaker_threshold: int = Field(default=5)
    circuit_breaker_recovery_seconds: float = Field(default=30.0)
    max_concurrent_generations: int = Field(default=4)
    allow_dev_default_key: bool = Field(default=True)

    @classmethod
    def from_env(cls) -> "RAGConfig":
        """从 .env 与系统环境变量加载配置。"""
        _load_env_file()
        api_key = (
            os.getenv("LLM_API_KEY", "").strip()
            or os.getenv("SILICONFLOW_API_KEY", "").strip()
            or os.getenv("OPENAI_API_KEY", "").strip()
        )
        raw_origins = os.getenv(
            "CORS_ORIGINS", "http://localhost:8501,http://localhost:3000"
        )
        cors_origins = [item.strip() for item in raw_origins.split(",") if item.strip()]
        return cls(
            pdf_path=_resolve_env_path(
                "PDF_PATH", PROJECT_ROOT / "data" / "novapulse_brochure.pdf"
            ),
            brand_name=os.getenv("BRAND_NAME", "").strip() or "星澜智寻（NovaPulse）",
            brand_url=os.getenv("BRAND_URL", "").strip()
            or "https://novapulse.example.com",
            brand_email=os.getenv("BRAND_EMAIL", "").strip()
            or "hello@novapulse.example.com",
            document_title=os.getenv("DOCUMENT_TITLE", "").strip()
            or "星澜智寻（NovaPulse）CiteEngine 原生 GEO 品宣白皮书",
            llm_api_key=api_key,
            llm_base_url=os.getenv(
                "LLM_BASE_URL", "https://api.siliconflow.cn/v1"
            ).strip(),
            llm_model=os.getenv("LLM_MODEL", "deepseek-ai/DeepSeek-V3").strip(),
            embedding_provider=os.getenv("EMBEDDING_PROVIDER", "auto").strip().lower(),
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3").strip(),
            local_embedding_model=os.getenv(
                "LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"
            ).strip(),
            enable_vlm_enrichment=os.getenv("ENABLE_VLM_ENRICHMENT", "true").lower()
            in {"1", "true", "yes", "on"},
            vlm_model=os.getenv("VLM_MODEL", "Qwen/Qwen2.5-VL-72B-Instruct").strip(),
            enable_reranker=os.getenv("ENABLE_RERANKER", "true").lower()
            in {"1", "true", "yes", "on"},
            reranker_model=os.getenv(
                "RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"
            ).strip(),
            milvus_uri=os.getenv("MILVUS_URI", "http://localhost:19530").strip(),
            milvus_token=os.getenv("MILVUS_TOKEN", "").strip(),
            milvus_lite_path=_resolve_env_path(
                "MILVUS_LITE_PATH",
                PROJECT_ROOT / "data" / "index" / "brand_milvus.db",
            ),
            milvus_collection=os.getenv(
                "MILVUS_COLLECTION", "brand_rag_chunks"
            ).strip()
            or "brand_rag_chunks",
            sqlite_db_path=_resolve_env_path(
                "SQLITE_DB_PATH",
                PROJECT_ROOT / "data" / "runtime" / "brandgeo.sqlite3",
            ),
            tenants_root_dir=_resolve_env_path(
                "TENANTS_ROOT_DIR",
                PROJECT_ROOT / "data" / "tenants",
            ),
            max_pdf_pages=_parse_int_env("MAX_PDF_PAGES", 200),
            max_upload_mb=_parse_int_env("MAX_UPLOAD_MB", 50),
            redis_url=os.getenv("REDIS_URL", "").strip(),
            cors_origins=cors_origins
            or ["http://localhost:8501", "http://localhost:3000"],
            rate_limit_rpm=_parse_int_env("RATE_LIMIT_RPM", 60),
            rate_limit_burst=_parse_int_env("RATE_LIMIT_BURST", 20),
            tenant_api_keys_raw=os.getenv("TENANT_API_KEYS", "").strip(),
            task_timeout_seconds=_parse_int_env("TASK_TIMEOUT_SECONDS", 300),
            upstream_timeout_seconds=_parse_float_env("UPSTREAM_TIMEOUT_SECONDS", 60.0),
            upstream_max_retries=_parse_int_env("UPSTREAM_MAX_RETRIES", 3),
            circuit_breaker_threshold=_parse_int_env("CIRCUIT_BREAKER_THRESHOLD", 5),
            circuit_breaker_recovery_seconds=_parse_float_env(
                "CIRCUIT_BREAKER_RECOVERY_SECONDS", 30.0
            ),
            max_concurrent_generations=_parse_int_env("MAX_CONCURRENT_GENERATIONS", 4),
            allow_dev_default_key=_parse_bool_env("ALLOW_DEV_DEFAULT_KEY", True),
        )

    @property
    def has_api_key(self) -> bool:
        key = self.llm_api_key.strip()
        return bool(key) and not key.startswith("your_")

    @property
    def page_images_dir(self) -> Path:
        return self.parsed_dir / "page_images"

    @property
    def pages_json_path(self) -> Path:
        return self.parsed_dir / "pages.json"

    @property
    def chunks_json_path(self) -> Path:
        return self.parsed_dir / "chunks.json"

    @property
    def bm25_index_path(self) -> Path:
        return self.index_dir / "bm25_index.json"

    @property
    def index_meta_path(self) -> Path:
        return self.index_dir / "index_meta.json"

    def ensure_dirs(self) -> None:
        self.parsed_dir.mkdir(parents=True, exist_ok=True)
        self.page_images_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    def with_overrides(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        llm_model: Optional[str] = None,
        enable_reranker: Optional[bool] = None,
        enable_vlm_enrichment: Optional[bool] = None,
        embedding_provider: Optional[str] = None,
        pdf_path: Optional[Path] = None,
        brand_name: Optional[str] = None,
        document_title: Optional[str] = None,
    ) -> "RAGConfig":
        """返回带运行时覆盖参数的副本（供 Streamlit 侧边栏动态配置）。"""
        updates: dict = {}
        if api_key is not None:
            updates["llm_api_key"] = api_key.strip()
        if base_url is not None and base_url.strip():
            updates["llm_base_url"] = base_url.strip()
        if llm_model is not None and llm_model.strip():
            updates["llm_model"] = llm_model.strip()
        if enable_reranker is not None:
            updates["enable_reranker"] = enable_reranker
        if enable_vlm_enrichment is not None:
            updates["enable_vlm_enrichment"] = enable_vlm_enrichment
        if embedding_provider is not None:
            updates["embedding_provider"] = embedding_provider
        if pdf_path is not None:
            updates["pdf_path"] = Path(pdf_path)
        if brand_name is not None and brand_name.strip():
            updates["brand_name"] = brand_name.strip()
        if document_title is not None and document_title.strip():
            updates["document_title"] = document_title.strip()
        return self.model_copy(update=updates)

    def scoped_copy(
        self,
        tenant_id: str,
        workspace_id: str,
        doc_id: str = "default",
        *,
        pdf_path: Path | None = None,
        brand_name: str | None = None,
        brand_url: str | None = None,
        brand_email: str | None = None,
        document_title: str | None = None,
    ) -> "RAGConfig":
        """生成面向特定租户/工作空间/文档的两级硬隔离路径配置副本。"""
        tid = validate_safe_id(tenant_id, "tenant_id")
        wid = validate_safe_id(workspace_id, "workspace_id")
        did = validate_safe_id(doc_id, "doc_id")

        ws_dir = self.tenants_root_dir / tid / "workspaces" / wid
        updates: dict = {
            "tenant_id": tid,
            "workspace_id": wid,
            "doc_id": did,
            "parsed_dir": ws_dir / "docs" / did / "parsed",
            "index_dir": ws_dir / "index",
        }
        if pdf_path is not None:
            updates["pdf_path"] = Path(pdf_path)
        if brand_name is not None and brand_name.strip():
            updates["brand_name"] = brand_name.strip()
        if brand_url is not None and brand_url.strip():
            updates["brand_url"] = brand_url.strip()
        if brand_email is not None and brand_email.strip():
            updates["brand_email"] = brand_email.strip()
        if document_title is not None and document_title.strip():
            updates["document_title"] = document_title.strip()
        return self.model_copy(update=updates)
