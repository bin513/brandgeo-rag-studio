"""全局配置与运行时设置管理。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent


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

    @classmethod
    def from_env(cls) -> "RAGConfig":
        """从 .env 与系统环境变量加载配置。"""
        _load_env_file()
        api_key = (
            os.getenv("LLM_API_KEY", "").strip()
            or os.getenv("SILICONFLOW_API_KEY", "").strip()
            or os.getenv("OPENAI_API_KEY", "").strip()
        )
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
