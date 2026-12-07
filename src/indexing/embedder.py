"""多后端文本向量化服务：优先 SiliconFlow BAAI/bge-m3，支持本地中文模型与离线回退。"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

import jieba
import numpy as np

from src.config import RAGConfig
from src.services.resilience import OutboundCallGuard


def _l2_normalize(vectors: list[list[float]]) -> list[list[float]]:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / norms).tolist()


class _DeterministicHashEmbedder:
    """无网络且未缓存本地模型时的确定性语义哈希向量兜底（512维）。"""

    dim = 512

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            cleaned = re.sub(r"\s+", " ", text.lower()).strip()
            tokens = list(jieba.cut(cleaned))
            # 融合词级特征与字符 2-gram 特征
            features = tokens + [
                cleaned[i : i + 2] for i in range(max(0, len(cleaned) - 1))
            ]
            for feat in features:
                if not feat.strip():
                    continue
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest, "little")
                idx = h % self.dim
                sign = 1.0 if ((h >> 1) & 1) == 0 else -1.0
                weight = 1.5 if len(feat) >= 2 else 0.7
                vec[idx] += sign * weight
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec /= norm
            out.append(vec.tolist())
        return out


class EmbeddingService:
    """统一向量化适配器。"""

    def __init__(self, config: RAGConfig) -> None:
        self.config = config
        self._fastembed_model: Any = None
        self._active_backend: str = ""
        self._outbound_guard = OutboundCallGuard(
            max_concurrency=max(1, int(getattr(config, "max_concurrent_generations", 4))),
            timeout_seconds=float(getattr(config, "upstream_timeout_seconds", 60.0)),
            max_attempts=max(1, int(getattr(config, "upstream_max_retries", 3))),
            failure_threshold=max(1, int(getattr(config, "circuit_breaker_threshold", 5))),
            recovery_timeout=float(
                getattr(config, "circuit_breaker_recovery_seconds", 30.0)
            ),
        )

    @property
    def active_backend(self) -> str:
        if self._active_backend:
            return self._active_backend
        if self._should_use_api():
            return f"API ({self.config.embedding_model})"
        return f"Local ({self.config.local_embedding_model})"

    def _should_use_api(self) -> bool:
        provider = self.config.embedding_provider
        if provider == "api":
            return self.config.has_api_key
        if provider == "local":
            return False
        # auto 模式
        return self.config.has_api_key

    def _embed_via_api(self, texts: list[str]) -> tuple[list[list[float]], int, str]:
        from openai import OpenAI

        client = OpenAI(
            api_key=self.config.llm_api_key,
            base_url=self.config.llm_base_url,
            timeout=60.0,
        )
        all_vecs: list[list[float]] = []
        batch_size = 16
        for i in range(0, len(texts), batch_size):
            batch = [t[:8000] if len(t) > 8000 else t for t in texts[i : i + batch_size]]
            resp = self._outbound_guard.call_sync(
                client.embeddings.create,
                model=self.config.embedding_model,
                input=batch,
            )
            ordered = sorted(resp.data, key=lambda item: item.index)
            all_vecs.extend([item.embedding for item in ordered])
        normed = _l2_normalize(all_vecs)
        dim = len(normed[0]) if normed else 1024
        label = f"API ({self.config.embedding_model}, {dim}d)"
        self._active_backend = label
        return normed, dim, label

    def _embed_via_local(self, texts: list[str]) -> tuple[list[list[float]], int, str]:
        if self.config.embedding_provider == "hash":
            fallback = _DeterministicHashEmbedder()
            vecs = fallback.embed(texts)
            label = f"Offline Hash Fallback ({fallback.dim}d)"
            self._active_backend = label
            return vecs, fallback.dim, label
        try:
            if self._fastembed_model is None:
                import socket
                from pathlib import Path
                from fastembed import TextEmbedding

                # 快速探测网络是否可达 huggingface.co（避免无网环境触发长退避重试）
                model_slug = self.config.local_embedding_model.replace("/", "--")
                cache_dir = Path.home() / ".cache" / "fastembed"
                has_local_model = cache_dir.exists() and any(
                    model_slug.lower() in p.name.lower() for p in cache_dir.iterdir()
                )
                if not has_local_model:
                    with socket.create_connection(("huggingface.co", 443), timeout=1.2):
                        pass

                self._fastembed_model = TextEmbedding(
                    model_name=self.config.local_embedding_model
                )
            vecs = [vec.tolist() for vec in self._fastembed_model.embed(texts)]
            normed = _l2_normalize(vecs)
            dim = len(normed[0]) if normed else 512
            label = f"Local FastEmbed ({self.config.local_embedding_model}, {dim}d)"
            self._active_backend = label
            return normed, dim, label
        except Exception:
            fallback = _DeterministicHashEmbedder()
            vecs = fallback.embed(texts)
            label = f"Offline Hash Fallback ({fallback.dim}d)"
            self._active_backend = label
            return vecs, fallback.dim, label

    def embed_documents(self, texts: list[str]) -> tuple[list[list[float]], int, str]:
        if not texts:
            return [], 0, self.active_backend
        if self._should_use_api():
            try:
                return self._embed_via_api(texts)
            except Exception:
                # 若 API 向量化失败（例如额度/网络异常），降级本地向量模型保证系统可用
                return self._embed_via_local(texts)
        return self._embed_via_local(texts)

    def embed_query(self, text: str) -> tuple[list[float], int, str]:
        vecs, dim, label = self.embed_documents([text])
        return vecs[0], dim, label
