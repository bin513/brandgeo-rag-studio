"""Milvus 向量存储层：Docker Milvus Standalone 主模式 + Milvus Lite + 跨平台本地兜底。"""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

from src.config import RAGConfig
from src.models import Chunk


def _truncate_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _probe_tcp(uri: str, timeout: float = 1.2) -> bool:
    """毫秒级探活远程/Docker Milvus 端口，避免未启动容器时 gRPC 长时间阻塞。"""
    if not uri.startswith(("http://", "https://")):
        return False
    parsed = urlparse(uri)
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if parsed.scheme == "https" else 19530)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


class _LocalNumpyVectorBackend:
    """跨平台本地持久化向量引擎（仅在 Standalone 与 Milvus Lite 均不可用时启用）。"""

    def __init__(self, index_dir: Path, collection_name: str) -> None:
        self.vec_path = index_dir / f"{collection_name}_vectors.npz"
        self.meta_path = index_dir / f"{collection_name}_records.json"

    def rebuild(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        arr = np.asarray(vectors, dtype=np.float32)
        np.savez_compressed(self.vec_path, vectors=arr)
        records = [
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
        self.meta_path.write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def search(self, query_vector: list[float], top_k: int = 15) -> list[dict[str, Any]]:
        if not (self.vec_path.exists() and self.meta_path.exists()):
            return []
        arr = np.load(self.vec_path)["vectors"]
        records = json.loads(self.meta_path.read_text(encoding="utf-8"))
        q = np.asarray(query_vector, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm
        if arr.shape[1] != q.shape[0]:
            raise ValueError(f"向量维度不匹配: index={arr.shape[1]}, query={q.shape[0]}")
        scores = arr @ q
        top_indices = np.argsort(-scores)[:top_k]
        results: list[dict[str, Any]] = []
        for idx in top_indices:
            rec = dict(records[int(idx)])
            rec["score"] = float(scores[int(idx)])
            results.append(rec)
        return results

    def count(self) -> int:
        if not self.meta_path.exists():
            return 0
        return len(json.loads(self.meta_path.read_text(encoding="utf-8")))


class MilvusVectorStore:
    """支持三级高可用连接的 Milvus 向量库封装。"""

    def __init__(self, config: RAGConfig) -> None:
        self.config = config
        self.config.ensure_dirs()
        self._client: Any = None
        self._local_backend: _LocalNumpyVectorBackend | None = None
        self._backend_label: str = ""
        self._connect()

    @property
    def backend_label(self) -> str:
        return self._backend_label

    def _connect(self) -> None:
        # Level 1: 优先连接 Docker Milvus Standalone / 远程 Milvus URI
        if _probe_tcp(self.config.milvus_uri):
            try:
                from pymilvus import MilvusClient

                kwargs: dict[str, Any] = {"uri": self.config.milvus_uri}
                if self.config.milvus_token:
                    kwargs["token"] = self.config.milvus_token
                client = MilvusClient(**kwargs)
                client.list_collections()
                self._client = client
                self._backend_label = f"🟢 Milvus Standalone ({self.config.milvus_uri})"
                return
            except Exception:
                pass

        # Level 2: 平滑回退至 Milvus Lite 本地嵌入式单文件库
        try:
            from pymilvus import MilvusClient

            self.config.milvus_lite_path.parent.mkdir(parents=True, exist_ok=True)
            client = MilvusClient(uri=str(self.config.milvus_lite_path))
            client.list_collections()
            self._client = client
            self._backend_label = f"🟡 Milvus Lite ({self.config.milvus_lite_path.name})"
            return
        except Exception:
            pass

        # Level 3: 跨平台本地持久向量引擎兜底（如 Windows 无 milvus-lite 扩展）
        self._local_backend = _LocalNumpyVectorBackend(
            self.config.index_dir, self.config.milvus_collection
        )
        self._backend_label = "🔵 Local Vector Fallback (Numpy)"

    def get_index_meta(self) -> dict[str, Any]:
        if not self.config.index_meta_path.exists():
            return {}
        try:
            return json.loads(self.config.index_meta_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def save_index_meta(self, meta: dict[str, Any]) -> None:
        self.config.index_meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def has_index(self) -> bool:
        if self._local_backend is not None:
            return self._local_backend.count() > 0
        try:
            return bool(self._client.has_collection(self.config.milvus_collection))
        except Exception:
            return False

    def rebuild(
        self,
        chunks: list[Chunk],
        vectors: list[list[float]],
        dim: int,
        embedding_backend: str,
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks 与 vectors 数量不一致")

        if self._local_backend is not None:
            self._local_backend.rebuild(chunks, vectors)
        else:
            from pymilvus import DataType

            col_name = self.config.milvus_collection
            if self._client.has_collection(col_name):
                self._client.drop_collection(col_name)

            schema = self._client.create_schema(auto_id=False, enable_dynamic_field=True)
            schema.add_field(
                field_name="chunk_id",
                datatype=DataType.VARCHAR,
                is_primary=True,
                max_length=64,
            )
            schema.add_field(
                field_name="vector",
                datatype=DataType.FLOAT_VECTOR,
                dim=dim,
            )
            schema.add_field(field_name="page_num", datatype=DataType.INT64)
            schema.add_field(
                field_name="chunk_type", datatype=DataType.VARCHAR, max_length=32
            )
            schema.add_field(
                field_name="chapter", datatype=DataType.VARCHAR, max_length=128
            )
            schema.add_field(
                field_name="page_title", datatype=DataType.VARCHAR, max_length=512
            )
            schema.add_field(
                field_name="text", datatype=DataType.VARCHAR, max_length=24000
            )

            index_params = self._client.prepare_index_params()
            index_params.add_index(
                field_name="vector",
                index_type="AUTOINDEX",
                metric_type="COSINE",
            )

            self._client.create_collection(
                collection_name=col_name,
                schema=schema,
                index_params=index_params,
            )

            rows = [
                {
                    "chunk_id": _truncate_utf8(c.chunk_id, 60),
                    "vector": vec,
                    "page_num": int(c.page_num),
                    "chunk_type": c.chunk_type,
                    "chapter": _truncate_utf8(c.chapter, 120),
                    "page_title": _truncate_utf8(c.page_title, 480),
                    "text": _truncate_utf8(c.contextual_text, 23500),
                }
                for c, vec in zip(chunks, vectors)
            ]
            # 分批写入提升大块稳定性
            batch_size = 50
            for i in range(0, len(rows), batch_size):
                self._client.insert(collection_name=col_name, data=rows[i : i + batch_size])

            # 显式 flush / load 确保立即检索可见
            try:
                self._client.flush(collection_name=col_name)
            except Exception:
                pass
            try:
                self._client.load_collection(collection_name=col_name)
            except Exception:
                pass

        self.save_index_meta(
            {
                "milvus_backend": self._backend_label,
                "embedding_backend": embedding_backend,
                "dim": dim,
                "chunk_count": len(chunks),
            }
        )

    def search(self, query_vector: list[float], top_k: int = 15) -> list[dict[str, Any]]:
        if self._local_backend is not None:
            return self._local_backend.search(query_vector, top_k=top_k)

        col_name = self.config.milvus_collection
        if not self._client.has_collection(col_name):
            return []

        res = self._client.search(
            collection_name=col_name,
            data=[query_vector],
            limit=top_k,
            output_fields=[
                "chunk_id",
                "page_num",
                "chunk_type",
                "chapter",
                "page_title",
                "text",
            ],
            search_params={"metric_type": "COSINE"},
        )
        hits: list[dict[str, Any]] = []
        if not res:
            return hits
        for item in res[0]:
            entity = item.get("entity", item)
            hits.append(
                {
                    "chunk_id": entity.get("chunk_id") or item.get("id"),
                    "page_num": int(entity.get("page_num", 0)),
                    "chunk_type": entity.get("chunk_type", ""),
                    "chapter": entity.get("chapter", ""),
                    "page_title": entity.get("page_title", ""),
                    "text": entity.get("text", ""),
                    "score": float(item.get("distance", item.get("score", 0.0))),
                }
            )
        return hits
