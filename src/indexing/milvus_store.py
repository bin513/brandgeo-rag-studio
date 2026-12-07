"""Milvus 向量存储层：Docker Milvus Standalone 主模式 + Milvus Lite + 跨平台本地兜底。"""

from __future__ import annotations

import json
import os
import socket
import tempfile
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

from src.config import RAGConfig, validate_safe_id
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


def build_safe_tenant_filter(
    tenant_id: str,
    workspace_id: str | None = None,
    doc_id: str | None = None,
) -> str:
    """构造经过白名单正则校验的 Milvus 多租户标量过滤表达式。"""
    tid = validate_safe_id(tenant_id, "tenant_id")
    clauses = [f'tenant_id == "{tid}"']
    if workspace_id is not None:
        wid = validate_safe_id(workspace_id, "workspace_id")
        clauses.append(f'workspace_id == "{wid}"')
    if doc_id is not None:
        did = validate_safe_id(doc_id, "doc_id")
        clauses.append(f'doc_id == "{did}"')
    return " and ".join(clauses)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = tf.name
            json.dump(payload, tf, ensure_ascii=False, indent=2)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _atomic_write_npz(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp.npz",
            delete=False,
        ) as tf:
            tmp_path = tf.name
            np.savez_compressed(tf, vectors=arr)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


class _LocalNumpyVectorBackend:
    """跨平台本地持久化向量引擎（仅在 Standalone 与 Milvus Lite 均不可用时启用）。"""

    def __init__(self, index_dir: Path, collection_name: str) -> None:
        self.index_dir = index_dir
        self.collection_name = collection_name
        self.vec_path = index_dir / f"{collection_name}_vectors.npz"
        self.meta_path = index_dir / f"{collection_name}_records.json"
        self._lock = threading.RLock()

    def _v2_paths(self, col_name: str) -> tuple[Path, Path]:
        return (
            self.index_dir / f"{col_name}_vectors.npz",
            self.index_dir / f"{col_name}_records.json",
        )

    def rebuild(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        with self._lock:
            arr = np.asarray(vectors, dtype=np.float32)
            _atomic_write_npz(self.vec_path, arr)
            records = [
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
            _atomic_write_json(self.meta_path, records)

    def search(self, query_vector: list[float], top_k: int = 15) -> list[dict[str, Any]]:
        with self._lock:
            if not (self.vec_path.exists() and self.meta_path.exists()):
                return []
            arr = np.load(self.vec_path)["vectors"]
            records = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if len(records) == 0 or arr.size == 0:
                return []
            q = np.asarray(query_vector, dtype=np.float32)
            q_norm = np.linalg.norm(q)
            if q_norm > 0:
                q = q / q_norm
            if arr.shape[1] != q.shape[0]:
                raise ValueError(
                    f"向量维度不匹配: index={arr.shape[1]}, query={q.shape[0]}"
                )
            scores = arr @ q
            top_indices = np.argsort(-scores)[:top_k]
            results: list[dict[str, Any]] = []
            for idx in top_indices:
                rec = dict(records[int(idx)])
                rec["score"] = float(scores[int(idx)])
                results.append(rec)
            return results

    def count(self) -> int:
        with self._lock:
            if not self.meta_path.exists():
                return 0
            return len(json.loads(self.meta_path.read_text(encoding="utf-8")))

    def upsert_v2(
        self,
        col_name: str,
        tenant_id: str,
        workspace_id: str,
        doc_id: str,
        chunks: list[Chunk],
        vectors: list[list[float]],
    ) -> int:
        with self._lock:
            vec_path, meta_path = self._v2_paths(col_name)
            existing_records: list[dict[str, Any]] = []
            existing_vecs: np.ndarray | None = None
            if vec_path.exists() and meta_path.exists():
                existing_records = json.loads(meta_path.read_text(encoding="utf-8"))
                loaded = np.load(vec_path)["vectors"]
                if len(existing_records) > 0 and loaded.size > 0:
                    existing_vecs = loaded

            keep_indices = [
                i
                for i, rec in enumerate(existing_records)
                if not (
                    rec.get("tenant_id") == tenant_id
                    and rec.get("workspace_id") == workspace_id
                    and rec.get("doc_id") == doc_id
                )
            ]
            kept_records = [existing_records[i] for i in keep_indices]
            kept_vecs = (
                existing_vecs[keep_indices]
                if existing_vecs is not None and keep_indices
                else None
            )

            new_records = [
                {
                    "pk": _truncate_utf8(
                        f"{tenant_id}:{workspace_id}:{doc_id}:{c.chunk_id}", 190
                    ),
                    "tenant_id": tenant_id,
                    "workspace_id": workspace_id,
                    "doc_id": doc_id,
                    "chunk_id": c.chunk_id,
                    "page_num": int(c.page_num),
                    "chunk_type": c.chunk_type,
                    "chapter": c.chapter,
                    "page_title": c.page_title,
                    "text": c.contextual_text,
                }
                for c in chunks
            ]

            merged_records = kept_records + new_records
            new_arr = np.asarray(vectors, dtype=np.float32) if vectors else None
            if kept_vecs is not None and new_arr is not None:
                merged_arr = np.vstack([kept_vecs, new_arr])
            elif kept_vecs is not None:
                merged_arr = kept_vecs
            elif new_arr is not None:
                merged_arr = new_arr
            else:
                merged_arr = np.empty((0, 0), dtype=np.float32)

            _atomic_write_npz(vec_path, merged_arr)
            _atomic_write_json(meta_path, merged_records)
            return len(new_records)

    def delete_v2(
        self,
        base_collection_name: str,
        tenant_id: str,
        workspace_id: str,
        doc_id: str,
    ) -> int:
        with self._lock:
            if not self.index_dir.exists():
                return 0
            prefix = f"{base_collection_name}_v2_"
            total_deleted = 0
            for meta_path in self.index_dir.glob(f"{prefix}*_records.json"):
                col_name = meta_path.name[: -len("_records.json")]
                vec_path, _ = self._v2_paths(col_name)
                try:
                    records = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not records:
                    continue
                keep_indices = [
                    i
                    for i, rec in enumerate(records)
                    if not (
                        rec.get("tenant_id") == tenant_id
                        and rec.get("workspace_id") == workspace_id
                        and rec.get("doc_id") == doc_id
                    )
                ]
                removed = len(records) - len(keep_indices)
                if removed <= 0:
                    continue
                total_deleted += removed
                kept_records = [records[i] for i in keep_indices]
                if vec_path.exists():
                    loaded = np.load(vec_path)["vectors"]
                    if keep_indices and loaded.size > 0:
                        kept_vecs = loaded[keep_indices]
                    else:
                        kept_vecs = np.empty((0, 0), dtype=np.float32)
                    _atomic_write_npz(vec_path, kept_vecs)
                _atomic_write_json(meta_path, kept_records)
            return total_deleted

    def search_v2(
        self,
        col_name: str,
        query_vector: list[float],
        tenant_id: str,
        workspace_id: str,
        top_k: int = 15,
        doc_id: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            vec_path, meta_path = self._v2_paths(col_name)
            if not (vec_path.exists() and meta_path.exists()):
                return []
            records = json.loads(meta_path.read_text(encoding="utf-8"))
            if not records:
                return []
            arr = np.load(vec_path)["vectors"]
            if arr.size == 0:
                return []

            matched_indices = [
                i
                for i, rec in enumerate(records)
                if rec.get("tenant_id") == tenant_id
                and rec.get("workspace_id") == workspace_id
                and (doc_id is None or rec.get("doc_id") == doc_id)
            ]
            if not matched_indices:
                return []

            q = np.asarray(query_vector, dtype=np.float32)
            q_norm = np.linalg.norm(q)
            if q_norm > 0:
                q = q / q_norm
            if arr.shape[1] != q.shape[0]:
                raise ValueError(
                    f"向量维度不匹配: index={arr.shape[1]}, query={q.shape[0]}"
                )

            sub_arr = arr[matched_indices]
            row_norms = np.linalg.norm(sub_arr, axis=1, keepdims=True)
            safe_norms = np.where(row_norms > 0, row_norms, 1.0)
            norm_arr = sub_arr / safe_norms
            scores = norm_arr @ q
            order = np.argsort(-scores)[:top_k]

            results: list[dict[str, Any]] = []
            for pos in order:
                orig_idx = matched_indices[int(pos)]
                rec = dict(records[orig_idx])
                rec["score"] = float(scores[int(pos)])
                results.append(rec)
            return results


class MilvusVectorStore:
    """支持三级高可用连接与两级硬隔离的多租户 Milvus 向量库封装。"""

    def __init__(self, config: RAGConfig) -> None:
        self.config = config
        self.config.ensure_dirs()
        self._lock = threading.RLock()
        self._client: Any = None
        self._local_backend: _LocalNumpyVectorBackend | None = None
        self._backend_label: str = ""
        self._connect()

    @property
    def backend_label(self) -> str:
        return self._backend_label

    def v2_collection_name(self, dim: int) -> str:
        """返回按向量维度隔离的 v2 多租户集合名称。"""
        return f"{self.config.milvus_collection}_v2_{dim}d"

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

        # Level 3: 跨平台本地持久向量引擎兜底（如 Windows 无 milvus-lite 扩展或受限环境）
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
        _atomic_write_json(self.config.index_meta_path, meta)

    def has_index(self) -> bool:
        with self._lock:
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
        """保留单租户兼容全量重建方法（供 BrandRAGPipeline 与既有测试使用）。"""
        if len(chunks) != len(vectors):
            raise ValueError("chunks 与 vectors 数量不一致")

        with self._lock:
            if self._local_backend is not None:
                self._local_backend.rebuild(chunks, vectors)
            else:
                from pymilvus import DataType

                col_name = self.config.milvus_collection
                if self._client.has_collection(col_name):
                    self._client.drop_collection(col_name)

                schema = self._client.create_schema(
                    auto_id=False, enable_dynamic_field=True
                )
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
                batch_size = 50
                for i in range(0, len(rows), batch_size):
                    self._client.insert(
                        collection_name=col_name, data=rows[i : i + batch_size]
                    )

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
        """保留单租户兼容向量检索方法（供 BrandRAGPipeline 与既有测试使用）。"""
        with self._lock:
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

    def _ensure_v2_collection(self, dim: int) -> str:
        col_name = self.v2_collection_name(dim)
        if self._client.has_collection(col_name):
            return col_name

        from pymilvus import DataType

        schema = self._client.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field(
            field_name="pk",
            datatype=DataType.VARCHAR,
            is_primary=True,
            max_length=192,
        )
        schema.add_field(
            field_name="tenant_id",
            datatype=DataType.VARCHAR,
            max_length=64,
        )
        schema.add_field(
            field_name="workspace_id",
            datatype=DataType.VARCHAR,
            max_length=64,
        )
        schema.add_field(
            field_name="doc_id",
            datatype=DataType.VARCHAR,
            max_length=64,
        )
        schema.add_field(
            field_name="chunk_id",
            datatype=DataType.VARCHAR,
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

        # Standalone 上为标量隔离字段建 INVERTED 索引；Milvus Lite 不支持时平滑降级
        for scalar_field in ("tenant_id", "workspace_id"):
            try:
                scalar_idx = self._client.prepare_index_params()
                scalar_idx.add_index(
                    field_name=scalar_field,
                    index_type="INVERTED",
                )
                self._client.create_index(
                    collection_name=col_name,
                    index_params=scalar_idx,
                )
            except Exception:
                pass

        try:
            self._client.load_collection(collection_name=col_name)
        except Exception:
            pass
        return col_name

    def _delete_from_v2_collection(self, col_name: str, filter_expr: str) -> int:
        if not self._client.has_collection(col_name):
            return 0
        res = self._client.delete(collection_name=col_name, filter=filter_expr)
        try:
            self._client.flush(collection_name=col_name)
        except Exception:
            pass
        if isinstance(res, dict):
            return int(res.get("delete_count", 0) or 0)
        if isinstance(res, int):
            return res
        return 0

    def upsert_document_chunks(
        self,
        tenant_id: str,
        workspace_id: str,
        doc_id: str,
        chunks: list[Chunk],
        vectors: list[list[float]],
        dim: int,
        embedding_backend: str,
    ) -> int:
        """按 (tenant_id, workspace_id, doc_id) 增量更新切片，严禁 drop_collection。"""
        if len(chunks) != len(vectors):
            raise ValueError("chunks 与 vectors 数量不一致")

        tid = validate_safe_id(tenant_id, "tenant_id")
        wid = validate_safe_id(workspace_id, "workspace_id")
        did = validate_safe_id(doc_id, "doc_id")
        filter_expr = build_safe_tenant_filter(tid, wid, did)

        with self._lock:
            if self._local_backend is not None:
                self._local_backend.delete_v2(
                    self.config.milvus_collection, tid, wid, did
                )
                if not chunks:
                    return 0
                col_name = self.v2_collection_name(dim)
                return self._local_backend.upsert_v2(
                    col_name, tid, wid, did, chunks, vectors
                )

            v2_prefix = f"{self.config.milvus_collection}_v2_"
            try:
                existing_cols = self._client.list_collections()
            except Exception:
                existing_cols = []
            for existing_col in existing_cols:
                if existing_col.startswith(v2_prefix):
                    self._delete_from_v2_collection(existing_col, filter_expr)

            if not chunks:
                return 0

            col_name = self._ensure_v2_collection(dim)
            rows = [
                {
                    "pk": _truncate_utf8(f"{tid}:{wid}:{did}:{c.chunk_id}", 190),
                    "tenant_id": tid,
                    "workspace_id": wid,
                    "doc_id": did,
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
            batch_size = 50
            for i in range(0, len(rows), batch_size):
                self._client.insert(
                    collection_name=col_name, data=rows[i : i + batch_size]
                )

            try:
                self._client.flush(collection_name=col_name)
            except Exception:
                pass
            try:
                self._client.load_collection(collection_name=col_name)
            except Exception:
                pass
            return len(rows)

    def search_scoped(
        self,
        query_vector: list[float],
        tenant_id: str,
        workspace_id: str,
        top_k: int = 15,
        doc_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """在强制租户/工作空间（及可选文档）标量过滤下执行向量召回。"""
        if not query_vector:
            return []

        tid = validate_safe_id(tenant_id, "tenant_id")
        wid = validate_safe_id(workspace_id, "workspace_id")
        did = validate_safe_id(doc_id, "doc_id") if doc_id is not None else None
        filter_expr = build_safe_tenant_filter(tid, wid, did)
        col_name = self.v2_collection_name(len(query_vector))

        with self._lock:
            if self._local_backend is not None:
                return self._local_backend.search_v2(
                    col_name,
                    query_vector,
                    tid,
                    wid,
                    top_k=top_k,
                    doc_id=did,
                )

            if not self._client.has_collection(col_name):
                return []

            try:
                self._client.load_collection(collection_name=col_name)
            except Exception:
                pass

            res = self._client.search(
                collection_name=col_name,
                data=[query_vector],
                filter=filter_expr,
                limit=top_k,
                output_fields=[
                    "tenant_id",
                    "workspace_id",
                    "doc_id",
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
                        "tenant_id": entity.get("tenant_id", tid),
                        "workspace_id": entity.get("workspace_id", wid),
                        "doc_id": entity.get("doc_id", "default"),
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

    def delete_document_chunks(
        self, tenant_id: str, workspace_id: str, doc_id: str
    ) -> int:
        """删除指定文档在所有 v2 维度集合中的向量切片，空库或不存在时静默返回 0。"""
        filter_expr = build_safe_tenant_filter(tenant_id, workspace_id, doc_id)
        with self._lock:
            if self._local_backend is not None:
                return self._local_backend.delete_v2(
                    self.config.milvus_collection,
                    validate_safe_id(tenant_id, "tenant_id"),
                    validate_safe_id(workspace_id, "workspace_id"),
                    validate_safe_id(doc_id, "doc_id"),
                )

            v2_prefix = f"{self.config.milvus_collection}_v2_"
            try:
                cols = self._client.list_collections()
            except Exception:
                return 0

            total_deleted = 0
            for col_name in cols:
                if col_name.startswith(v2_prefix):
                    total_deleted += self._delete_from_v2_collection(
                        col_name, filter_expr
                    )
            return total_deleted

    def probe_health(self) -> dict[str, Any]:
        """探活当前 Milvus 后端健康状态（用于 /readyz）。"""
        with self._lock:
            if self._local_backend is not None:
                return {
                    "healthy": True,
                    "backend": self._backend_label,
                    "mode": "local_numpy",
                }
            try:
                cols = self._client.list_collections()
                return {
                    "healthy": True,
                    "backend": self._backend_label,
                    "collections": len(cols),
                }
            except Exception as exc:
                return {
                    "healthy": False,
                    "backend": self._backend_label,
                    "error": str(exc),
                }
