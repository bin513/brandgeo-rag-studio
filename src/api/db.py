"""基于 aiosqlite WAL 模式的轻量级高并发状态库与审计日志管理器。"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_workspace_row(row: aiosqlite.Row) -> dict[str, Any]:
    data = dict(row)
    raw_meta = data.pop("meta_json", "{}")
    try:
        meta = json.loads(raw_meta) if raw_meta else {}
    except Exception:
        meta = {}
    data["meta"] = meta
    return data


class SQLiteManager:
    """单写入锁 + WAL + 显式 BEGIN IMMEDIATE 事务管理的异步 SQLite 状态库。"""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self._conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("SQLiteManager 尚未初始化，请先调用 init_db()")
        return self._conn

    async def init_db(self) -> None:
        if self._conn is not None:
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(
            self.db_path, timeout=5.0, isolation_level=None
        )
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL;")
        await conn.execute("PRAGMA busy_timeout=5000;")
        await conn.execute("PRAGMA synchronous=NORMAL;")
        await conn.execute("PRAGMA foreign_keys=ON;")
        self._conn = conn

        async with self._write_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS api_keys (
                        key_id TEXT PRIMARY KEY,
                        tenant_id TEXT NOT NULL,
                        salt_hex TEXT NOT NULL,
                        key_hash_hex TEXT NOT NULL,
                        is_active INTEGER NOT NULL DEFAULT 1,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                await conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_api_keys_tenant
                    ON api_keys (tenant_id, is_active)
                    """
                )
                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS workspaces (
                        tenant_id TEXT NOT NULL,
                        workspace_id TEXT NOT NULL,
                        brand_name TEXT NOT NULL DEFAULT '',
                        brand_url TEXT NOT NULL DEFAULT '',
                        brand_email TEXT NOT NULL DEFAULT '',
                        document_title TEXT NOT NULL DEFAULT '',
                        meta_json TEXT NOT NULL DEFAULT '{}',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (tenant_id, workspace_id)
                    )
                    """
                )
                await conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_workspaces_wid
                    ON workspaces (workspace_id)
                    """
                )
                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        doc_id TEXT PRIMARY KEY,
                        tenant_id TEXT NOT NULL,
                        workspace_id TEXT NOT NULL,
                        sha256 TEXT NOT NULL,
                        original_filename TEXT NOT NULL,
                        storage_rel_path TEXT NOT NULL,
                        status TEXT NOT NULL,
                        pages_count INTEGER NOT NULL DEFAULT 0,
                        chunks_count INTEGER NOT NULL DEFAULT 0,
                        error_message TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        FOREIGN KEY (tenant_id, workspace_id)
                            REFERENCES workspaces (tenant_id, workspace_id)
                    )
                    """
                )
                await conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_documents_lookup
                    ON documents (tenant_id, workspace_id, sha256, status)
                    """
                )
                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS tasks (
                        task_id TEXT PRIMARY KEY,
                        doc_id TEXT NOT NULL,
                        tenant_id TEXT NOT NULL,
                        workspace_id TEXT NOT NULL,
                        status TEXT NOT NULL,
                        stage TEXT NOT NULL DEFAULT 'queued',
                        progress_pct INTEGER NOT NULL DEFAULT 0,
                        error_code TEXT,
                        error_message TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        FOREIGN KEY (doc_id) REFERENCES documents (doc_id)
                    )
                    """
                )
                await conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_tasks_tenant
                    ON tasks (tenant_id, workspace_id, status)
                    """
                )
                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS audit_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        request_id TEXT NOT NULL DEFAULT '',
                        tenant_id TEXT NOT NULL,
                        workspace_id TEXT NOT NULL DEFAULT '',
                        doc_id TEXT NOT NULL DEFAULT '',
                        event_type TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT '',
                        detail_json TEXT NOT NULL DEFAULT '{}',
                        latency_ms REAL NOT NULL DEFAULT 0.0,
                        parse_ms REAL NOT NULL DEFAULT 0.0,
                        retrieve_ms REAL NOT NULL DEFAULT 0.0,
                        generate_ms REAL NOT NULL DEFAULT 0.0,
                        verify_ms REAL NOT NULL DEFAULT 0.0,
                        sufficiency_level TEXT NOT NULL DEFAULT '',
                        metric_pass_rate REAL NOT NULL DEFAULT 1.0,
                        all_citations_valid INTEGER NOT NULL DEFAULT 1,
                        prompt_tokens INTEGER NOT NULL DEFAULT 0,
                        completion_tokens INTEGER NOT NULL DEFAULT 0,
                        total_tokens INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                # 已有库幂等迁移：安全补充模块 4 所需结构化指标列
                async with conn.execute("PRAGMA table_info(audit_events)") as cur:
                    existing_cols = {str(r["name"]) for r in await cur.fetchall()}
                migrations = (
                    ("parse_ms", "REAL DEFAULT 0"),
                    ("retrieve_ms", "REAL DEFAULT 0"),
                    ("generate_ms", "REAL DEFAULT 0"),
                    ("verify_ms", "REAL DEFAULT 0"),
                    ("sufficiency_level", "TEXT DEFAULT ''"),
                    ("metric_pass_rate", "REAL DEFAULT 1.0"),
                    ("all_citations_valid", "INTEGER DEFAULT 1"),
                )
                for col_name, col_def in migrations:
                    if col_name not in existing_cols:
                        await conn.execute(
                            f"ALTER TABLE audit_events ADD COLUMN {col_name} {col_def}"
                        )
                await conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_audit_tenant_created
                    ON audit_events (tenant_id, created_at)
                    """
                )
                await conn.execute("COMMIT")
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def ping(self) -> bool:
        if self._conn is None:
            return False
        try:
            async with self._conn.execute("SELECT 1") as cur:
                row = await cur.fetchone()
                return row is not None
        except Exception:
            return False

    async def recover_zombie_tasks(self) -> int:
        """启动时清理上次进程异常退出遗留的 PENDING/PROCESSING 僵尸任务与文档。"""
        conn = self._require_conn()
        now = _utc_now_iso()
        async with self._write_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                cur_tasks = await conn.execute(
                    """
                    UPDATE tasks
                    SET status = 'FAILED',
                        stage = 'interrupted',
                        error_code = 'WORKER_INTERRUPTED',
                        error_message = 'Service restarted before task completed',
                        updated_at = ?
                    WHERE status IN ('PENDING', 'PROCESSING')
                    """,
                    (now,),
                )
                await conn.execute(
                    """
                    UPDATE documents
                    SET status = 'FAILED',
                        error_message = 'Service restarted before parsing completed',
                        updated_at = ?
                    WHERE status IN ('PENDING', 'PROCESSING')
                    """,
                    (now,),
                )
                await conn.execute("COMMIT")
                return int(cur_tasks.rowcount or 0)
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def upsert_api_key(
        self, key_id: str, tenant_id: str, salt_hex: str, key_hash_hex: str
    ) -> None:
        conn = self._require_conn()
        now = _utc_now_iso()
        async with self._write_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    """
                    INSERT INTO api_keys (
                        key_id, tenant_id, salt_hex, key_hash_hex, is_active, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, 1, ?, ?)
                    ON CONFLICT(key_id) DO UPDATE SET
                        tenant_id = excluded.tenant_id,
                        salt_hex = excluded.salt_hex,
                        key_hash_hex = excluded.key_hash_hex,
                        is_active = 1,
                        updated_at = excluded.updated_at
                    """,
                    (key_id, tenant_id, salt_hex, key_hash_hex, now, now),
                )
                await conn.execute("COMMIT")
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def list_active_api_keys(self) -> list[dict[str, Any]]:
        conn = self._require_conn()
        async with conn.execute(
            """
            SELECT key_id, tenant_id, salt_hex, key_hash_hex, is_active, created_at, updated_at
            FROM api_keys
            WHERE is_active = 1
            """
        ) as cur:
            rows = await cur.fetchall()
            return [dict(r) for r in rows]

    async def ensure_default_workspace(
        self, tenant_id: str, meta: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        conn = self._require_conn()
        existing = await self.get_workspace(tenant_id, "default")
        if existing is not None:
            return existing
        meta_dict = dict(meta or {})
        now = _utc_now_iso()
        async with self._write_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    """
                    INSERT OR IGNORE INTO workspaces (
                        tenant_id, workspace_id, brand_name, brand_url, brand_email,
                        document_title, meta_json, created_at, updated_at
                    )
                    VALUES (?, 'default', ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tenant_id,
                        str(meta_dict.get("brand_name", "")),
                        str(meta_dict.get("brand_url", "")),
                        str(meta_dict.get("brand_email", "")),
                        str(meta_dict.get("document_title", "")),
                        json.dumps(meta_dict, ensure_ascii=False),
                        now,
                        now,
                    ),
                )
                await conn.execute("COMMIT")
            except Exception:
                await conn.execute("ROLLBACK")
                raise
        ws = await self.get_workspace(tenant_id, "default")
        assert ws is not None
        return ws

    async def create_workspace(
        self,
        tenant_id: str,
        workspace_id: str,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        conn = self._require_conn()
        meta_dict = dict(meta or {})
        now = _utc_now_iso()
        async with self._write_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    """
                    INSERT INTO workspaces (
                        tenant_id, workspace_id, brand_name, brand_url, brand_email,
                        document_title, meta_json, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(tenant_id, workspace_id) DO UPDATE SET
                        brand_name = excluded.brand_name,
                        brand_url = excluded.brand_url,
                        brand_email = excluded.brand_email,
                        document_title = excluded.document_title,
                        meta_json = excluded.meta_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        tenant_id,
                        workspace_id,
                        str(meta_dict.get("brand_name", "")),
                        str(meta_dict.get("brand_url", "")),
                        str(meta_dict.get("brand_email", "")),
                        str(meta_dict.get("document_title", "")),
                        json.dumps(meta_dict, ensure_ascii=False),
                        now,
                        now,
                    ),
                )
                await conn.execute("COMMIT")
            except Exception:
                await conn.execute("ROLLBACK")
                raise
        ws = await self.get_workspace(tenant_id, workspace_id)
        assert ws is not None
        return ws

    async def list_workspaces(self, tenant_id: str) -> list[dict[str, Any]]:
        conn = self._require_conn()
        async with conn.execute(
            """
            SELECT * FROM workspaces
            WHERE tenant_id = ?
            ORDER BY created_at ASC
            """,
            (tenant_id,),
        ) as cur:
            rows = await cur.fetchall()
            return [_parse_workspace_row(r) for r in rows]

    async def get_workspace(
        self, tenant_id: str, workspace_id: str
    ) -> dict[str, Any] | None:
        conn = self._require_conn()
        async with conn.execute(
            """
            SELECT * FROM workspaces
            WHERE tenant_id = ? AND workspace_id = ?
            """,
            (tenant_id, workspace_id),
        ) as cur:
            row = await cur.fetchone()
            return _parse_workspace_row(row) if row is not None else None

    async def check_workspace_access(
        self, tenant_id: str, workspace_id: str
    ) -> tuple[str, dict[str, Any] | None]:
        """校验租户对工作空间的归属权，返回 ('ok' | 'forbidden' | 'not_found', workspace)。"""
        ws = await self.get_workspace(tenant_id, workspace_id)
        if ws is not None:
            return ("ok", ws)
        if workspace_id == "default":
            return ("not_found", None)
        conn = self._require_conn()
        async with conn.execute(
            "SELECT 1 FROM workspaces WHERE workspace_id = ? LIMIT 1",
            (workspace_id,),
        ) as cur:
            other = await cur.fetchone()
            if other is not None:
                return ("forbidden", None)
        return ("not_found", None)

    async def find_completed_doc_by_sha256(
        self, tenant_id: str, workspace_id: str, sha256: str
    ) -> dict[str, Any] | None:
        conn = self._require_conn()
        async with conn.execute(
            """
            SELECT d.*,
                   (
                       SELECT t.task_id
                       FROM tasks t
                       WHERE t.doc_id = d.doc_id
                       ORDER BY t.created_at DESC
                       LIMIT 1
                   ) AS task_id
            FROM documents d
            WHERE d.tenant_id = ?
              AND d.workspace_id = ?
              AND d.sha256 = ?
              AND d.status = 'COMPLETED'
            ORDER BY d.created_at DESC
            LIMIT 1
            """,
            (tenant_id, workspace_id, sha256),
        ) as cur:
            row = await cur.fetchone()
            return dict(row) if row is not None else None

    async def create_document_and_task(
        self,
        doc_id: str,
        task_id: str,
        tenant_id: str,
        workspace_id: str,
        sha256: str,
        original_filename: str,
        storage_rel_path: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        conn = self._require_conn()
        now = _utc_now_iso()
        async with self._write_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                if workspace_id == "default":
                    await conn.execute(
                        """
                        INSERT OR IGNORE INTO workspaces (
                            tenant_id, workspace_id, brand_name, brand_url, brand_email,
                            document_title, meta_json, created_at, updated_at
                        )
                        VALUES (?, 'default', '', '', '', '', '{}', ?, ?)
                        """,
                        (tenant_id, now, now),
                    )
                await conn.execute(
                    """
                    INSERT INTO documents (
                        doc_id, tenant_id, workspace_id, sha256, original_filename,
                        storage_rel_path, status, pages_count, chunks_count,
                        error_message, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, 'PENDING', 0, 0, '', ?, ?)
                    """,
                    (
                        doc_id,
                        tenant_id,
                        workspace_id,
                        sha256,
                        original_filename,
                        storage_rel_path,
                        now,
                        now,
                    ),
                )
                await conn.execute(
                    """
                    INSERT INTO tasks (
                        task_id, doc_id, tenant_id, workspace_id, status,
                        stage, progress_pct, error_code, error_message, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, 'PENDING', 'queued', 0, NULL, NULL, ?, ?)
                    """,
                    (task_id, doc_id, tenant_id, workspace_id, now, now),
                )
                await conn.execute("COMMIT")
            except Exception:
                await conn.execute("ROLLBACK")
                raise

        doc = await self.get_document(doc_id)
        task = await self.get_task(task_id)
        assert doc is not None and task is not None
        return doc, task

    async def get_document(self, doc_id: str) -> dict[str, Any] | None:
        conn = self._require_conn()
        async with conn.execute(
            "SELECT * FROM documents WHERE doc_id = ?",
            (doc_id,),
        ) as cur:
            row = await cur.fetchone()
            return dict(row) if row is not None else None

    async def list_documents(
        self, tenant_id: str, workspace_id: str
    ) -> list[dict[str, Any]]:
        conn = self._require_conn()
        async with conn.execute(
            """
            SELECT * FROM documents
            WHERE tenant_id = ?
              AND workspace_id = ?
              AND status != 'DELETED'
            ORDER BY created_at DESC
            """,
            (tenant_id, workspace_id),
        ) as cur:
            rows = await cur.fetchall()
            return [dict(r) for r in rows]

    async def begin_delete_document(
        self, doc_id: str, tenant_id: str
    ) -> tuple[str, dict[str, Any] | None]:
        """原子校验并抢占 DELETING 状态，防止与解析任务竞态或误删处理中文档。"""
        conn = self._require_conn()
        now = _utc_now_iso()
        async with self._write_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                async with conn.execute(
                    "SELECT * FROM documents WHERE doc_id = ?",
                    (doc_id,),
                ) as cur:
                    row = await cur.fetchone()

                if row is None or row["status"] == "DELETED":
                    await conn.execute("ROLLBACK")
                    return ("not_found", None)

                doc = dict(row)
                if doc["tenant_id"] != tenant_id:
                    await conn.execute("ROLLBACK")
                    return ("forbidden", None)

                if doc["status"] in ("PENDING", "PROCESSING", "DELETING"):
                    await conn.execute("ROLLBACK")
                    return ("conflict", doc)

                await conn.execute(
                    """
                    UPDATE documents
                    SET status = 'DELETING', updated_at = ?
                    WHERE doc_id = ?
                    """,
                    (now, doc_id),
                )
                await conn.execute("COMMIT")
                doc["status"] = "DELETING"
                doc["updated_at"] = now
                return ("ok", doc)
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def finalize_delete_document(self, doc_id: str) -> None:
        conn = self._require_conn()
        now = _utc_now_iso()
        async with self._write_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    """
                    UPDATE documents
                    SET status = 'DELETED', updated_at = ?
                    WHERE doc_id = ?
                    """,
                    (now, doc_id),
                )
                await conn.execute("COMMIT")
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def is_document_aborting(self, doc_id: str) -> bool:
        conn = self._require_conn()
        async with conn.execute(
            "SELECT status FROM documents WHERE doc_id = ?",
            (doc_id,),
        ) as cur:
            row = await cur.fetchone()
            if row is None:
                return True
            return row["status"] in ("DELETING", "DELETED")

    async def mark_document_completed(
        self, doc_id: str, pages_count: int, chunks_count: int
    ) -> None:
        conn = self._require_conn()
        now = _utc_now_iso()
        async with self._write_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    """
                    UPDATE documents
                    SET status = 'COMPLETED',
                        pages_count = ?,
                        chunks_count = ?,
                        error_message = '',
                        updated_at = ?
                    WHERE doc_id = ?
                      AND status NOT IN ('DELETING', 'DELETED')
                    """,
                    (pages_count, chunks_count, now, doc_id),
                )
                await conn.execute("COMMIT")
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def mark_document_failed(self, doc_id: str, error_message: str) -> None:
        conn = self._require_conn()
        now = _utc_now_iso()
        async with self._write_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    """
                    UPDATE documents
                    SET status = 'FAILED',
                        error_message = ?,
                        updated_at = ?
                    WHERE doc_id = ?
                      AND status NOT IN ('DELETING', 'DELETED')
                    """,
                    (error_message[:1000], now, doc_id),
                )
                await conn.execute("COMMIT")
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def get_task(self, task_id: str) -> dict[str, Any] | None:
        conn = self._require_conn()
        async with conn.execute(
            "SELECT * FROM tasks WHERE task_id = ?",
            (task_id,),
        ) as cur:
            row = await cur.fetchone()
            return dict(row) if row is not None else None

    async def update_task_progress(
        self,
        task_id: str,
        *,
        status: str,
        stage: str,
        progress_pct: int,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> None:
        conn = self._require_conn()
        now = _utc_now_iso()
        clamped_pct = max(0, min(100, int(progress_pct)))
        async with self._write_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    """
                    UPDATE tasks
                    SET status = ?,
                        stage = ?,
                        progress_pct = ?,
                        error_code = ?,
                        error_message = ?,
                        updated_at = ?
                    WHERE task_id = ?
                    """,
                    (
                        status,
                        stage,
                        clamped_pct,
                        error_code,
                        error_message[:1000] if error_message else None,
                        now,
                        task_id,
                    ),
                )
                if status == "PROCESSING":
                    await conn.execute(
                        """
                        UPDATE documents
                        SET status = 'PROCESSING', updated_at = ?
                        WHERE doc_id = (SELECT doc_id FROM tasks WHERE task_id = ?)
                          AND status = 'PENDING'
                        """,
                        (now, task_id),
                    )
                await conn.execute("COMMIT")
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def mark_task_timeout(
        self,
        task_id: str,
        doc_id: str,
        error_code: str = "TASK_TIMEOUT",
        error_message: str = "Document processing timed out",
    ) -> None:
        """队列执行超时时原子将任务与对应文档标记为 FAILED。"""
        conn = self._require_conn()
        now = _utc_now_iso()
        msg = error_message[:1000]
        async with self._write_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    """
                    UPDATE tasks
                    SET status = 'FAILED',
                        stage = 'timeout',
                        progress_pct = 100,
                        error_code = ?,
                        error_message = ?,
                        updated_at = ?
                    WHERE task_id = ?
                      AND status IN ('PENDING', 'PROCESSING')
                    """,
                    (error_code, msg, now, task_id),
                )
                await conn.execute(
                    """
                    UPDATE documents
                    SET status = 'FAILED',
                        error_message = ?,
                        updated_at = ?
                    WHERE doc_id = ?
                      AND status IN ('PENDING', 'PROCESSING')
                    """,
                    (msg, now, doc_id),
                )
                await conn.execute("COMMIT")
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def insert_audit_log(
        self,
        *,
        tenant_id: str,
        event_type: str,
        request_id: str = "",
        workspace_id: str = "",
        doc_id: str = "",
        status: str = "",
        detail: dict[str, Any] | None = None,
        latency_ms: float = 0.0,
        parse_ms: float = 0.0,
        retrieve_ms: float = 0.0,
        generate_ms: float = 0.0,
        verify_ms: float = 0.0,
        sufficiency_level: str = "",
        metric_pass_rate: float = 1.0,
        all_citations_valid: bool | int = 1,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
    ) -> int:
        conn = self._require_conn()
        now = _utc_now_iso()
        detail_json = json.dumps(detail or {}, ensure_ascii=False)
        async with self._write_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                cur = await conn.execute(
                    """
                    INSERT INTO audit_events (
                        request_id, tenant_id, workspace_id, doc_id, event_type,
                        status, detail_json, latency_ms, parse_ms, retrieve_ms,
                        generate_ms, verify_ms, sufficiency_level, metric_pass_rate,
                        all_citations_valid, prompt_tokens, completion_tokens,
                        total_tokens, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        request_id,
                        tenant_id,
                        workspace_id,
                        doc_id,
                        event_type,
                        status,
                        detail_json,
                        float(latency_ms),
                        float(parse_ms),
                        float(retrieve_ms),
                        float(generate_ms),
                        float(verify_ms),
                        str(sufficiency_level),
                        float(metric_pass_rate),
                        1 if bool(all_citations_valid) else 0,
                        int(prompt_tokens),
                        int(completion_tokens),
                        int(total_tokens),
                        now,
                    ),
                )
                await conn.execute("COMMIT")
                return int(cur.lastrowid or 0)
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def get_tenant_metrics(self, tenant_id: str) -> dict[str, Any]:
        conn = self._require_conn()

        doc_counts: dict[str, int] = {}
        async with conn.execute(
            """
            SELECT status, COUNT(*) AS cnt
            FROM documents
            WHERE tenant_id = ? AND status != 'DELETED'
            GROUP BY status
            """,
            (tenant_id,),
        ) as cur:
            for r in await cur.fetchall():
                doc_counts[str(r["status"])] = int(r["cnt"])

        task_counts: dict[str, int] = {}
        async with conn.execute(
            """
            SELECT status, COUNT(*) AS cnt
            FROM tasks
            WHERE tenant_id = ?
            GROUP BY status
            """,
            (tenant_id,),
        ) as cur:
            for r in await cur.fetchall():
                task_counts[str(r["status"])] = int(r["cnt"])

        suff_counts: dict[str, int] = {}
        async with conn.execute(
            """
            SELECT sufficiency_level, COUNT(*) AS cnt
            FROM audit_events
            WHERE tenant_id = ?
              AND event_type IN ('generate', 'generate_stream')
              AND sufficiency_level != ''
            GROUP BY sufficiency_level
            """,
            (tenant_id,),
        ) as cur:
            for r in await cur.fetchall():
                suff_counts[str(r["sufficiency_level"])] = int(r["cnt"])

        async with conn.execute(
            """
            SELECT
                COUNT(*) AS total_generations,
                COALESCE(AVG(metric_pass_rate), 0.0) AS avg_metric_pass_rate,
                COALESCE(AVG(CAST(all_citations_valid AS REAL)), 0.0) AS citation_valid_rate,
                COALESCE(AVG(retrieve_ms), 0.0) AS avg_retrieve_ms,
                COALESCE(AVG(generate_ms), 0.0) AS avg_generate_ms,
                COALESCE(AVG(verify_ms), 0.0) AS avg_verify_ms,
                COALESCE(AVG(latency_ms), 0.0) AS avg_total_ms
            FROM audit_events
            WHERE tenant_id = ?
              AND event_type IN ('generate', 'generate_stream')
            """,
            (tenant_id,),
        ) as cur:
            gen_agg = await cur.fetchone()

        async with conn.execute(
            """
            SELECT
                COUNT(*) AS parse_count,
                COALESCE(AVG(parse_ms), 0.0) AS avg_parse_ms
            FROM audit_events
            WHERE tenant_id = ?
              AND event_type = 'document_parse'
            """,
            (tenant_id,),
        ) as cur:
            parse_agg = await cur.fetchone()

        async with conn.execute(
            """
            SELECT
                COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                COALESCE(SUM(total_tokens), 0) AS total_tokens
            FROM audit_events
            WHERE tenant_id = ?
            """,
            (tenant_id,),
        ) as cur:
            tok_agg = await cur.fetchone()

        total_generations = int(gen_agg["total_generations"]) if gen_agg else 0
        parse_count = int(parse_agg["parse_count"]) if parse_agg else 0

        return {
            "tenant_id": tenant_id,
            "documents": {
                "total": sum(doc_counts.values()),
                "completed": doc_counts.get("COMPLETED", 0),
                "processing": doc_counts.get("PROCESSING", 0),
                "failed": doc_counts.get("FAILED", 0),
                "by_status": doc_counts,
            },
            "tasks": {
                "pending": task_counts.get("PENDING", 0),
                "processing": task_counts.get("PROCESSING", 0),
                "completed": task_counts.get("COMPLETED", 0),
                "failed": task_counts.get("FAILED", 0),
                "by_status": task_counts,
            },
            "sufficiency_distribution": {
                "SUFFICIENT": suff_counts.get("SUFFICIENT", 0),
                "PARTIAL": suff_counts.get("PARTIAL", 0),
                "INSUFFICIENT": suff_counts.get("INSUFFICIENT", 0),
            },
            "verification": {
                "total_generations": total_generations,
                "avg_metric_pass_rate": round(float(gen_agg["avg_metric_pass_rate"]), 4)
                if gen_agg and total_generations > 0
                else 0.0,
                "citation_valid_rate": round(float(gen_agg["citation_valid_rate"]), 4)
                if gen_agg and total_generations > 0
                else 0.0,
            },
            "latency_ms": {
                "avg_parse_ms": round(float(parse_agg["avg_parse_ms"]), 2)
                if parse_agg and parse_count > 0
                else 0.0,
                "avg_retrieve_ms": round(float(gen_agg["avg_retrieve_ms"]), 2)
                if gen_agg and total_generations > 0
                else 0.0,
                "avg_generate_ms": round(float(gen_agg["avg_generate_ms"]), 2)
                if gen_agg and total_generations > 0
                else 0.0,
                "avg_verify_ms": round(float(gen_agg["avg_verify_ms"]), 2)
                if gen_agg and total_generations > 0
                else 0.0,
                "avg_total_ms": round(float(gen_agg["avg_total_ms"]), 2)
                if gen_agg and total_generations > 0
                else 0.0,
            },
            "tokens": {
                "prompt_tokens": int(tok_agg["prompt_tokens"]) if tok_agg else 0,
                "completion_tokens": int(tok_agg["completion_tokens"]) if tok_agg else 0,
                "total_tokens": int(tok_agg["total_tokens"]) if tok_agg else 0,
            },
        }
