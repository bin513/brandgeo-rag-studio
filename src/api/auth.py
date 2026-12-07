"""租户 API Key 鉴权与内存缓存解析器（支持 HMAC-SHA256 加盐校验与中间件前置识别）。"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import threading
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from src.api.logging_utils import set_log_context

SAFE_TENANT_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
api_key_header_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)


@dataclass(frozen=True, slots=True)
class TenantKeyRecord:
    """单条租户密钥哈希记录。"""

    key_id: str
    tenant_id: str
    salt_hex: str
    key_hash_hex: str


def hash_api_key(raw_key: str, salt_hex: str | None = None) -> tuple[str, str]:
    """使用 16 字节随机 salt（hex）+ HMAC-SHA256 生成密钥摘要。"""
    if not raw_key:
        raise ValueError("API Key 不能为空")
    salt = salt_hex or secrets.token_hex(16)
    digest = hmac.new(
        bytes.fromhex(salt),
        raw_key.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return salt, digest


def verify_api_key_hash(raw_key: str, salt_hex: str, key_hash_hex: str) -> bool:
    """常量时间比对 HMAC-SHA256 摘要。"""
    if not raw_key or not salt_hex or not key_hash_hex:
        return False
    try:
        salt_bytes = bytes.fromhex(salt_hex)
    except ValueError:
        return False
    expected = hmac.new(
        salt_bytes,
        raw_key.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected, key_hash_hex)


def parse_tenant_api_keys(raw: str) -> list[tuple[str, str]]:
    """解析逗号分隔的 `tenant_id:bgk_xxx` 配置串。"""
    pairs: list[tuple[str, str]] = []
    if not raw or not raw.strip():
        return pairs
    for item in raw.split(","):
        entry = item.strip()
        if not entry or ":" not in entry:
            continue
        tenant_id, raw_key = entry.split(":", 1)
        tenant_id = tenant_id.strip()
        raw_key = raw_key.strip()
        if not tenant_id or not raw_key:
            continue
        if not SAFE_TENANT_RE.fullmatch(tenant_id):
            raise ValueError(f"非法租户 ID: {tenant_id!r}")
        pairs.append((tenant_id, raw_key))
    return pairs


class TenantKeyResolver:
    """同步/异步共用的租户密钥校验器与内存缓存。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: list[TenantKeyRecord] = []
        # 仅缓存已通过 HMAC 校验的 sha256(raw_key) -> tenant_id，避免保存明文 Key
        self._verified_cache: dict[str, str] = {}

    def load_records(self, rows: list[dict[str, Any]]) -> None:
        """从数据库记录全量刷新内存缓存。"""
        parsed: list[TenantKeyRecord] = []
        for row in rows:
            key_id = str(row.get("key_id", "")).strip()
            tenant_id = str(row.get("tenant_id", "")).strip()
            salt_hex = str(row.get("salt_hex", "")).strip()
            key_hash_hex = str(row.get("key_hash_hex", "")).strip()
            if key_id and tenant_id and salt_hex and key_hash_hex:
                parsed.append(
                    TenantKeyRecord(
                        key_id=key_id,
                        tenant_id=tenant_id,
                        salt_hex=salt_hex,
                        key_hash_hex=key_hash_hex,
                    )
                )
        with self._lock:
            self._records = parsed
            self._verified_cache.clear()

    def register_runtime_key(
        self,
        tenant_id: str,
        raw_key: str,
        key_id: str | None = None,
    ) -> TenantKeyRecord:
        """运行期注册并刷新单个租户密钥到内存缓存。"""
        if not SAFE_TENANT_RE.fullmatch(tenant_id):
            raise ValueError(f"非法租户 ID: {tenant_id!r}")
        salt_hex, key_hash_hex = hash_api_key(raw_key)
        kid = key_id or (
            f"rt_{hashlib.sha256(f'{tenant_id}:{raw_key}'.encode('utf-8')).hexdigest()[:16]}"
        )
        rec = TenantKeyRecord(
            key_id=kid,
            tenant_id=tenant_id,
            salt_hex=salt_hex,
            key_hash_hex=key_hash_hex,
        )
        raw_digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
        with self._lock:
            self._records = [r for r in self._records if r.key_id != kid]
            self._records.append(rec)
            self._verified_cache[raw_digest] = tenant_id
        return rec

    async def sync_from_config_and_db(
        self,
        db: Any,
        raw_keys_str: str,
        *,
        allow_dev_default: bool = False,
        dev_default_key: str = "bgk_dev_default_2026",
    ) -> None:
        """启动或运行期从配置同步密钥哈希至 SQLite 并刷新内存缓存。"""
        pairs = parse_tenant_api_keys(raw_keys_str)
        existing_rows = await db.list_active_api_keys()
        if not pairs and allow_dev_default and not existing_rows:
            pairs = [("default", dev_default_key)]

        existing_by_id = {str(r.get("key_id", "")): r for r in existing_rows}
        for tenant_id, raw_key in pairs:
            key_id = (
                f"cfg_{hashlib.sha256(f'{tenant_id}:{raw_key}'.encode('utf-8')).hexdigest()[:16]}"
            )
            existing = existing_by_id.get(key_id)
            if existing and verify_api_key_hash(
                raw_key,
                str(existing.get("salt_hex", "")),
                str(existing.get("key_hash_hex", "")),
            ):
                continue
            salt_hex, key_hash_hex = hash_api_key(raw_key)
            await db.upsert_api_key(key_id, tenant_id, salt_hex, key_hash_hex)

        refreshed = await db.list_active_api_keys()
        self.load_records(refreshed)

    def resolve_tenant_id_from_raw_key(self, raw_key: str | None) -> str | None:
        """同步解析合法租户 ID；缺 Key 或无效 Key 返回 None（供纯 ASGI 限流中间件调用）。"""
        if not raw_key:
            return None
        key_clean = raw_key.strip()
        if not key_clean:
            return None
        raw_digest = hashlib.sha256(key_clean.encode("utf-8")).hexdigest()
        with self._lock:
            cached = self._verified_cache.get(raw_digest)
            if cached is not None:
                return cached
            records_snapshot = list(self._records)

        for rec in records_snapshot:
            if verify_api_key_hash(key_clean, rec.salt_hex, rec.key_hash_hex):
                with self._lock:
                    self._verified_cache[raw_digest] = rec.tenant_id
                return rec.tenant_id
        return None


_active_key_resolver: TenantKeyResolver | None = None


def set_active_key_resolver(resolver: TenantKeyResolver | None) -> None:
    """设置默认密钥解析器引用。"""
    global _active_key_resolver
    _active_key_resolver = resolver


def resolve_tenant_id_from_raw_key(
    raw_key: str | None,
    resolver: TenantKeyResolver | None = None,
) -> str | None:
    """全局可复用的同步 Key 解析入口；合法返回 tenant_id，缺失或无效返回 None。"""
    target = resolver or _active_key_resolver
    if target is None:
        return None
    return target.resolve_tenant_id_from_raw_key(raw_key)


async def get_current_tenant(
    request: Request,
    api_key: str | None = Security(api_key_header_scheme),
) -> str:
    """FastAPI 路由鉴权依赖：校验 X-API-Key 并返回 tenant_id。"""
    app_state = getattr(request.app.state, "app_state", None)
    resolver = getattr(app_state, "key_resolver", None) if app_state is not None else None
    tenant_id = resolve_tenant_id_from_raw_key(api_key, resolver=resolver)
    if tenant_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid X-API-Key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    request.state.tenant_id = tenant_id
    set_log_context(tenant_id=tenant_id)
    return tenant_id
