"""API 路由包汇总。"""

from __future__ import annotations

from src.api.routers import documents, generate, health, metrics, tasks, workspaces

__all__ = [
    "documents",
    "generate",
    "health",
    "metrics",
    "tasks",
    "workspaces",
]
