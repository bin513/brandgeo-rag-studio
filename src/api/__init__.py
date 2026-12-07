"""BrandGEO RAG Studio FastAPI 微服务层。"""

from __future__ import annotations

__all__ = ["create_app"]


def create_app(*args, **kwargs):
    from api_server import create_app as _create_app

    return _create_app(*args, **kwargs)
