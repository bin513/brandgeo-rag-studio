"""Slide-Aware 双层语义切分器：页级主块 (Parent) + 卡片子块 (Child)。"""

from __future__ import annotations

import json

from src.config import RAGConfig
from src.models import Chunk, PageDocument


def format_contextual_text(chapter: str, page_num: int, page_title: str, raw_text: str) -> str:
    """注入统一章节、页码与本页主题前缀，防止片段脱离母页语境。"""
    header = f"[章节: {chapter} | 页码: P{page_num} | 页标题: {page_title}]"
    return f"{header}\n{raw_text.strip()}"


class SlideHierarchicalChunker:
    """面向 PPT 型 PDF 的层级语义切片器。"""

    def __init__(
        self,
        config: RAGConfig,
        min_child_chars: int = 120,
        max_child_chars: int = 380,
    ) -> None:
        self.config = config
        self.min_child_chars = min_child_chars
        self.max_child_chars = max_child_chars

    def _split_long_card(self, text: str) -> list[str]:
        if len(text) <= self.max_child_chars:
            return [text]
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        parts: list[str] = []
        buf: list[str] = []
        buf_len = 0
        for ln in lines:
            if buf and buf_len + len(ln) + 1 > self.max_child_chars:
                parts.append("\n".join(buf))
                buf = [ln]
                buf_len = len(ln)
            else:
                buf.append(ln)
                buf_len += len(ln) + 1
        if buf:
            parts.append("\n".join(buf))
        return parts

    def chunk_pages(
        self,
        pages: list[PageDocument],
        persist: bool = True,
        doc_id: str = "default",
    ) -> list[Chunk]:
        chunks: list[Chunk] = []

        for page in pages:
            page_doc_id = getattr(page, "doc_id", "default") or "default"
            effective_doc_id = (
                page_doc_id if (doc_id == "default" and page_doc_id != "default") else doc_id
            )
            # 1. 每页必建 1 个完整页级 Parent Chunk
            parent_ctx = format_contextual_text(
                page.chapter, page.page_num, page.page_title, page.merged_text
            )
            chunks.append(
                Chunk(
                    doc_id=effective_doc_id,
                    chunk_id=f"P{page.page_num:02d}_parent",
                    page_num=page.page_num,
                    chunk_type="page_parent",
                    chapter=page.chapter,
                    page_title=page.page_title,
                    raw_text=page.merged_text,
                    contextual_text=parent_ctx,
                    char_count=len(parent_ctx),
                )
            )

            # 2. 对包含多卡片或长文本的页面，生成细粒度 Child Chunks 以提升局部向量命中率
            if len(page.cards) >= 2 or len(page.merged_text) > 220:
                merged_cards: list[str] = []
                buffer = ""
                for card in page.cards:
                    card_clean = card.strip()
                    if not card_clean:
                        continue
                    for sub_card in self._split_long_card(card_clean):
                        if not buffer:
                            buffer = sub_card
                        elif len(buffer) + len(sub_card) + 2 <= self.max_child_chars and len(buffer) < self.min_child_chars:
                            buffer = f"{buffer}\n\n{sub_card}"
                        else:
                            merged_cards.append(buffer)
                            buffer = sub_card
                if buffer:
                    merged_cards.append(buffer)

                # 仅当能切出至少 2 个有效子块时才追加 child，避免与 parent 完全冗余
                if len(merged_cards) >= 2:
                    for idx, card_text in enumerate(merged_cards, start=1):
                        child_ctx = format_contextual_text(
                            page.chapter, page.page_num, page.page_title, card_text
                        )
                        chunks.append(
                            Chunk(
                                doc_id=effective_doc_id,
                                chunk_id=f"P{page.page_num:02d}_c{idx:02d}",
                                page_num=page.page_num,
                                chunk_type="card_child",
                                chapter=page.chapter,
                                page_title=page.page_title,
                                raw_text=card_text,
                                contextual_text=child_ctx,
                                char_count=len(child_ctx),
                            )
                        )

        if persist:
            self.config.ensure_dirs()
            self.config.chunks_json_path.write_text(
                json.dumps([c.model_dump() for c in chunks], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return chunks

    def load_cached_chunks(self) -> list[Chunk]:
        if not self.config.chunks_json_path.exists():
            raise FileNotFoundError(f"尚未生成切片缓存: {self.config.chunks_json_path}")
        raw = json.loads(self.config.chunks_json_path.read_text(encoding="utf-8"))
        return [Chunk.model_validate(item) for item in raw]
