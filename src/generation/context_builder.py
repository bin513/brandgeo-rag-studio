"""结构化 XML 证据上下文构建器。"""

from __future__ import annotations

from xml.sax.saxutils import escape

from src.models import RetrievedEvidence


def build_evidence_xml(
    evidences: list[RetrievedEvidence],
    document_title: str = "品牌品宣知识白皮书",
) -> str:
    """将聚合后的父页证据组装为带页码、章节与得分锚点的 XML 证据包。"""
    if not evidences:
        return '<evidence_pack total_pages="0" />'

    lines: list[str] = [
        f'<evidence_pack total_pages="{len(evidences)}" document="{escape(document_title)}">'
    ]
    for idx, ev in enumerate(evidences, start=1):
        attrs = (
            f'id="S{idx}" '
            f'page="P{ev.page_num}" '
            f'chapter="{escape(ev.chapter)}" '
            f'title="{escape(ev.page_title)}" '
            f'relevance="{ev.final_score:.4f}"'
        )
        lines.append(f"  <source {attrs}>")
        lines.append(f"    {escape(ev.full_page_text)}")
        lines.append("  </source>")
    lines.append("</evidence_pack>")
    return "\n".join(lines)
