"""第三道防线：生成后页码角标与量化数字指标自动交叉核验器。"""

from __future__ import annotations

import re

from src.models import (
    GroundingVerification,
    MetricCheckItem,
    RetrievedEvidence,
    SufficiencyLevel,
    SufficiencyReport,
)


def extract_cited_pages(markdown_text: str) -> list[int]:
    """提取正文中的所有 [Pxx] / [P31, P32] 页码角标并保序去重。"""
    pages: list[int] = []
    seen: set[int] = set()
    # 匹配如 [P10] 或 [P31, P32] 或 [P9-P11]
    for bracket in re.findall(r"\[([^\]]*P\d+[^\]]*)\]", markdown_text):
        # 展开形如 P9-P11 的区间（如模型偶发输出）
        for rng in re.findall(r"P(\d{1,2})\s*[-–~至]\s*P?(\d{1,2})", bracket):
            start, end = int(rng[0]), int(rng[1])
            if 1 <= start <= end <= 99 and (end - start) <= 15:
                for p in range(start, end + 1):
                    if p not in seen:
                        seen.add(p)
                        pages.append(p)
        # 提取显式 Pxx
        for num_str in re.findall(r"P(\d{1,2})", bracket):
            p = int(num_str)
            if p not in seen:
                seen.add(p)
                pages.append(p)
    return pages


def _normalize_numeric_text(text: str) -> str:
    cleaned = (
        text.replace(",", "")
        .replace("，", "")
        .replace(" ", "")
        .replace("—", "-")
        .replace("–", "-")
        .lower()
    )
    return cleaned


def extract_quantitative_claims(markdown_text: str) -> list[str]:
    """从生成文章中提取关键量化指标（百分比、倍数、亿/万、金额、排名、+级数量）。"""
    # 剥离页码角标 [Pxx] 和 Markdown 标题序号、列表序号以及常见年份
    text = re.sub(r"\[[^\]]*P\d+[^\]]*\]", " ", markdown_text)
    text = re.sub(r"^#{1,6}\s*.*$", " ", text, flags=re.MULTILINE)
    text = re.sub(
        r"^>?\s*(?:📌\s*)?\*{0,2}资料边界说明\*{0,2}.*$",
        " ",
        text,
        flags=re.MULTILINE,
    )

    patterns = [
        r"\d+(?:\.\d+)?%\+?",  # 百分比: 42%, 68%, 99.2%
        r"\d+(?:[—\-~到]\d+)?倍",  # 倍数: 6.5倍, 11倍, 3—5倍
        r"\d+(?:\.\d+)?[万亿]+\+?",  # 亿/万量级: 38.4亿, 4.2万亿
        r"\d[\d,]*\.\d+",  # 带小数精准数值: 31,250.50, 99.2
        r"\d+(?:[-—~到]\d+)?(?:天|周|个月)",  # 周期指标: 30天, 2-4周
        r"(?:top|TOP)\s*\d+",  # 排名: TOP 1
        r"\b\d{2,}\+",  # +级数量: 20+, 30+, 300+
    ]
    found: list[str] = []
    seen_norm: set[str] = set()
    for pat in patterns:
        for m in re.findall(pat, text):
            token = m.strip()
            norm = _normalize_numeric_text(token)
            if norm in seen_norm:
                continue
            seen_norm.add(norm)
            found.append(token)
    return found


class GroundingVerifier:
    """对生成结果执行页码合法性与数字事实核验。"""

    def verify(
        self,
        markdown_content: str,
        evidences: list[RetrievedEvidence],
        sufficiency: SufficiencyReport,
    ) -> GroundingVerification:
        if sufficiency.level == SufficiencyLevel.INSUFFICIENT:
            return GroundingVerification(
                cited_pages=[],
                valid_cited_pages=[],
                hallucinated_pages=[],
                metrics_checked=[],
                all_citations_valid=True,
                metric_pass_rate=1.0,
                warnings=[],
            )

        evidence_page_map = {
            ev.page_num: _normalize_numeric_text(ev.full_page_text) for ev in evidences
        }
        cited_pages = extract_cited_pages(markdown_content)
        valid_cited = [p for p in cited_pages if p in evidence_page_map]
        hallucinated = [p for p in cited_pages if p not in evidence_page_map]

        metrics = extract_quantitative_claims(markdown_content)
        checked_items: list[MetricCheckItem] = []
        for m in metrics:
            norm_m = _normalize_numeric_text(m)
            # 对 "31250.50" 同时兼容整数或去掉尾部零
            matched_pages = [
                pnum
                for pnum, norm_body in evidence_page_map.items()
                if norm_m in norm_body
            ]
            # 对例如 "95%" 兼容原文中的 "95%+"
            if not matched_pages and norm_m.endswith("%"):
                matched_pages = [
                    pnum
                    for pnum, norm_body in evidence_page_map.items()
                    if norm_m.rstrip("+") in norm_body
                ]
            checked_items.append(
                MetricCheckItem(
                    metric_text=m,
                    verified=len(matched_pages) > 0,
                    matched_pages=sorted(matched_pages),
                )
            )

        verified_count = sum(1 for item in checked_items if item.verified)
        pass_rate = (
            round(verified_count / len(checked_items), 3) if checked_items else 1.0
        )

        warnings: list[str] = []
        if hallucinated:
            warnings.append(
                f"检测到未出现在本次检索上下文中的页码引用: {['P' + str(p) for p in hallucinated]}"
            )
        if not cited_pages:
            warnings.append("正文中未检测到 [Pxx] 页码溯源角标。")
        failed_metrics = [item.metric_text for item in checked_items if not item.verified]
        if failed_metrics:
            warnings.append(
                f"以下量化数值未在命中页面原文中直接匹配到，请人工复核: {failed_metrics}"
            )

        return GroundingVerification(
            cited_pages=cited_pages,
            valid_cited_pages=valid_cited,
            hallucinated_pages=hallucinated,
            metrics_checked=checked_items,
            all_citations_valid=len(hallucinated) == 0 and len(cited_pages) > 0,
            metric_pass_rate=pass_rate,
            warnings=warnings,
        )
