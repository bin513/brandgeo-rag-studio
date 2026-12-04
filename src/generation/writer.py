"""双通道品牌内容生成器：受限 Markdown 成文 + JSON-LD Schema 结构化输出。"""

from __future__ import annotations

import re
from typing import Any

from src.config import RAGConfig
from src.generation.context_builder import build_evidence_xml
from src.generation.prompts import (
    DEFAULT_BRAND_NAME,
    DEFAULT_DOCUMENT_TITLE,
    build_insufficient_refusal_markdown,
    build_writer_system_prompt,
    build_writer_user_prompt,
)
from src.models import RetrievedEvidence, SufficiencyLevel, SufficiencyReport


def _strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```markdown"):
        stripped = stripped[len("```markdown") :].strip()
        if stripped.endswith("```"):
            stripped = stripped[:-3].strip()
    elif stripped.startswith("```md"):
        stripped = stripped[len("```md") :].strip()
        if stripped.endswith("```"):
            stripped = stripped[:-3].strip()
    return stripped


def clean_llm_output(text: str) -> str:
    """剥离推理模型输出的 <think>...</think> 思考过程，仅保留面向用户的正式正文。"""
    cleaned = re.sub(
        r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE
    ).strip()
    # 兼容个别模型只输出闭合标签 </think> 的情况
    if "</think>" in cleaned.lower():
        parts = re.split(r"</think>", cleaned, maxsplit=1, flags=re.IGNORECASE)
        cleaned = parts[-1].strip()
    # 兼容未闭合的截断 <think>：若后续已出现 Markdown 一级标题，则从标题处截取
    if "<think>" in cleaned.lower():
        m_heading = re.search(r"(?:^|\n)(#\s+.+)", cleaned, flags=re.DOTALL)
        if m_heading:
            cleaned = m_heading.group(1).strip()
        else:
            cleaned = ""
    return _strip_markdown_fence(cleaned)


def build_json_ld(
    markdown_content: str,
    topic: str,
    content_type: str,
    cited_pages: list[int],
    sufficiency: SufficiencyReport,
    brand_name: str = DEFAULT_BRAND_NAME,
    brand_url: str = "https://novapulse.example.com",
    brand_email: str = "hello@novapulse.example.com",
    document_title: str = DEFAULT_DOCUMENT_TITLE,
) -> dict[str, Any]:
    """呼应「人读 Markdown + AI 读 Schema」双通道理念，自动构建 JSON-LD 结构化数据。"""
    if sufficiency.level == SufficiencyLevel.INSUFFICIENT:
        return {
            "@context": "https://schema.org",
            "@type": "Report",
            "name": f"资料不足拦截报告：{topic}",
            "description": sufficiency.reason,
            "isBasedOn": document_title,
        }

    # 提取标题与导语
    title = topic
    m_title = re.search(r"^#\s+(.+)$", markdown_content, flags=re.MULTILINE)
    if m_title:
        title = m_title.group(1).strip()

    description = ""
    m_lead = re.search(
        r"^>\s*\*{0,2}导语\*{0,2}[：:]?\s*(?:\n>\s*)?(.+)$",
        markdown_content,
        flags=re.MULTILINE,
    )
    if m_lead:
        description = re.sub(r"\[P[^\]]+\]", "", m_lead.group(1)).lstrip("> ").strip()
    else:
        for line in markdown_content.splitlines():
            clean = line.strip()
            if clean and not clean.startswith(("#", ">", "-", "*", "|")):
                description = re.sub(r"\[P[^\]]+\]", "", clean).strip()[:180]
                break

    headings = [
        re.sub(r"\[P[^\]]+\]", "", h).strip()
        for h in re.findall(r"^##\s+(.+)$", markdown_content, flags=re.MULTILINE)
        if "常见问题" not in h
    ]

    schema_type_map = {
        "blog": "BlogPosting",
        "faq": "FAQPage",
        "brand_intro": "AboutPage",
        "product_intro": "TechArticle",
    }
    main_type = schema_type_map.get(content_type, "Article")

    graph: list[dict[str, Any]] = [
        {
            "@type": main_type,
            "headline": title,
            "description": description,
            "inLanguage": "zh-CN",
            "author": {
                "@type": "Organization",
                "name": brand_name,
                "url": brand_url,
                "email": brand_email,
            },
            "articleSection": headings,
            "citation": [f"{document_title} P{p}" for p in cited_pages],
        }
    ]

    # 提取 FAQ 问答对生成结构化 FAQPage 节点（兼容 **A**： 与 A1： 格式）
    faq_matches = re.findall(
        r"###\s*Q\d*[：:\.\s]*(.+?)\n+\*{0,2}A\d*\*{0,2}[：:]\s*(.+?)(?=\n###\s*Q|\n##\s|\n>\s*(?:📌\s*)?\*{0,2}资料边界说明|\Z)",
        markdown_content,
        flags=re.DOTALL,
    )
    if faq_matches:
        faq_entities = []
        for q_text, a_text in faq_matches:
            q_clean = re.sub(r"\s+", " ", q_text).strip()
            a_clean = re.sub(r"\s+", " ", a_text).strip()
            faq_entities.append(
                {
                    "@type": "Question",
                    "name": q_clean,
                    "acceptedAnswer": {
                        "@type": "Answer",
                        "text": a_clean,
                    },
                }
            )
        graph.append({"@type": "FAQPage", "mainEntity": faq_entities})

    return {
        "@context": "https://schema.org",
        "@graph": graph,
    }


class GroundedContentWriter:
    """基于 XML 证据锚点与强约束 Prompt 的品牌内容生成器。"""

    def __init__(self, config: RAGConfig) -> None:
        self.config = config

    def generate(
        self,
        topic: str,
        content_type: str,
        include_faq: bool,
        evidences: list[RetrievedEvidence],
        sufficiency: SufficiencyReport,
    ) -> tuple[str, str, str]:
        """返回 (markdown_content, system_prompt, user_prompt)。"""
        system_prompt = build_writer_system_prompt(
            brand_name=self.config.brand_name,
            document_title=self.config.document_title,
        )
        if sufficiency.level == SufficiencyLevel.INSUFFICIENT:
            refusal_md = build_insufficient_refusal_markdown(
                topic=topic,
                reason=sufficiency.reason,
                missing_aspects=sufficiency.missing_aspects,
                brand_name=self.config.brand_name,
                document_title=self.config.document_title,
            )
            return refusal_md, system_prompt, "[门控拦截：INSUFFICIENT，未发送至大模型生成]"

        evidence_xml = build_evidence_xml(
            evidences,
            document_title=self.config.document_title,
        )
        user_prompt = build_writer_user_prompt(
            topic=topic,
            content_type=content_type,
            include_faq=include_faq,
            evidence_xml=evidence_xml,
            sufficiency_level=sufficiency.level.value,
            missing_aspects=sufficiency.missing_aspects,
            available_pages=[ev.page_num for ev in evidences],
            brand_name=self.config.brand_name,
        )

        if not self.config.has_api_key:
            raise RuntimeError(
                "未检测到有效的 LLM_API_KEY（硅基流动 API Key）。"
                "请在项目根目录 .env 中配置 LLM_API_KEY，或在 Streamlit 侧边栏输入后重试。"
            )

        from openai import OpenAI

        client = OpenAI(
            api_key=self.config.llm_api_key,
            base_url=self.config.llm_base_url,
            timeout=120.0,
        )
        req_kwargs: dict[str, Any] = {
            "model": self.config.llm_model,
            "temperature": self.config.llm_temperature,
            "max_tokens": 5500,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if (
            "siliconflow" in self.config.llm_base_url.lower()
            and "r1" not in self.config.llm_model.lower()
        ):
            req_kwargs["extra_body"] = {"enable_thinking": False}

        try:
            resp = client.chat.completions.create(**req_kwargs)
        except Exception:
            if "extra_body" in req_kwargs:
                req_kwargs.pop("extra_body", None)
                resp = client.chat.completions.create(**req_kwargs)
            else:
                raise

        raw_md = (resp.choices[0].message.content or "").strip()
        cleaned_md = clean_llm_output(raw_md)
        if not cleaned_md:
            # 若模型输出在未闭合的 <think> 内耗尽 token，关闭思考后重试一次
            req_kwargs["extra_body"] = {"enable_thinking": False}
            try:
                resp_retry = client.chat.completions.create(**req_kwargs)
                cleaned_md = clean_llm_output(
                    (resp_retry.choices[0].message.content or "").strip()
                )
            except Exception:
                pass
        if not cleaned_md:
            raise RuntimeError("模型输出仅包含未闭合的思考记录，未能生成正式正文，请重试或切换非推理模型。")
        return cleaned_md, system_prompt, user_prompt
