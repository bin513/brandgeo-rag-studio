"""双通道品牌内容生成器：受限 Markdown 成文 + JSON-LD Schema 结构化输出。"""

from __future__ import annotations

import inspect
import re
from collections.abc import AsyncIterator
from typing import Any

import anyio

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
from src.services.resilience import CircuitBreakerOpenError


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


class ThinkTagStreamFilter:
    """流式剥离 <think>...</think> 思考标签与外层 ```markdown 围栏的状态机。"""

    _OPEN_TAG = "<think>"
    _CLOSE_TAG = "</think>"

    def __init__(self) -> None:
        self._state: str = "INIT"  # INIT | IN_THINK | BODY
        self._buffer: str = ""
        self._stripped_opening_fence: bool = False

    @staticmethod
    def _trailing_prefix_len(text: str, targets: tuple[str, ...]) -> int:
        lower = text.lower()
        max_len = 0
        for target in targets:
            limit = min(len(lower), len(target) - 1)
            for k in range(limit, 0, -1):
                if target.startswith(lower[-k:]):
                    if k > max_len:
                        max_len = k
                    break
        return max_len

    def _trailing_fence_guard_len(self, text: str) -> int:
        if not self._stripped_opening_fence:
            return 0
        m = re.search(r"(?:(?:\r?\n)+`{0,3}[ \t\r\n]*|`{1,3}[ \t\r\n]*)$", text)
        return len(m.group(0)) if m else 0

    def _step(self, *, at_eof: bool) -> list[str]:
        out: list[str] = []
        while True:
            if self._state == "INIT":
                self._buffer = self._buffer.lstrip()
                if not self._buffer:
                    break

                lower = self._buffer.lower()
                if lower.startswith(self._OPEN_TAG):
                    self._buffer = self._buffer[len(self._OPEN_TAG) :]
                    self._state = "IN_THINK"
                    continue
                if lower.startswith(self._CLOSE_TAG):
                    self._buffer = self._buffer[len(self._CLOSE_TAG) :]
                    continue

                if (
                    len(lower) < len(self._OPEN_TAG) and self._OPEN_TAG.startswith(lower)
                ) or (
                    len(lower) < len(self._CLOSE_TAG) and self._CLOSE_TAG.startswith(lower)
                ):
                    if not at_eof:
                        break
                    self._buffer = ""
                    break

                if lower.startswith("`"):
                    if (
                        len(lower) <= len("```markdown")
                        and ("```markdown".startswith(lower) or "```md".startswith(lower))
                        and not at_eof
                    ):
                        break

                    fence_len = 0
                    if lower.startswith("```markdown"):
                        fence_len = len("```markdown")
                    elif lower.startswith("```md"):
                        fence_len = len("```md")

                    if fence_len > 0:
                        rest = self._buffer[fence_len:]
                        if not rest:
                            self._buffer = ""
                            self._stripped_opening_fence = True
                            break
                        if not rest[0].isalnum():
                            self._buffer = rest.lstrip()
                            self._stripped_opening_fence = True
                            if not self._buffer:
                                break
                            self._state = "BODY"
                            continue

                self._state = "BODY"
                continue

            if self._state == "IN_THINK":
                lower = self._buffer.lower()
                close_idx = lower.find(self._CLOSE_TAG)
                if close_idx != -1:
                    self._buffer = self._buffer[close_idx + len(self._CLOSE_TAG) :]
                    self._state = "INIT"
                    continue
                if at_eof:
                    self._buffer = ""
                    break
                keep = self._trailing_prefix_len(self._buffer, (self._CLOSE_TAG,))
                self._buffer = self._buffer[-keep:] if keep > 0 else ""
                break

            # BODY 状态
            lower = self._buffer.lower()
            open_idx = lower.find(self._OPEN_TAG)
            close_idx = lower.find(self._CLOSE_TAG)

            if open_idx != -1 and (close_idx == -1 or open_idx < close_idx):
                if open_idx > 0:
                    out.append(self._buffer[:open_idx])
                self._buffer = self._buffer[open_idx + len(self._OPEN_TAG) :]
                self._state = "IN_THINK"
                continue

            if close_idx != -1:
                if close_idx > 0:
                    out.append(self._buffer[:close_idx])
                self._buffer = self._buffer[close_idx + len(self._CLOSE_TAG) :]
                self._state = "INIT"
                continue

            if at_eof:
                tail_text = self._buffer
                if self._stripped_opening_fence:
                    tail_text = re.sub(r"(?:\r?\n)?`{3}[ \t\r\n]*$", "", tail_text)
                tail_tag = self._trailing_prefix_len(
                    tail_text, (self._OPEN_TAG, self._CLOSE_TAG)
                )
                if tail_tag > 0:
                    tail_text = tail_text[:-tail_tag]
                if tail_text:
                    out.append(tail_text)
                self._buffer = ""
                break

            guard_tag = self._trailing_prefix_len(
                self._buffer, (self._OPEN_TAG, self._CLOSE_TAG)
            )
            guard_fence = self._trailing_fence_guard_len(self._buffer)
            guard = max(guard_tag, guard_fence)
            if guard == 0:
                if self._buffer:
                    out.append(self._buffer)
                self._buffer = ""
            elif guard < len(self._buffer):
                out.append(self._buffer[:-guard])
                self._buffer = self._buffer[-guard:]
            break

        return out

    def feed(self, chunk: str) -> str:
        """喂入一段流式文本增量，返回当前可安全输出的正文增量。"""
        if not chunk:
            return ""
        self._buffer += chunk
        return "".join(self._step(at_eof=False))

    def flush(self) -> str:
        """在流结束时冲刷尾部缓冲，并剥离残余闭合围栏或半截标签。"""
        return "".join(self._step(at_eof=True))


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


def _zero_usage() -> dict[str, int]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _extract_usage_dict(usage_obj: Any) -> dict[str, int]:
    if usage_obj is None:
        return _zero_usage()
    prompt_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage_obj, "completion_tokens", 0) or 0)
    total_tokens = int(
        getattr(usage_obj, "total_tokens", 0) or (prompt_tokens + completion_tokens)
    )
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


class GroundedContentWriter:
    """基于 XML 证据锚点与强约束 Prompt 的品牌内容生成器（支持同步、异步与 SSE 流式）。"""

    def __init__(self, config: RAGConfig, llm_guard: Any | None = None) -> None:
        self.config = config
        self.llm_guard = llm_guard

    def build_prompts(
        self,
        topic: str,
        content_type: str,
        include_faq: bool,
        evidences: list[RetrievedEvidence],
        sufficiency: SufficiencyReport,
    ) -> tuple[str, str, str | None]:
        """构造提示词；若充分性门控为 INSUFFICIENT，直接返回拒答 Markdown 而不调用 LLM。"""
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
            return (
                system_prompt,
                "[门控拦截：INSUFFICIENT，未发送至大模型生成]",
                refusal_md,
            )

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
        return system_prompt, user_prompt, None

    def _build_base_req_kwargs(
        self, system_prompt: str, user_prompt: str
    ) -> dict[str, Any]:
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
        return req_kwargs

    def _require_api_key(self) -> None:
        if not self.config.has_api_key:
            raise RuntimeError(
                "未检测到有效的 LLM_API_KEY（硅基流动 API Key）。"
                "请在项目根目录 .env 中配置 LLM_API_KEY，或在控制台输入后重试。"
            )

    def generate(
        self,
        topic: str,
        content_type: str,
        include_faq: bool,
        evidences: list[RetrievedEvidence],
        sufficiency: SufficiencyReport,
    ) -> tuple[str, str, str]:
        """返回 (markdown_content, system_prompt, user_prompt)。"""
        system_prompt, user_prompt, refusal_md = self.build_prompts(
            topic=topic,
            content_type=content_type,
            include_faq=include_faq,
            evidences=evidences,
            sufficiency=sufficiency,
        )
        if refusal_md is not None:
            return refusal_md, system_prompt, user_prompt

        self._require_api_key()
        from openai import OpenAI

        client = OpenAI(
            api_key=self.config.llm_api_key,
            base_url=self.config.llm_base_url,
            timeout=120.0,
        )
        req_kwargs = self._build_base_req_kwargs(system_prompt, user_prompt)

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
            raise RuntimeError(
                "模型输出仅包含未闭合的思考记录，未能生成正式正文，请重试或切换非推理模型。"
            )
        return cleaned_md, system_prompt, user_prompt

    async def generate_async(
        self,
        topic: str,
        content_type: str,
        include_faq: bool,
        evidences: list[RetrievedEvidence],
        sufficiency: SufficiencyReport,
        *,
        llm_guard: Any | None = None,
    ) -> tuple[str, str, str, dict[str, int]]:
        """异步非流式生成，返回 (markdown_content, system_prompt, user_prompt, usage_dict)。"""
        system_prompt, user_prompt, refusal_md = self.build_prompts(
            topic=topic,
            content_type=content_type,
            include_faq=include_faq,
            evidences=evidences,
            sufficiency=sufficiency,
        )
        if refusal_md is not None:
            return refusal_md, system_prompt, user_prompt, _zero_usage()

        self._require_api_key()
        from openai import AsyncOpenAI

        client = AsyncOpenAI(
            api_key=self.config.llm_api_key,
            base_url=self.config.llm_base_url,
            timeout=120.0,
        )
        # stream=False 时绝不传递 stream_options，避免部分兼容接口报 400
        req_kwargs = self._build_base_req_kwargs(system_prompt, user_prompt)
        guard = llm_guard or self.llm_guard

        async def _invoke_create(kwargs: dict[str, Any]) -> Any:
            if guard is not None:
                return await guard.call(client.chat.completions.create, **kwargs)
            return await client.chat.completions.create(**kwargs)

        try:
            try:
                resp = await _invoke_create(req_kwargs)
            except CircuitBreakerOpenError:
                raise
            except Exception:
                if "extra_body" in req_kwargs:
                    req_kwargs.pop("extra_body", None)
                    resp = await _invoke_create(req_kwargs)
                else:
                    raise

            usage_dict = _extract_usage_dict(getattr(resp, "usage", None))
            raw_md = (resp.choices[0].message.content or "").strip()
            cleaned_md = clean_llm_output(raw_md)
            if not cleaned_md:
                req_kwargs["extra_body"] = {"enable_thinking": False}
                try:
                    resp_retry = await _invoke_create(req_kwargs)
                    cleaned_md = clean_llm_output(
                        (resp_retry.choices[0].message.content or "").strip()
                    )
                    retry_usage = _extract_usage_dict(getattr(resp_retry, "usage", None))
                    if retry_usage["total_tokens"] > 0:
                        usage_dict = retry_usage
                except CircuitBreakerOpenError:
                    raise
                except Exception:
                    pass
            if not cleaned_md:
                raise RuntimeError(
                    "模型输出仅包含未闭合的思考记录，未能生成正式正文，请重试或切换非推理模型。"
                )
            return cleaned_md, system_prompt, user_prompt, usage_dict
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await client.close()
                except Exception:
                    pass

    async def stream_generate_async(
        self,
        topic: str,
        content_type: str,
        include_faq: bool,
        evidences: list[RetrievedEvidence],
        sufficiency: SufficiencyReport,
        *,
        llm_guard: Any | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """异步流式生成：产出 delta 与汇总 usage 事件，内置 ThinkTagStreamFilter 与取消安全清理。"""
        system_prompt, user_prompt, refusal_md = self.build_prompts(
            topic=topic,
            content_type=content_type,
            include_faq=include_faq,
            evidences=evidences,
            sufficiency=sufficiency,
        )
        if refusal_md is not None:
            yield {"type": "delta", "content": refusal_md}
            yield {
                "type": "usage",
                "usage": _zero_usage(),
                "full_markdown": refusal_md,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
            return

        self._require_api_key()
        from openai import AsyncOpenAI

        client = AsyncOpenAI(
            api_key=self.config.llm_api_key,
            base_url=self.config.llm_base_url,
            timeout=120.0,
        )
        req_kwargs = self._build_base_req_kwargs(system_prompt, user_prompt)
        req_kwargs["stream"] = True
        req_kwargs["stream_options"] = {"include_usage": True}
        guard = llm_guard or self.llm_guard

        async def _open_stream(kwargs: dict[str, Any]) -> Any:
            if guard is not None:
                return await guard.call(client.chat.completions.create, **kwargs)
            return await client.chat.completions.create(**kwargs)

        stream: Any = None
        try:
            try:
                stream = await _open_stream(req_kwargs)
            except CircuitBreakerOpenError:
                raise
            except Exception as exc:
                if "stream_options" in req_kwargs and (
                    "stream_options" in str(exc).lower()
                    or "extra_body" not in req_kwargs
                ):
                    req_kwargs.pop("stream_options", None)
                    stream = await _open_stream(req_kwargs)
                elif "extra_body" in req_kwargs:
                    req_kwargs.pop("extra_body", None)
                    try:
                        stream = await _open_stream(req_kwargs)
                    except CircuitBreakerOpenError:
                        raise
                    except Exception:
                        if "stream_options" in req_kwargs:
                            req_kwargs.pop("stream_options", None)
                            stream = await _open_stream(req_kwargs)
                        else:
                            raise
                else:
                    raise

            usage_dict = _zero_usage()
            stream_filter = ThinkTagStreamFilter()
            emitted_parts: list[str] = []

            async for chunk in stream:
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    usage_dict = _extract_usage_dict(chunk_usage)
                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                delta_obj = getattr(choices[0], "delta", None)
                if delta_obj is None:
                    continue
                delta_text = getattr(delta_obj, "content", None)
                if not delta_text:
                    continue
                out = stream_filter.feed(delta_text)
                if out:
                    emitted_parts.append(out)
                    yield {"type": "delta", "content": out}

            tail = stream_filter.flush()
            if tail:
                emitted_parts.append(tail)
                yield {"type": "delta", "content": tail}

            full_md = "".join(emitted_parts).strip()
            yield {
                "type": "usage",
                "usage": usage_dict,
                "full_markdown": full_md,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        finally:
            with anyio.CancelScope(shield=True):
                if stream is not None:
                    close_fn = getattr(stream, "close", None) or getattr(
                        stream, "aclose", None
                    )
                    if close_fn is not None:
                        try:
                            res = close_fn()
                            if inspect.isawaitable(res):
                                await res
                        except Exception:
                            pass
                try:
                    await client.close()
                except Exception:
                    pass
