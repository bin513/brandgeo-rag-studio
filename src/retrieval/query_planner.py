"""写作意图识别与多维子查询分解器。"""

from __future__ import annotations

import json
import re

from src.config import RAGConfig
from src.generation.prompts import build_query_planner_system_prompt
from src.models import QueryPlan
from src.services.resilience import OutboundCallGuard, is_retryable_upstream_error

# 明确超出通用品牌 GEO 品宣 PDF 覆盖范围的领域特征词
OUT_OF_DOMAIN_KEYWORDS = [
    "芯片流片",
    "光刻机",
    "晶圆",
    "自动驾驶",
    "车载芯片",
    "临床试验",
    "靶向药",
    "航空发动机",
    "红烧肉",
    "菜谱",
    "股票涨跌",
    "彩票",
    "星座运势",
]

DOMAIN_ANCHOR_KEYWORDS = [
    "geo",
    "星澜智寻",
    "novapulse",
    "citeengine",
    "citeradar",
    "voltpeak",
    "品牌",
    "出海",
    "跨境",
    "外贸",
    "ai搜索",
    "ai问答",
    "大模型",
    "llm",
    "rag",
    "schema",
    "json-ld",
    "语料污染",
    "信源",
    "营销",
    "流量",
    "可见性",
    "引用率",
    "商业模式",
    "合作模式",
    "产品",
    "案例",
]

# 品宣手册中明确未披露具体数值/细节的常见追问维度
UNMENTIONED_DETAIL_PATTERNS: list[tuple[str, str]] = [
    (
        r"(具体|年度|月度)?(报价|价格表|定价|收费金额|单价|多少钱|费用明细|套餐价格)",
        "各版本具体商业报价与订阅金额数字（PDF 合作模式页仅说明了付费机制框架，未披露各版本具体年度/月度价格数字）",
    ),
    (
        r"(融资轮次|估值|营收总额|净利润|财报数据)",
        "公司具体融资轮次、估值或财务营收明细",
    ),
    (
        r"(sla|违约赔偿|赔付比例|合同退款条款)",
        "具体 SLA 服务等级协议及赔付条款细节",
    ),
]


def _extract_json_block(text: str) -> dict | None:
    cleaned = re.sub(
        r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE
    ).strip()
    if "</think>" in cleaned.lower():
        cleaned = re.split(r"</think>", cleaned, maxsplit=1, flags=re.IGNORECASE)[-1].strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


class WritingQueryPlanner:
    """针对品牌内容写作的多维子查询规划器（LLM 优先 + 确定性规则兜底）。"""

    def __init__(self, config: RAGConfig) -> None:
        self.config = config
        self._outbound_guard = OutboundCallGuard(
            max_concurrency=max(1, int(getattr(config, "max_concurrent_generations", 4))),
            timeout_seconds=float(getattr(config, "upstream_timeout_seconds", 30.0)),
            max_attempts=max(1, int(getattr(config, "upstream_max_retries", 3))),
            failure_threshold=max(1, int(getattr(config, "circuit_breaker_threshold", 5))),
            recovery_timeout=float(
                getattr(config, "circuit_breaker_recovery_seconds", 30.0)
            ),
        )

    def _rule_based_plan(self, topic: str, content_type: str) -> QueryPlan:
        lower = topic.lower()
        has_ood = any(kw in lower for kw in OUT_OF_DOMAIN_KEYWORDS)
        has_domain = any(kw in lower for kw in DOMAIN_ANCHOR_KEYWORDS)

        if has_ood and not (
            "geo" in lower
            or "novapulse" in lower
            or "星澜智寻" in lower
            or self.config.brand_name.lower() in lower
            or "品牌营销" in lower
        ):
            return QueryPlan(
                original_topic=topic,
                content_type=content_type,
                in_domain=False,
                sub_queries=[topic],
                explicit_requirements=[],
                reasoning="主题核心实体属于半导体/非品牌GEO营销无关垂域，品宣 PDF 无对应技术与案例数据。",
            )
        if has_ood and any(k in lower for k in ["芯片流片", "良率优化", "光刻机", "临床试验"]):
            return QueryPlan(
                original_topic=topic,
                content_type=content_type,
                in_domain=False,
                sub_queries=[topic],
                explicit_requirements=[],
                reasoning=f"虽然提及品牌名称，但所询问的垂直行业（如芯片流片良率）不在 {self.config.brand_name} 品宣知识库覆盖范围内。",
            )

        sub_queries: list[str] = []
        if any(k in lower for k in ["出海", "跨境", "海外", "外贸", "全球"]):
            sub_queries = [
                "全球生成式搜索入口月活格局 ChatGPT Search Perplexity 通义千问 AI选品采纳率",
                "黑帽语料污染风险 合规信源治理 独立站流量 询盘转化率",
                "CiteEngine 原生 GEO 技术体系 买家意图预测图谱 Markdown JSON-LD 双通道",
                "VoltPeak 北美便携储能 智能家居照明 ODM 跨境个护家电 工业传感器 案例",
            ]
        elif content_type == "brand_intro":
            sub_queries = [
                f"{self.config.brand_name} 品牌使命 创始团队 林知远 苏沐晴 研发占比 媒体报道",
                "黑帽语料污染 合规可验证事实信源 治理立场",
                "CiteEngine 原生 GEO 技术体系 CiteRadar 全链路监控",
                "VoltPeak 标杆案例 合作模式 SaaS 自助工作台 敏捷共创 全托管交付",
            ]
        elif content_type == "product_intro":
            sub_queries = [
                "原生 GEO 与传统 SEO 架构对比 意图知识图谱 Markdown JSON-LD 双通道",
                "CiteEngine 四大核心技术模块 买家意图预测图谱 AI原生站点 Schema 权威媒体信源矩阵",
                "CiteRadar 全链路 AI 可见性监控台 SoV 追踪 引用准确率 跨模型声量预警",
                "灵活合作模式 SaaS 自助工作台 敏捷共创 全托管交付 客户案例效果",
            ]
        else:
            sub_queries = [
                topic,
                f"{topic} 核心技术体系与解决方案",
                f"{topic} 行业数据趋势与合规治理",
                f"{topic} 标杆案例成效与合作模式",
            ]

        explicit_reqs: list[str] = []
        for pattern, desc in UNMENTIONED_DETAIL_PATTERNS:
            if re.search(pattern, lower):
                explicit_reqs.append(desc)

        if not has_domain and not explicit_reqs and len(topic.strip()) < 6:
            in_domain = False
        else:
            in_domain = not has_ood

        return QueryPlan(
            original_topic=topic,
            content_type=content_type,
            in_domain=in_domain,
            sub_queries=sub_queries[:4],
            explicit_requirements=explicit_reqs,
            reasoning="基于写作体裁与领域语义桥接生成多维检索子查询。",
        )

    def plan(self, topic: str, content_type: str) -> QueryPlan:
        rule_plan = self._rule_based_plan(topic, content_type)
        if not self.config.has_api_key:
            return rule_plan

        from openai import OpenAI

        client = OpenAI(
            api_key=self.config.llm_api_key,
            base_url=self.config.llm_base_url,
            timeout=30.0,
        )
        user_msg = (
            f"写作体裁：{content_type}\n"
            f"用户输入主题：{topic}\n"
            "请输出 JSON。"
        )
        planner_sys_prompt = build_query_planner_system_prompt(
            brand_name=self.config.brand_name,
            document_title=self.config.document_title,
        )
        try:
            req_kwargs = {
                "model": self.config.llm_model,
                "temperature": 0.0,
                "max_tokens": 500,
                "messages": [
                    {"role": "system", "content": planner_sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
            }
            if (
                "siliconflow" in self.config.llm_base_url.lower()
                and "r1" not in self.config.llm_model.lower()
            ):
                req_kwargs["extra_body"] = {"enable_thinking": False}
            try:
                resp = self._outbound_guard.call_sync(
                    client.chat.completions.create,
                    **req_kwargs,
                )
            except Exception as exc:
                if "extra_body" in req_kwargs and not is_retryable_upstream_error(exc):
                    req_kwargs.pop("extra_body", None)
                    resp = self._outbound_guard.call_sync(
                        client.chat.completions.create,
                        **req_kwargs,
                    )
                else:
                    raise
            raw = (resp.choices[0].message.content or "").strip()
            parsed = _extract_json_block(raw)
            if not parsed:
                return rule_plan

            in_domain = bool(parsed.get("in_domain", rule_plan.in_domain))
            # 与确定性垂域安全规则取交集，防止 LLM 误放行明显无依据主题
            if not rule_plan.in_domain:
                in_domain = False

            sub_queries = [
                str(q).strip()
                for q in parsed.get("sub_queries", [])
                if str(q).strip()
            ][:4]
            if not sub_queries:
                sub_queries = rule_plan.sub_queries

            llm_reqs = [
                str(r).strip()
                for r in parsed.get("explicit_requirements", [])
                if str(r).strip()
            ]
            # 合并规则识别到的未披露细节需求
            merged_reqs = list(dict.fromkeys(rule_plan.explicit_requirements + llm_reqs))

            return QueryPlan(
                original_topic=topic,
                content_type=content_type,
                in_domain=in_domain,
                sub_queries=sub_queries,
                explicit_requirements=merged_reqs,
                reasoning=str(parsed.get("reasoning", rule_plan.reasoning)),
            )
        except Exception:
            return rule_plan
