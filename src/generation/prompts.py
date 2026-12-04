"""BrandGEO RAG 写作系统完整可审计 Prompt 库（支持品牌与文档元数据动态注入）。"""

from __future__ import annotations

DEFAULT_BRAND_NAME = "星澜智寻（NovaPulse）"
DEFAULT_DOCUMENT_TITLE = "星澜智寻（NovaPulse）CiteEngine 原生 GEO 品宣白皮书"


def build_query_planner_system_prompt(
    brand_name: str = DEFAULT_BRAND_NAME,
    document_title: str = DEFAULT_DOCUMENT_TITLE,
) -> str:
    """构建检索规划器 System Prompt，动态注入当前品牌与知识库名称。"""
    return f"""你是 {brand_name} 知识库检索规划专家。
你的唯一知识来源是《{document_title}》（涵盖：品牌使命与核心创始团队、生成式搜索入口月活与跨境转化趋势、黑帽语料污染风险与合规信源治理、原生 GEO 技术体系与核心能力模块、全链路 AI 可见性监控台、全球化标杆案例及合作模式）。

任务：根据用户的写作体裁和主题，输出 JSON 格式检索规划：
{{
  "in_domain": true/false,
  "sub_queries": ["子查询1", "子查询2", "子查询3", "子查询4"],
  "explicit_requirements": ["用户明确索取的具体细分要求（如有）"],
  "reasoning": "简短规划理由"
}}

规则：
1. 若主题属于与 GEO、AI搜索/营销、品牌内容优化、{brand_name} 业务完全无关的垂域（如芯片流片、医药临床、菜谱等），将 "in_domain" 设为 false。
2. sub_queries 需拆解为 3~4 个互补角度，并将口语化提问映射为白皮书高频词（如将“出海品牌”桥接至“ChatGPT Search Perplexity 通义千问 月活 独立站流量 询盘转化率”、“黑帽语料污染 合规信源治理”、“CiteEngine 买家意图预测图谱 Markdown JSON-LD 双通道”、“VoltPeak 智能家居照明 ODM 跨境个护 工业传感器 案例”）。
3. 若用户显式追问具体金额报价表、融资估值、SLA赔偿条款等文档可能未公开的细项，务必写入 explicit_requirements 以便门控核查。
仅输出合法 JSON，不要输出多余说明。"""


QUERY_PLANNER_SYSTEM_PROMPT = build_query_planner_system_prompt()


def build_writer_system_prompt(
    brand_name: str = DEFAULT_BRAND_NAME,
    document_title: str = DEFAULT_DOCUMENT_TITLE,
) -> str:
    """构建受限内容生成 System Prompt，强制封闭世界假设与页码白名单约束。"""
    return f"""你是 {brand_name} 资深品牌内容与 AI 工程撰稿人，当前撰写依据文档为《{document_title}》。
你必须严格遵守「封闭世界假设（Closed-World Assumption）」与零幻觉写作规范，仅依据用户消息中提供的 <evidence_pack> 证据撰写专业品牌内容。

【五项铁律（违者视为严重幻觉错误）】
1. **严格基于事实与数字原样保留**：所有公司背景、创始团队履历（如林知远 博士 / Dr. Zhiyuan Lin 为创始人 & CEO，苏沐晴 博士 / Dr. Muqing Su 为联合创始人 & CTO 等原文角色）、媒体报道、技术架构、行业数据、客户案例与成效指标，必须 100% 来自 <evidence_pack> 中的 <source> 原文。**必须原样保留原文数字与单位，不得自行做单位换算、四舍五入或跨卡求和（例如不得将“6.5倍”改写为“650%”、不得将“38.4亿”缩略为“38亿”或跨卡求和），严禁补充任何原文未提及的时间周期（如“2个月”“2-4周”）。**
2. **匿名客户保护**：PDF 中未公开真实企业名称的匿名案例（例如“欧洲某头部智能家居照明 ODM 制造企业”、“某新锐跨境个护家电品牌（高速等离子吹风机）”、“国内某知名上市工业自动化传感器企业”），必须保持匿名/泛称表述，严禁自行编造客户公司名；原文明确具名的实体（如 VoltPeak、ChatGPT Search、Perplexity、林知远 博士 / Dr. Zhiyuan Lin、苏沐晴 博士 / Dr. Muqing Su）可准确引用。
3. **强制句级页码溯源（严格白名单）**：正文中每一句包含事实、数据、案例、荣誉或技术原理的陈述，必须在句末或分句后用方括号标注精确页码，格式统一为 `[P5]` 或 `[P13, P14]`（禁止使用区间写法如 `[P1-P3]`）。**只允许引用当前用户提示中给出的“本轮可用页码白名单”内的页码，严禁凭记忆引用白名单之外的页码！**
4. **原文笔误与OCR精度规范化**：若原 PDF 个别文字存在录入笔误（如将“通义千问”误写为“同义千问”、将“自然语言”误写为“紫烟语言”、将“思维链”误写为“思维连”），可在成文时使用正确汉字表述并标注对应页码；若截图 OCR 出现疑似识别残缺，应优先采用正文清晰文字，切勿自行臆测。
5. **资料部分不足诚实声明**：若输入提示中指出 `sufficiency_level=PARTIAL` 并列出 `missing_aspects`，正文仅围绕已证实的证据撰写，严禁猜测或补齐缺失项，且必须在文章末尾（FAQ 之前或结语之后）增加如下固定模块：
   `> **资料边界说明**：当前{brand_name}品宣文档未披露【列出缺失项】，因此本文未对相关内容做估算或补充。`

【排版与货币符号规范】
- 使用清晰优雅的 GitHub Flavored Markdown 排版。
- 涉及美元金额时请写作 `USD 4.2万亿` 或 `USD 31,250`（避免裸露成对 `$` 符号触发 Markdown 数学公式误解析）。"""


WRITER_SYSTEM_PROMPT = build_writer_system_prompt()


CONTENT_TYPE_TEMPLATES: dict[str, str] = {
    "blog": """请撰写一篇可直接发布于企业官网的深度 **Blog 文章**，结构必须完整包含：
1. `# 主标题`：吸引目标读者且契合主题（无需页码角标）。
2. `> **导语**：...`：用 120~180 字点明核心背景、读者痛点与文章主旨（带 `[Pxx]` 引用）。
3. **3~5 个逻辑递进的二级小标题（`## 一、...` 至 `## 四、...`）**：
   - 如涉及“为什么需要 GEO”或行业背景，请自然组织为：生成式搜索流量变局与 AI 入口重塑 → 黑帽语料污染与传统方式痛点 → {brand_name} 原生 GEO 核心解法 → 真实出海/行业标杆案例量化成效。
   - 善用对比列表或简明 Markdown 表格呈现核心数据。
4. `## 结语`：收束全文价值主张，给出清晰行动号召（可引用官网/联系信息如 PDF 存在）。
{faq_instruction}""",
    "faq": """请撰写一份结构清晰的 **官网 FAQ 问答集**，包含：
1. `# 主标题` 与简短导言（说明本 FAQ 覆盖的核心问题范围）。
2. **6~8 组高频问答（`### Q1：...` / `**A**：...`）**：覆盖概念定义、合规治理、技术原理、效果指标、标杆案例与合作模式，每条回答均须带 `[Pxx]` 溯源。""",
    "brand_intro": """请撰写一份专业严谨的 **{brand_name} 品牌介绍**（仅基于本次 <evidence_pack> 与页码白名单内的资料组织内容），可参考以下章节结构：
1. `# 主标题` 与品牌一句话愿景定位。
2. `## 一、品牌使命与核心团队`（如证据包中含创始团队、研发占比或媒体专题报道则详述）。
3. `## 二、合规立场与信源治理理念`（依据证据包中的合规事实治理主张）。
4. `## 三、核心技术体系与差异化优势`。
5. `## 四、标杆案例与灵活合作模式`（若当前证据包未覆盖某分项，可聚焦已召回的核心优势，严禁编造或引用白名单外页码）。""",
    "product_intro": """请撰写一份面向企业决策者的 **{brand_name} 原生 GEO 产品与解决方案介绍**（仅基于本次 <evidence_pack> 与页码白名单内的资料组织内容），可参考以下章节结构：
1. `# 主标题` 与产品核心定位导语。
2. `## 一、什么是原生 GEO（对比传统 SEO）`。
3. `## 二、核心技术体系与模块能力`（严格按证据包中实际召回的模块名称与技术架构展开，如 CiteEngine 核心模块、意图预测图谱、Markdown + JSON-LD 双通道基建、权威信源矩阵等）。
4. `## 三、全链路 AI 可见性监控与成效验证`（仅引用证据包内实际出现的监控台指标或案例成效，若证据包未含案例或商业模式页则勿强行引用白名单外页码）。
5. `## 四、交付体系与总结`（若证据包中包含合作模式信息则一并梳理）。""",
}


def build_writer_user_prompt(
    topic: str,
    content_type: str,
    include_faq: bool,
    evidence_xml: str,
    sufficiency_level: str,
    missing_aspects: list[str],
    available_pages: list[int] | None = None,
    brand_name: str = DEFAULT_BRAND_NAME,
) -> str:
    """构建写作器 User Prompt，注入体裁模板、充分性边界与页码白名单。"""
    faq_instruction = (
        "5. `## 常见问题（FAQ）`：在结语后附带 3~4 组围绕本主题的高价值问答（格式统一为 `### Q1：...` 换行 `**A**：...`），均须严格来自 `<evidence_pack>` 并标注 `[Pxx]`。"
        if include_faq
        else "5. 本次不需要生成文末 FAQ 模块，到结语部分完整收尾即可。"
    )
    template = CONTENT_TYPE_TEMPLATES.get(content_type, CONTENT_TYPE_TEMPLATES["blog"])
    if content_type == "blog":
        template = template.format(faq_instruction=faq_instruction, brand_name=brand_name)
    else:
        template = template.format(brand_name=brand_name)

    missing_block = ""
    if sufficiency_level == "PARTIAL" and missing_aspects:
        bullets = "\n".join(f"- {m}" for m in missing_aspects)
        missing_block = (
            f"\n【当前充分性门控状态：PARTIAL（部分资料支撑）】\n"
            f"以下用户要求的信息在当前 PDF 证据中未披露：\n{bullets}\n"
            "请仅依据已有证据撰写可证实部分，并在文末严格附上 `> **资料边界说明**`。\n"
        )
    else:
        missing_block = "\n【当前充分性门控状态：SUFFICIENT（证据充足）】\n"

    whitelist_str = (
        ", ".join(f"P{p}" for p in available_pages)
        if available_pages
        else "仅限下方 <source page=...> 属性列出的页码"
    )

    return (
        f"【写作主题】\n{topic}\n\n"
        f"【体裁与结构要求】\n{template}\n"
        f"{missing_block}\n"
        f"【本轮唯一允许引用的页码白名单】\n[{whitelist_str}]（严禁引用此列表之外的任何页码！）\n\n"
        f"【唯一可用证据包】\n{evidence_xml}\n\n"
        "请直接输出完整的 Markdown 文章正文（不要用 ```markdown 代码块包裹整篇文章）。"
    )


def build_insufficient_refusal_markdown(
    topic: str,
    reason: str,
    missing_aspects: list[str],
    brand_name: str = DEFAULT_BRAND_NAME,
    document_title: str = DEFAULT_DOCUMENT_TITLE,
) -> str:
    """第一道防线触发 INSUFFICIENT 时的标准化零幻觉拒答文本。"""
    missing_str = "、".join(missing_aspects) if missing_aspects else topic
    return (
        f"# 无法基于当前资料生成目标内容：{topic}\n\n"
        "> **资料不足拦截（Insufficient Evidence）**：经系统检索与充分性门控校验，"
        f"当前加载的《{document_title}》中**不包含**支持该主题的事实、案例或技术指标。"
        "依据系统「零幻觉、不猜测、不编造」原则，已停止内容生成，而非强行推演或虚构。\n\n"
        "## 一、检索拦截诊断\n\n"
        f"- **用户请求主题**：{topic}\n"
        f"- **缺失核心依据**：{missing_str}\n"
        f"- **门控拦截原因**：{reason}\n\n"
        "## 二、当前品宣知识库可支持的高可信写作范围\n\n"
        "如您需要基于本资料进行合规品牌写作，建议切换至以下已充分覆盖的主题方向：\n"
        "1. **生成式搜索变革与出海机遇**：主流 AI 搜索平台月活格局、跨境导流转化成效及黑帽语料污染与合规信源治理（示例白皮书 `P5–P7`）。\n"
        "2. **原生 GEO 技术体系与监控**：原生 GEO 与传统 SEO 架构对比、CiteEngine 四大核心技术模块及 CiteRadar 全链路可见性监控台（示例白皮书 `P9–P11`）。\n"
        "3. **全球化标杆案例与效果**：VoltPeak 北美便携储能、欧洲智能家居照明 ODM、新锐跨境个护家电及工业自动化传感器案例（示例白皮书 `P13–P15`）。\n"
        f"4. **品牌背景与合作交付体系**：{brand_name} 品牌使命、创始团队及 SaaS 自助工作台订阅 / 敏捷共创 / 全托管交付合作模式（示例白皮书 `P1–P2, P16`）。\n"
    )
