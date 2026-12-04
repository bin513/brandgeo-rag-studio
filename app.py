"""BrandGEO RAG Studio — 基于 RAG 的品牌内容生成与原页溯源工作台（Streamlit）。"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import PROJECT_ROOT, RAGConfig
from src.models import ContentType, GenerationOutput, SufficiencyLevel
from src.pipeline import BrandRAGPipeline

st.set_page_config(
    page_title="BrandGEO RAG Studio · 品牌内容生成与溯源工作台",
    page_icon=":material/hub:",
    layout="wide",
)

PRESET_SCENARIOS: dict[str, dict] = {
    "出海品牌 GEO 深度文": {
        "topic": "请基于星澜智寻（NovaPulse）品宣白皮书，生成一篇官网 Blog，主题是：为什么中国出海品牌需要进行 GEO 优化？",
        "type": ContentType.BLOG.value,
        "include_faq": True,
        "trace_file": "blog_china_outbound_geo.trace.json",
    },
    "CiteEngine 技术方案": {
        "topic": "请系统介绍星澜智寻（NovaPulse）CiteEngine 原生 GEO 的核心技术体系、四大核心模块及 CiteRadar 全链路监控优势",
        "type": ContentType.PRODUCT_INTRO.value,
        "include_faq": False,
        "trace_file": "product_intro_geo_demo.trace.json",
    },
    "商业模式与报价边界": {
        "topic": "请介绍星澜智寻（NovaPulse）的商业合作模式、适用企业对象以及各版本的具体年度订阅价格表",
        "type": ContentType.BLOG.value,
        "include_faq": False,
        "trace_file": "partial_support_pricing_demo.trace.json",
    },
    "超纲芯片案例拒答": {
        "topic": "请基于资料撰写星澜智寻（NovaPulse）在自动驾驶车载芯片流片良率优化领域的客户案例与技术指标",
        "type": ContentType.BLOG.value,
        "include_faq": False,
        "trace_file": "insufficient_refusal_demo.trace.json",
    },
}

CONTENT_TYPE_LABELS = {
    ContentType.BLOG.value: ":material/article: 官网 Blog",
    ContentType.FAQ.value: ":material/quiz: FAQ 问答",
    ContentType.BRAND_INTRO.value: ":material/domain: 品牌介绍",
    ContentType.PRODUCT_INTRO.value: ":material/layers: 产品方案",
}


def _clean_backend_label(label: str) -> str:
    """去掉状态字串里的前导非文字符号，统一交由原生图标与徽章呈现。"""
    return re.sub(r"^[^\w\u4e00-\u9fff]+", "", label).strip()


def _resolve_image_path(image_path: str | Path) -> Path:
    """将相对或绝对截图路径解析为可读取的本地路径。"""
    p = Path(image_path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _load_cached_trace(outputs_dir: Path, filename: str | None) -> GenerationOutput | None:
    if not filename:
        return None
    trace_path = outputs_dir / filename
    if not trace_path.exists():
        return None
    try:
        return GenerationOutput.model_validate_json(trace_path.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_resource(max_entries=4, show_spinner="正在初始化 BrandGEO RAG 引擎...")
def _get_cached_pipeline(
    api_key: str,
    base_url: str,
    llm_model: str,
    enable_reranker: bool,
    enable_vlm: bool,
    pdf_path_str: str,
    brand_name: str,
    document_title: str,
) -> BrandRAGPipeline:
    base_cfg = RAGConfig.from_env()
    effective_key = api_key.strip() or base_cfg.llm_api_key
    resolved_pdf = Path(pdf_path_str) if pdf_path_str else base_cfg.pdf_path
    cfg = base_cfg.with_overrides(
        api_key=effective_key,
        base_url=base_url,
        llm_model=llm_model,
        enable_reranker=enable_reranker,
        enable_vlm_enrichment=enable_vlm,
        pdf_path=resolved_pdf,
        brand_name=brand_name,
        document_title=document_title,
    )
    pipeline = BrandRAGPipeline(cfg)
    pipeline.ensure_ready()
    return pipeline


def _sync_preset_selection() -> None:
    picked = st.session_state.get("preset_pill")
    if not picked or picked not in PRESET_SCENARIOS:
        return
    preset = PRESET_SCENARIOS[picked]
    st.session_state["topic_input"] = preset["topic"]
    st.session_state["content_type_ctrl"] = preset["type"]
    st.session_state["include_faq_ctrl"] = preset["include_faq"]
    cached_res = _load_cached_trace(RAGConfig.from_env().outputs_dir, preset.get("trace_file"))
    if cached_res is not None:
        st.session_state["last_result"] = cached_res
        st.session_state["result_origin"] = "预置实测样例"


def _init_session_state(env_cfg: RAGConfig) -> None:
    default_preset = PRESET_SCENARIOS["出海品牌 GEO 深度文"]
    st.session_state.setdefault("topic_input", default_preset["topic"])
    st.session_state.setdefault("content_type_ctrl", default_preset["type"])
    st.session_state.setdefault("include_faq_ctrl", default_preset["include_faq"])
    st.session_state.setdefault("preset_pill", "出海品牌 GEO 深度文")
    st.session_state.setdefault("active_pdf_path", "")
    if "last_result" not in st.session_state:
        initial = _load_cached_trace(env_cfg.outputs_dir, default_preset["trace_file"])
        if initial is not None:
            st.session_state["last_result"] = initial
            st.session_state["result_origin"] = "预置实测样例"


def _render_sidebar(env_cfg: RAGConfig) -> tuple[BrandRAGPipeline, int]:
    theme_type = getattr(st.context.theme, "type", "light")
    dark_logo = PROJECT_ROOT / "static" / "brand_logo_dark.png"
    light_logo = PROJECT_ROOT / "static" / "brand_logo_light.png"
    logo_path = dark_logo if theme_type == "dark" and dark_logo.exists() else light_logo
    if logo_path.exists():
        st.logo(str(logo_path))

    with st.sidebar:
        st.subheader("BrandGEO RAG Studio", anchor=False)
        st.caption("合规 · 可溯源 · 人读与 AI 读双通道")

        with st.expander("品牌文档与自定义 PDF", icon=":material/upload_file:", expanded=False):
            brand_name_input = st.text_input(
                "品牌名称",
                value=env_cfg.brand_name,
                key="sidebar_brand_name",
            )
            document_title_input = st.text_input(
                "文档标题",
                value=env_cfg.document_title,
                key="sidebar_document_title",
            )
            uploaded_pdf = st.file_uploader(
                "上传自定义品牌 PDF 画册（可选）",
                type=["pdf"],
                key="sidebar_pdf_uploader",
                help="默认内置加载星澜智寻（NovaPulse）16 页示例白皮书；上传自有 PDF 后点击应用并重建索引即可切换。",
            )
            if uploaded_pdf is not None:
                if st.button(
                    "应用上传的 PDF 并重建索引",
                    key="apply_uploaded_pdf_btn",
                    icon=":material/upload_file:",
                    width="stretch",
                ):
                    upload_dir = PROJECT_ROOT / "data" / "custom_uploads"
                    upload_dir.mkdir(parents=True, exist_ok=True)
                    safe_name = Path(uploaded_pdf.name).name
                    dest_path = upload_dir / safe_name
                    dest_path.write_bytes(uploaded_pdf.getvalue())
                    st.session_state["active_pdf_path"] = str(dest_path)
                    st.session_state["pending_custom_ingest"] = True
            if st.session_state.get("active_pdf_path"):
                if st.button(
                    "切回默认示例白皮书",
                    key="reset_default_pdf_btn",
                    icon=":material/restart_alt:",
                    width="stretch",
                ):
                    st.session_state["active_pdf_path"] = ""
                    st.session_state["pending_custom_ingest"] = True

        with st.expander("模型与检索配置", icon=":material/tune:", expanded=not env_cfg.has_api_key):
            api_key_input = st.text_input(
                "SiliconFlow / OpenAI API Key",
                value="",
                type="password",
                key="sidebar_api_key",
                placeholder="已从 .env 读取" if env_cfg.has_api_key else "输入 sk-... 密钥",
            )
            base_url_input = st.text_input(
                "接口地址 (Base URL)",
                value=env_cfg.llm_base_url,
                key="sidebar_base_url",
            )
            llm_model_input = st.text_input(
                "生成模型 (LLM)",
                value=env_cfg.llm_model,
                key="sidebar_llm_model",
            )
            enable_reranker = st.toggle(
                f"启用精排 ({env_cfg.reranker_model})",
                value=env_cfg.enable_reranker,
                key="sidebar_reranker",
            )
            enable_vlm = st.toggle(
                "建库启用 VLM 图表补全",
                value=env_cfg.enable_vlm_enrichment,
                key="sidebar_vlm",
            )
            top_k_pages = st.slider(
                "检索聚合页数上限 (Top-K)",
                min_value=5,
                max_value=14,
                value=10,
                key="sidebar_topk",
            )

        pipeline = _get_cached_pipeline(
            api_key=api_key_input,
            base_url=base_url_input,
            llm_model=llm_model_input,
            enable_reranker=enable_reranker,
            enable_vlm=enable_vlm,
            pdf_path_str=st.session_state.get("active_pdf_path", ""),
            brand_name=brand_name_input,
            document_title=document_title_input,
        )

        if st.session_state.pop("pending_custom_ingest", False):
            with st.spinner("正在解析品牌 PDF 并重建 Milvus + BM25 索引..."):
                stats = pipeline.ingest(force_reparse=True, enable_vlm=enable_vlm)
            st.session_state.pop("last_result", None)
            st.success(
                f"已切换知识库：{stats['pages']} 页 / {stats['chunks_total']} 切片 ({stats['embedding_dim']}d)",
                icon=":material/check_circle:",
            )

        meta = pipeline.milvus_store.get_index_meta()
        milvus_name = _clean_backend_label(pipeline.milvus_store.backend_label)
        emb_name = meta.get("embedding_backend", pipeline.embedder.active_backend)
        page_count = len(pipeline.get_pages())
        chunk_count = meta.get("chunk_count", len(pipeline.get_chunks()))

        with st.container(border=True):
            st.markdown("**知识库运行底座**")
            if "Standalone" in milvus_name:
                st.badge(milvus_name, icon=":material/database:", color="green")
            else:
                st.badge(milvus_name, icon=":material/database:", color="blue")
            st.caption(f"当前画册：{pipeline.config.pdf_path.name}")
            st.caption(f"向量模型：{emb_name}")
            st.caption(f"索引规模：{page_count} 页幻灯片 · {chunk_count} 个语义切片")
            if st.button(
                "同步并重建索引",
                key="rebuild_index_btn",
                icon=":material/sync:",
                width="stretch",
            ):
                with st.spinner("正在执行版面聚类解析、OCR 补全与 Milvus 索引重建..."):
                    stats = pipeline.ingest(force_reparse=True, enable_vlm=enable_vlm)
                st.success(
                    f"重建完成：{stats['pages']} 页 / {stats['chunks_total']} 切片 ({stats['embedding_dim']}d)",
                    icon=":material/check_circle:",
                )

        st.space("small")
        st.caption(f"{env_cfg.brand_name} 示例知识库 · BrandGEO RAG Studio")

    return pipeline, top_k_pages


def _render_result_tab(result: GenerationOutput | None) -> None:
    if result is None:
        st.info(
            "请选择上方典型场景或输入自定义命题，点击「生成内容」查看双通道产物与溯源结果。",
            icon=":material/info:",
        )
        return

    lvl = result.sufficiency.level
    lvl_map = {
        SufficiencyLevel.SUFFICIENT: ("证据充足", "SUFFICIENT · 闭环验证"),
        SufficiencyLevel.PARTIAL: ("部分支撑", "PARTIAL · 已标缺失边界"),
        SufficiencyLevel.INSUFFICIENT: ("无依据拦截", "INSUFFICIENT · 已拒答"),
    }
    lvl_label, lvl_delta = lvl_map[lvl]
    cited_count = len(result.verification.valid_cited_pages)
    recall_count = len(result.evidences)
    pass_pct = result.verification.metric_pass_rate * 100.0
    checked_count = len(result.verification.metrics_checked)
    hallucinated_count = len(result.verification.hallucinated_pages)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "充分性门控",
        lvl_label,
        delta=lvl_delta,
        delta_color="off",
        border=True,
        height="stretch",
    )
    c2.metric(
        "原页引用",
        f"{cited_count} 页",
        delta=f"候选召回 {recall_count} 页",
        delta_color="off",
        border=True,
        height="stretch",
    )
    c3.metric(
        "量化事实核验",
        f"{pass_pct:.1f}%",
        delta=f"已交叉核验 {checked_count} 项指标",
        delta_color="off",
        border=True,
        height="stretch",
    )
    c4.metric(
        "越界引用告警",
        f"{hallucinated_count} 处",
        delta="白名单全部通过" if hallucinated_count == 0 else "存在未召回页码",
        delta_color="off",
        border=True,
        height="stretch",
    )

    if result.verification.warnings:
        st.warning(
            "\n".join(result.verification.warnings),
            title="核验复核提示",
            icon=":material/warning:",
        )

    schema_str = json.dumps(result.json_ld, ensure_ascii=False, indent=2)
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(gap=None):
                st.markdown("**双通道内容产物**")
                origin = st.session_state.get("result_origin", "实时生成")
                st.caption(
                    f"来源：{origin} · 人读层 Markdown 与 AI 读层 Schema.org JSON-LD 同步输出"
                )
            with st.container(
                horizontal=True, horizontal_alignment="right", vertical_alignment="center", width="content"
            ):
                view_mode = st.segmented_control(
                    "输出视图模式",
                    options=["阅读视图", "Markdown 源码", "JSON-LD (AI 读)"],
                    default="阅读视图",
                    required=True,
                    label_visibility="collapsed",
                    key="output_view_mode",
                )
                if view_mode == "JSON-LD (AI 读)":
                    st.download_button(
                        "导出 Schema",
                        data=schema_str.encode("utf-8"),
                        file_name="brandgeo_schema.json",
                        mime="application/json",
                        icon=":material/download:",
                        key="dl_schema_btn",
                    )
                else:
                    st.download_button(
                        "导出 Markdown",
                        data=result.markdown_content.encode("utf-8"),
                        file_name="brandgeo_article.md",
                        mime="text/markdown",
                        icon=":material/download:",
                        key="dl_md_btn",
                    )

        if view_mode == "阅读视图":
            st.markdown(result.markdown_content)
        elif view_mode == "Markdown 源码":
            st.code(result.markdown_content, language="markdown")
        else:
            st.code(schema_str, language="json")


def _render_citations_tab(result: GenerationOutput | None, brand_name: str) -> None:
    if result is None:
        st.info("生成内容后，可在此逐页核对正文引用的品宣原文与原页幻灯片截图。", icon=":material/info:")
        return
    if not result.evidences:
        st.warning(
            "本次检索未命中有效证据页（已由充分性门控拦截拒答）。",
            title="无证据页可展示",
            icon=":material/block:",
        )
        return

    cited_set = set(result.verification.valid_cited_pages)
    with st.container(horizontal=True, vertical_alignment="center"):
        show_only_cited = st.toggle(
            f"仅显示正文直接引用的页面（{len(cited_set)} 页）",
            value=bool(cited_set),
            key="filter_cited_only",
        )
        if cited_set:
            badges_md = " ".join(
                f":blue-badge[P{p}]" for p in result.verification.valid_cited_pages
            )
            st.markdown(f"正文已引用页码：{badges_md}")

    display_evs = (
        [ev for ev in result.evidences if ev.page_num in cited_set]
        if show_only_cited and cited_set
        else result.evidences
    )

    page_labels = ["全部页面"] + [f"P{ev.page_num}" for ev in display_evs]
    picked_page = st.pills(
        "快速定位页码",
        options=page_labels,
        default="全部页面",
        key="trace_page_pill",
    )
    if picked_page and picked_page != "全部页面":
        target_p = int(picked_page.lstrip("P"))
        display_evs = [ev for ev in display_evs if ev.page_num == target_p]

    for ev in display_evs:
        is_cited = ev.page_num in cited_set
        with st.container(border=True):
            c_left, c_right = st.columns([1.15, 1])
            with c_left:
                with st.container(horizontal=True, vertical_alignment="center"):
                    if is_cited:
                        st.badge(f"P{ev.page_num} · 正文引用", icon=":material/check_circle:", color="green")
                    else:
                        st.badge(f"P{ev.page_num} · 候选召回", icon=":material/bookmark:", color="gray")
                    st.badge(ev.chapter, color="blue")
                st.markdown(f"**{ev.page_title}**")
                score_line = (
                    f"Dense `{ev.dense_score:.4f}` · BM25 `{ev.bm25_score:.2f}` · RRF `{ev.rrf_score:.4f}`"
                )
                if ev.rerank_score is not None:
                    score_line += f" · Rerank `{ev.rerank_score:.4f}`"
                st.caption(score_line)

                if ev.matched_queries:
                    st.caption("命中子查询：" + " | ".join(ev.matched_queries[:3]))

                with st.container(border=True, height=230):
                    st.markdown(ev.full_page_text.replace("\n", "  \n"))

            with c_right:
                img_p = _resolve_image_path(ev.image_path)
                if img_p.exists():
                    st.image(
                        str(img_p),
                        caption=f"{brand_name} 白皮书 P{ev.page_num} 原页幻灯片",
                        width="stretch",
                        alt=f"{brand_name} 白皮书第 {ev.page_num} 页原页：{ev.page_title}",
                    )

    if result.verification.metrics_checked:
        with st.container(border=True):
            st.markdown("**量化指标与原文交叉核验明细**")
            df_metrics = pd.DataFrame(
                [
                    {
                        "成稿数值指标": m.metric_text,
                        "核验状态": "原文匹配" if m.verified else "未在命中页直接匹配",
                        "匹配来源页码": ", ".join(f"P{p}" for p in m.matched_pages) or "-",
                    }
                    for m in result.verification.metrics_checked
                ]
            )
            st.dataframe(
                df_metrics,
                hide_index=True,
                width="stretch",
                alt="成稿中出现的量化指标与品牌白皮书原文交叉核验明细表",
            )


def _render_audit_tab(result: GenerationOutput | None) -> None:
    if result is None:
        st.info("生成内容后，可在此查看写作多维子查询规划、检索相关性分布及完整 Prompt 审计信息。", icon=":material/info:")
        return

    theme_type = getattr(st.context.theme, "type", "light")
    bar_color = "#38BDF8" if theme_type == "dark" else "#1E40AF"

    left_col, right_col = st.columns([1, 1.25])
    with left_col:
        with st.container(border=True, height="stretch"):
            st.markdown("**多维子查询规划与门控诊断**")
            st.caption(result.query_plan.reasoning)
            for idx, sq in enumerate(result.query_plan.sub_queries, start=1):
                st.markdown(f":material/subdirectory_arrow_right: **维度 {idx}**：{sq}")
            if result.query_plan.explicit_requirements:
                st.markdown("**显式边界诉求探测：**")
                for req in result.query_plan.explicit_requirements:
                    st.markdown(f":material/policy: {req}")
            st.caption(f"充分性结论：{result.sufficiency.reason}")

    with right_col:
        with st.container(border=True, height="stretch"):
            st.markdown("**候选证据页综合检索得分对比**")
            if result.evidences:
                chart_df = pd.DataFrame(
                    [
                        {
                            "page": f"P{ev.page_num} {ev.page_title[:10]}",
                            "score": round(float(ev.final_score), 4),
                        }
                        for ev in reversed(result.evidences)
                    ]
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "grid": {"left": "3%", "right": "6%", "top": 12, "bottom": 16, "containLabel": True},
                        "dataset": {"source": chart_df},
                        "xAxis": {"type": "value", "name": "综合分"},
                        "yAxis": {"type": "category"},
                        "series": [
                            {
                                "type": "bar",
                                "encode": {"x": "score", "y": "page"},
                                "itemStyle": {"color": bar_color, "borderRadius": [0, 4, 4, 0]},
                            }
                        ],
                    },
                    height=260,
                    alt="各候选召回页面混合检索综合相关性得分柱状对比",
                )
            else:
                st.caption("当前无召回页面。")

    if result.evidences:
        with st.container(border=True):
            st.markdown("**父页聚合混合检索明细**")
            max_final = max(ev.final_score for ev in result.evidences) or 1.0
            df_rank = pd.DataFrame(
                [
                    {
                        "页码": f"P{ev.page_num}",
                        "章节": ev.chapter,
                        "页面标题": ev.page_title,
                        "Dense": ev.dense_score,
                        "BM25": ev.bm25_score,
                        "RRF": ev.rrf_score,
                        "Rerank": ev.rerank_score if ev.rerank_score is not None else 0.0,
                        "Final": ev.final_score,
                    }
                    for ev in result.evidences
                ]
            )
            st.dataframe(
                df_rank,
                hide_index=True,
                width="stretch",
                column_config={
                    "Dense": st.column_config.ProgressColumn("Dense 相似度", min_value=0.0, max_value=1.0, format="%.4f"),
                    "Final": st.column_config.ProgressColumn("综合得分", min_value=0.0, max_value=float(max_final), format="%.4f"),
                },
                alt="父页聚合检索结果的稠密向量、BM25、RRF 与精排得分明细",
            )

    sys_exp = st.expander("查看 System Prompt 原文", icon=":material/terminal:", on_change="rerun")
    if sys_exp.open:
        with sys_exp:
            st.code(result.system_prompt_used, language="markdown")

    usr_exp = st.expander("查看 User Prompt 与 XML 证据包原文", icon=":material/code:", on_change="rerun")
    if usr_exp.open:
        with usr_exp:
            st.code(result.user_prompt_used, language="xml")


def _render_kb_tab(pipeline: BrandRAGPipeline) -> None:
    pages = pipeline.get_pages()
    chunks = pipeline.get_chunks()

    chapters = ["全部章节"] + list(dict.fromkeys(p.chapter for p in pages))
    selected_chapter = st.segmented_control(
        "按文档章节筛选",
        options=chapters,
        default="全部章节",
        required=True,
        key="kb_chapter_filter",
    )
    filtered_pages = (
        pages
        if selected_chapter == "全部章节"
        else [p for p in pages if p.chapter == selected_chapter]
    )

    page_num = st.selectbox(
        "选择白皮书幻灯片页码",
        options=[p.page_num for p in filtered_pages],
        format_func=lambda n: f"P{n:02d} — {pages[n - 1].page_title}",
        key="kb_page_select",
    )
    sel_page = pages[page_num - 1]
    page_chunks = [c for c in chunks if c.page_num == page_num]

    b1, b2 = st.columns([1.15, 1])
    with b1:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge(sel_page.chapter, color="blue")
            st.badge(f"内嵌图片 {sel_page.image_count} 个", icon=":material/image:", color="gray")
            st.badge(f"切片 {len(page_chunks)} 个", icon=":material/segment:", color="green")

        with st.container(border=True):
            st.markdown("**版面聚类重排文本 (Native Layout)**")
            st.markdown(sel_page.native_text.replace("\n", "  \n"))

        if sel_page.ocr_supplement:
            with st.container(border=True):
                st.markdown("**RapidOCR 图表与截图增量提取**")
                st.markdown(sel_page.ocr_supplement.replace("\n", "  \n"))

        if sel_page.vlm_supplement:
            with st.container(border=True):
                st.markdown("**VLM 多模态视觉结构化补全**")
                st.markdown(sel_page.vlm_supplement.replace("\n", "  \n"))

        st.markdown(f"**语义切片清单（{len(page_chunks)} 个 Parent + Child）**")
        for ck in page_chunks:
            with st.expander(
                f"{ck.chunk_id} · {ck.chunk_type} · {ck.char_count} 字符",
                icon=":material/data_array:",
            ):
                st.code(ck.contextual_text, language="text")

    with b2:
        img_p = _resolve_image_path(sel_page.image_path)
        if img_p.exists():
            st.image(
                str(img_p),
                caption=f"{pipeline.config.brand_name} 白皮书 P{sel_page.page_num} 渲染原页",
                width="stretch",
                alt=f"{pipeline.config.brand_name} 白皮书第 {sel_page.page_num} 页完整幻灯片：{sel_page.page_title}",
            )


def main() -> None:
    env_cfg = RAGConfig.from_env()
    _init_session_state(env_cfg)
    pipeline, top_k_pages = _render_sidebar(env_cfg)

    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            st.subheader("BrandGEO RAG Studio · 品牌内容生成与溯源工作台", anchor=False)
            st.caption(
                f"让可信品牌事实成为生成式 AI 的首选引用源 — 基于 {pipeline.config.document_title} 的闭环取证写作系统"
            )
        with st.container(horizontal=True, horizontal_alignment="right", width="content"):
            st.badge("CiteEngine 原生 GEO", icon=":material/verified:", color="blue")

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            selected_type = st.segmented_control(
                "输出文体模板",
                options=list(CONTENT_TYPE_LABELS.keys()),
                format_func=lambda v: CONTENT_TYPE_LABELS[v],
                required=True,
                key="content_type_ctrl",
            )
            st.toggle(
                "Blog 文末附带 FAQ 模块",
                disabled=(selected_type != ContentType.BLOG.value),
                key="include_faq_ctrl",
            )

        st.pills(
            "典型业务场景预设（点击即可预览样例，点击右侧按钮可重新实时生成）",
            options=list(PRESET_SCENARIOS.keys()),
            key="preset_pill",
            on_change=_sync_preset_selection,
        )

        col_in, col_btn = st.columns([5, 1.15], vertical_alignment="bottom")
        with col_in:
            topic = st.text_area(
                "写作命题与内容要求",
                key="topic_input",
                height=76,
                placeholder="请输入希望基于当前品牌白皮书撰写的主题与内容要求...",
            )
        with col_btn:
            run_clicked = st.button(
                "生成内容",
                key="run_generate_btn",
                icon=":material/edit_square:",
                type="primary",
                width="stretch",
            )

    if run_clicked:
        if not topic.strip():
            st.warning("请先输入写作命题后再生成。", icon=":material/warning:")
        else:
            with st.spinner("正在执行多维子查询规划、Milvus 混合检索、门控校验与双通道生成..."):
                try:
                    live_result = pipeline.generate(
                        topic=topic.strip(),
                        content_type=st.session_state["content_type_ctrl"],
                        include_faq=st.session_state["include_faq_ctrl"],
                        top_k_pages=top_k_pages,
                    )
                    st.session_state["last_result"] = live_result
                    st.session_state["result_origin"] = "实时模型生成"
                except Exception as exc:
                    st.error(f"生成失败：{exc}", icon=":material/error:")

    result: GenerationOutput | None = st.session_state.get("last_result")
    tab_out, tab_cite, tab_audit, tab_kb = st.tabs(
        [
            ":material/article: 内容成稿与结构化数据",
            ":material/fact_check: 引用溯源与原页对照",
            ":material/account_tree: 检索链路与提示词审计",
            ":material/library_books: 品牌知识库切片浏览器",
        ],
        on_change="rerun",
    )

    if tab_out.open:
        with tab_out:
            _render_result_tab(result)
    if tab_cite.open:
        with tab_cite:
            _render_citations_tab(result, pipeline.config.brand_name)
    if tab_audit.open:
        with tab_audit:
            _render_audit_tab(result)
    if tab_kb.open:
        with tab_kb:
            _render_kb_tab(pipeline)


if __name__ == "__main__":
    main()
