# BrandGEO RAG Studio

![Python](https://img.shields.io/badge/Python-3.11%2B-1E40AF?style=flat-square)
![Milvus](https://img.shields.io/badge/VectorDB-Milvus%202.5-0284C7?style=flat-square)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-1E40AF?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-059669?style=flat-square)

> **Citation-Grounded Brand Content & Generative Engine Optimization (GEO) RAG Studio** — Dual-Channel Markdown + Schema.org JSON-LD with Slide-Level Visual Provenance.

基于 **RAG（检索增强生成）** 的通用可溯源品牌内容生成与 GEO（Generative Engine Optimization，生成式引擎优化）双通道交付系统。

系统内置程序化合成的 **16 页《星澜智寻（NovaPulse）CiteEngine 原生 GEO 品宣白皮书》** 作为开箱即用示范知识库，同时支持在 Streamlit 工作台侧边栏一键上传**任意自有品牌 PDF 画册**并动态切换品牌名称与文档标题，实现 **官网 Blog（含可选 FAQ）、FAQ 问答集、品牌介绍、产品方案** 的高质量合规成文，并同步输出 **人读 Markdown + AI 读 Schema.org JSON-LD** 双通道产物与 **PDF 原页高清截图级引用溯源**。

---

## 核心特性

- **通用多品牌 PDF 适配**：内置 NovaPulse 16 页 16:9 示范画册，同时支持通过 Streamlit 侧边栏上传自有品牌 `.pdf` 文件，自动完成版面解析、RapidOCR 补全、切片与 Milvus/BM25 索引重建。
- **Slide-Aware 双层语义切分**：基于 PyMuPDF `get_text("dict")` 坐标聚类与 XY-Cut 分栏切分，构建 `Parent（整页）+ Child（卡片）` 双层索引，避免多栏排版串行与断章取义。
- **多路混合检索与父页聚合**：`WritingQueryPlanner` 多维子查询规划 + Milvus 稠密向量检索 + Jieba 领域词典 BM25 稀疏检索 + `RRF (k=60)` 倒数秩融合 + 可选 `BAAI/bge-reranker-v2-m3` 精排，并回溯聚合为完整证据页。
- **三道防幻觉门控闭环**：
  1. **事前门控（`HybridRetriever.evaluate_sufficiency`）**：`SUFFICIENT` / `PARTIAL` / `INSUFFICIENT` 三级判定，缺失细节自动注入边界声明，超纲/无依据命题直接拦截拒答。
  2. **事中锚定（`WRITER_SYSTEM_PROMPT` + `<evidence_pack>`）**：封闭世界假设约束，严格保留原文数值与单位，保护未具名客户实体，强制句级 `[Pxx]` 白名单引用。
  3. **事后核验（`GroundingVerifier`）**：自动检测幽灵页码、交叉比对百分比/倍数/金额/排名等量化指标，并在工作台与 PDF 原页截图并排核查。
- **人读与 AI 读双通道输出**：同步产出 GitHub Flavored Markdown 成稿与配套 `Schema.org`（`BlogPosting` / `FAQPage` / `Organization` / `Product`）JSON-LD 结构化数据。

---

## 快速开始（Quick Start）

### 1. 环境准备与依赖安装

本项目推荐使用 Python 3.11+ 与 [`uv`](https://docs.astral.sh/uv/)（或标准 `pip`）管理依赖：

```bash
# 方式 A：使用 uv（推荐）
uv sync

# 方式 B：使用标准 pip
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

### 2. 配置 SiliconFlow（硅基流动）环境变量

复制 `.env.example` 为 `.env`，并填入你的 `LLM_API_KEY`（默认预置硅基流动 `deepseek-ai/DeepSeek-V3` + `BAAI/bge-m3` + `Qwen/Qwen2.5-VL-72B-Instruct` + `BAAI/bge-reranker-v2-m3`）：

```bash
cp .env.example .env
# 编辑 .env，填入：
# LLM_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
```

可选品牌与文档元数据环境变量（已在 `.env.example` 中提供示例）：

```env
BRAND_NAME=星澜智寻（NovaPulse）
BRAND_URL=https://novapulse.example.com
BRAND_EMAIL=hello@novapulse.example.com
DOCUMENT_TITLE=星澜智寻（NovaPulse）CiteEngine 原生 GEO 品宣白皮书
PDF_PATH=./data/novapulse_brochure.pdf
MILVUS_LITE_PATH=./data/index/brand_milvus.db
MILVUS_COLLECTION=brand_rag_chunks
```

> **无 Key 本地离线运行说明**：未配置 `LLM_API_KEY` 时，系统自动切换至本地 `FastEmbed (BAAI/bge-small-zh-v1.5)` / Hash 向量回退与 `RapidOCR`，可完整运行 PDF 解析、切片、Milvus 建库、混合检索、三级充分性门控与自动化测试；配置 API Key 后即可启用 `BAAI/bge-m3`、`DeepSeek-V3` 生成与 `Qwen2.5-VL` 图表识图增强。

### 3. 启动向量数据库（Docker Milvus Standalone + 平滑本地回退）

```bash
# 启动 Docker 版 Milvus Standalone（容器名: brand-geo-milvus-standalone）
docker compose up -d

# 确认 Milvus 健康状态（返回 OK 即就绪）
curl -sf http://localhost:9091/healthz
```

> 若在未安装或未启动 Docker 的环境运行，系统会在约 1.2 秒内自动平滑回退至 **Milvus Lite** 本地单文件数据库（`./data/index/brand_milvus.db`），无需修改代码即可开箱使用。

### 4. 解析建库与运行（CLI & Streamlit 工作台）

```bash
# 1）解析 16 页示范白皮书并构建 Milvus + Jieba-BM25 混合索引
uv run python cli.py ingest --force

# 2）生成标准 Blog（含 FAQ、JSON-LD Schema 与审计 Trace）
uv run python cli.py generate \
  --type blog \
  --topic "请基于星澜智寻（NovaPulse）品宣白皮书，生成一篇官网 Blog，主题是：为什么中国出海品牌需要进行 GEO 优化？" \
  --out outputs/blog_china_outbound_geo

# 3）生成产品技术方案介绍（不含 FAQ）
uv run python cli.py generate \
  --type product_intro \
  --topic "请系统介绍星澜智寻（NovaPulse）CiteEngine 原生 GEO 的核心技术体系、四大核心模块及 CiteRadar 全链路监控优势" \
  --no-faq \
  --out outputs/product_intro_geo_demo

# 4）一键生成全套演示输出（标准 Blog + 部分支撑边界演示 + 超纲拒答演示）
uv run python cli.py demo-suite

# 5）启动 Streamlit 可视化工作台（支持上传自有品牌 PDF 与原页截图并排核查）
uv run streamlit run app.py
```

### 5. 运行自动化测试

```bash
uv run pytest tests/test_rag_pipeline.py -v
```

---

## 系统整体架构

系统采用 **离线知识精加工（Ingest） + 在线多路检索、三道防线门控与双通道成文（Generation）** 的模块化架构：

```mermaid
flowchart TD
    subgraph Offline["离线知识库构建链路 (Ingest Pipeline)"]
        PDF["品牌 PDF 画册 (默认 NovaPulse 16 页 / 自定义上传)"] --> Parser["版面感知解析器 BrochurePDFParser (XY-Cut + 截图渲染)"]
        Parser --> Enrich["图表文字补全 (RapidOCR + 可选 Qwen2.5-VL)"]
        Enrich --> Chunker["Slide-Aware 双层语义切分 (Parent 页级 + Child 卡片级)"]
        Chunker --> Embed["向量适配器 (BAAI/bge-m3 / FastEmbed / Hash)"]
        Chunker --> Jieba["领域词典分词 + 常见笔误归一化 (Jieba)"]
        Embed --> Milvus["Milvus 向量库 (Docker brand-geo-milvus-standalone / Milvus Lite)"]
        Jieba --> BM25["BM25Okapi 稀疏检索索引"]
    end

    subgraph Online["在线写作与三道防线链路 (Online Pipeline)"]
        Input["用户输入: 文体模板 + 写作主题"] --> Planner["多维子查询分解与边界探测 (WritingQueryPlanner)"]
        Planner --> Dense["Milvus 稠密向量检索"]
        Planner --> Sparse["BM25 关键词检索"]
        Milvus -.-> Dense
        BM25 -.-> Sparse
        Dense --> Fusion["RRF 融合 + BGE Reranker + 父页聚合"]
        Sparse --> Fusion
        Fusion --> Gate1{"防线一: 三级充分性门控"}
        Gate1 -- "INSUFFICIENT" --> Refuse["结构化零幻觉拒答说明"]
        Gate1 -- "PARTIAL / SUFFICIENT" --> Gate2["防线二: XML 证据包 + 封闭世界 Prompt"]
        Gate2 --> Writer["DeepSeek-V3 生成 (Markdown 人读 + JSON-LD AI读)"]
        Writer --> Gate3["防线三: GroundingVerifier 页码与数值核验"]
        Gate3 --> Deliver["Streamlit 原页对照工作台 / CLI 导出交付"]
    end
```

### 核心工程目录结构

```text
├── .streamlit/config.toml        # NovaPulse 深海靛蓝 + 电光青双主题与字体配置
├── app.py                        # Streamlit 交互工作台（自定义 PDF 上传 + 双通道视图 + 原页对照 + 审计）
├── cli.py                        # CLI 命令行入口（ingest / generate / demo-suite）
├── docker-compose.yml            # Docker Milvus Standalone 单容器编排（brand-geo-milvus-standalone）
├── scripts/
│   └── build_sample_assets.py    # 合成虚构品牌 NovaPulse 16 页 PDF 白皮书与双版透明 Logo
├── data/
│   └── novapulse_brochure.pdf    # 内置 16 页合成示范白皮书（含可提取中文文本层与内嵌图表）
├── src/
│   ├── config.py                 # 配置中心（品牌元数据、SiliconFlow 参数与运行时覆盖）
│   ├── models.py                 # Pydantic 强类型数据模型
│   ├── parser/
│   │   ├── pdf_parser.py         # BrochurePDFParser：XY-Cut 分栏重排、原页渲染与 OCR/VLM 补全
│   │   └── chunker.py            # SlideHierarchicalChunker：Parent + Child 双层切分
│   ├── indexing/
│   │   ├── embedder.py           # 多级向量适配器（SiliconFlow API / FastEmbed / Hash）
│   │   ├── milvus_store.py       # Milvus Standalone -> Milvus Lite -> Numpy 三级存储封装
│   │   └── bm25_store.py         # Jieba 领域词典分词 + 错别字归一化 + BM25Okapi
│   ├── retrieval/
│   │   ├── query_planner.py      # 多维子查询规划器与未披露细节探测
│   │   └── hybrid_retriever.py   # 混合检索 + RRF + Reranker + 三级充分性门控
│   ├── generation/
│   │   ├── prompts.py            # 可审计 Prompt 模板与 4 种文体规范
│   │   ├── context_builder.py    # <evidence_pack><source> XML 上下文构建器
│   │   ├── writer.py             # 受限成文引擎与 Schema.org JSON-LD 生成器
│   │   └── verifier.py           # GroundingVerifier：[Pxx] 页码白名单与量化指标核验器
│   └── pipeline.py               # 端到端编排器 BrandRAGPipeline
├── outputs/                      # 示例生成产物（.md / .schema.json / .trace.json）
└── tests/
    └── test_rag_pipeline.py      # 自动化单元、UI 与开源安全卫生测试
```

---

## 三道防幻觉门控与原页级溯源

1. **检索充分性三级门控（`SUFFICIENT` / `PARTIAL` / `INSUFFICIENT`）**
   - **`SUFFICIENT`**：垂域匹配且关键维度均在检索证据中有原文支撑，正常进入双通道成文。
   - **`PARTIAL`**：例如询问商业合作模式同时追问手册未披露的“具体年度订阅报价数字”，系统仅基于已证实事实撰写，并在文末自动声明资料边界，绝不编造价格或 SLA 赔付比例。
   - **`INSUFFICIENT`**：例如询问与品牌知识库无关的“自动驾驶车载芯片流片良率优化案例”，门控直接拦截并返回结构化拒答与可支持范围建议，不调用 LLM 自由推演。
2. **XML 证据包隔离与实体保护**
   - 上下文以 `<evidence_pack document="...">` 与 `<source id="S1" page="Pxx" ...>` 封装，强制模型在白名单页码内执行句级 `[Pxx]` 标注，并对白皮书中未具名的匿名案例保持匿名泛称。
3. **后置自动核验与原页截图对照**
   - `GroundingVerifier` 解析正文全部 `[Pxx]` 角标并拦截幽灵页码（如 `[P99]`），同时抽取百分比、倍数、金额与排名等量化指标与命中的原页文本交叉比对。
   - 全部 `image_path` 均以相对路径（如 `data/parsed/page_images/page_01.png`）持久化，工作台支持点击任意引用页码并排查看高清原页截图。

---

## 内置合成基准画册与跨平台可移植性

- **可复现合成示范资产**：内置 `data/novapulse_brochure.pdf` 与 `static/brand_logo_*.png` 均由 [`scripts/build_sample_assets.py`](scripts/build_sample_assets.py) 程序化合成（覆盖章节过渡页、三栏/四宫格多栏 XY-Cut、内嵌图表 RapidOCR 识别与未披露边界条件），全部品牌、人物、域名与案例均为虚构示例数据，方便开箱测试与二次开发。
- **跨机器路径可移植**：`BrochurePDFParser` 对工作区内的页面截图自动写入相对 POSIX 路径，`data/parsed/pages.json` 与 `outputs/*.trace.json` 不含宿主机绝对路径。
- **工程安全与卫生自检**：`tests/test_rag_pipeline.py` 内置 `test_repository_secret_and_path_hygiene`，自动校验 `.gitignore` 密钥隔离与相对路径规范。

## 接入自有品牌 PDF 指南

1. **方式一（Streamlit 交互工作台）**：启动 `streamlit run app.py` 后，在左侧边栏上传自定义品牌 `.pdf` 并修改品牌名称与文档标题，点击重建索引即可切换知识库。
2. **方式二（CLI / `.env` 配置）**：在 `.env` 中配置 `BRAND_NAME`、`BRAND_URL`、`BRAND_EMAIL`、`DOCUMENT_TITLE` 与 `PDF_PATH` 后运行 `uv run python cli.py ingest --force`。

## 开源许可（MIT License）

本项目基于 [MIT License](LICENSE) 开源发布。
