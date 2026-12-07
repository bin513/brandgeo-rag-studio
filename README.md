# BrandGEO RAG Studio

![Python](https://img.shields.io/badge/Python-3.11%2B-1E40AF?style=flat-square)
![FastAPI](https://img.shields.io/badge/API-FastAPI%20ASGI-059669?style=flat-square)
![Milvus](https://img.shields.io/badge/VectorDB-Milvus%202.5-0284C7?style=flat-square)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-1E40AF?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-059669?style=flat-square)

> **Citation-Grounded Brand Content & Generative Engine Optimization (GEO) RAG Studio** — Production Multi-Tenant Async Microservice + CLI & Streamlit Studio with Dual-Channel Markdown + Schema.org JSON-LD and Slide-Level Visual Provenance.

基于 **RAG（检索增强生成）** 的生产级多租户异步品牌内容生成与 GEO（Generative Engine Optimization，生成式引擎优化）双通道交付系统。

系统提供 **FastAPI 异步微服务网关 + CLI 命令行 + Streamlit 可视化工作台** 三位一体交付形态：内置程序化合成的 **16 页《星澜智寻（NovaPulse）CiteEngine 原生 GEO 品宣白皮书》** 作为开箱即用示范知识库，支持按 `tenant_id + workspace_id` 两级硬隔离上传自有品牌 PDF 画册，实现 **官网 Blog（含可选 FAQ）、FAQ 问答集、品牌介绍、产品方案** 的高质量合规成文，并同步输出 **人读 Markdown + AI 读 Schema.org JSON-LD** 双通道产物、**SSE 分型流式推送** 与 **PDF 原页高清截图级引用溯源**。

---

## 核心特性

- **生产级多租户异步微服务网关（FastAPI + 纯 ASGI 中间件）**：
  - 全链路 `X-Request-ID` 追踪与 `brandgeo.telemetry` 脱敏单行 JSON 结构化日志（自动遮蔽 `X-API-Key` 与长正文）。
  - 流式请求体限额（`BodySizeLimitASGIMiddleware`）与基于 `tenant_id` 的分布式/内存令牌桶限流（`TenantRateLimitASGIMiddleware`）。
  - HMAC-SHA256 加盐常量时间 `X-API-Key` 鉴权，严格校验 `tenant_id` / `workspace_id` / `doc_id` / `task_id` 合法性并拦截跨租户越权（403/404）与 Milvus 过滤表达式注入。
- **双模异步队列、`spawn` 进程池隔离与拓扑保护**：
  - `arq` + Redis / 进程内 SQLite WAL 队列（`InProcessTaskQueue`）双模无缝切换；支持 `TASK_TIMEOUT_SECONDS` 超时强停与僵尸任务自动恢复。
  - **Milvus Lite 拓扑保护**：当配置了 `REDIS_URL` 但底层处于单文件 `Milvus Lite` 模式时，自动触发拓扑保护并强制回退至进程内队列，并在 `/readyz` 暴露 `topology_guard_triggered=true`，防止多进程争抢单文件锁。
  - PDF 解析、RapidOCR 与切分运行于独立 `spawn` 进程池（`ParseProcessPool`），限制 BLAS 线程数以保护主事件循环并发与内存上限。
- **出口韧性护栏与 SSE 分型流控制**：
  - 上游 LLM / Reranker / Embedding 调用统一经过 `OutboundCallGuard`（并发信号量 + 指数退避抖动重试 + `CircuitBreaker` 熔断器），区分 4xx 客户端错误（不重试）与 429/5xx/超时（退避重试与熔断 `503` 保护）。
  - `/api/v1/generate/stream` 按 `stage -> gate -> delta -> schema -> verification -> done` 推送分型 SSE 事件，并在客户端断连时立即回收生成信号量。
- **通用多品牌 PDF 适配与 Slide-Aware 双层语义切分**：基于 PyMuPDF `get_text("dict")` 坐标聚类与 XY-Cut 分栏切分，构建 `Parent（整页）+ Child（卡片）` 双层索引，避免多栏排版串行与断章取义。
- **多路混合检索与三道防幻觉门控闭环**：
  1. **事前门控（`HybridRetriever.evaluate_sufficiency`）**：`SUFFICIENT` / `PARTIAL` / `INSUFFICIENT` 三级判定，`INSUFFICIENT` 在服务端直接短路拒答（0 次 LLM 调用），`PARTIAL` 自动注入边界声明。
  2. **事中锚定（`WRITER_SYSTEM_PROMPT` + `<evidence_pack>`）**：封闭世界假设约束，严格保留原文数值与单位，保护未具名客户实体，强制句级 `[Pxx]` 白名单引用。
  3. **事后核验（`GroundingVerifier`）**：自动检测幽灵页码、交叉比对百分比/倍数/金额/排名等量化指标，并输出 `Schema.org`（`BlogPosting` / `FAQPage` / `Organization` / `Product`）JSON-LD 结构化数据与原页截图对照。

---

## 生产级异步微服务架构

```mermaid
flowchart TD
    Client["客户端 (curl / SDK / Web App)"] --> MW1["RequestContextASGIMiddleware<br/>(X-Request-ID 注入 + contextvars 脱敏日志)"]
    MW1 --> MW2["CORSMiddleware + TenantRateLimitASGIMiddleware<br/>(基于 tenant_id 令牌桶限流)"]
    MW2 --> MW3["BodySizeLimitASGIMiddleware<br/>(流式请求体上限保护)"]
    MW3 --> Auth["TenantKeyResolver<br/>(HMAC-SHA256 加盐 X-API-Key 鉴权)"]

    Auth --> RouterWS["/api/v1/workspaces & /api/v1/metrics<br/>(tenant_id + workspace_id 两级硬隔离)"]
    Auth --> RouterDoc["/api/v1/documents/upload & /api/v1/tasks/{task_id}<br/>(4 层流式 PDF 校验 + SHA-256 幂等复用)"]
    Auth --> RouterGen["/api/v1/generate & /api/v1/generate/stream<br/>(同步交付 & SSE 分型流 + 断连信号量回收)"]

    RouterDoc --> QueueChoice{"双模任务队列 + Milvus Lite 拓扑保护<br/>(build_task_queue)"}
    QueueChoice -- "Standalone + REDIS_URL 正常" --> ArqQueue["ArqRedisTaskQueue<br/>(Redis + arq Worker)"]
    QueueChoice -- "无 Redis 或 Milvus Lite 触发拓扑保护" --> LocalQueue["InProcessTaskQueue<br/>(SQLite WAL + asyncio.Queue + TASK_TIMEOUT)"]

    ArqQueue --> SpawnPool["ParseProcessPool (spawn 进程池隔离)<br/>(BrochurePDFParser + RapidOCR + XY-Cut 切分)"]
    LocalQueue --> SpawnPool

    SpawnPool --> Storage[("SQLite WAL 元数据/审计日志<br/>+ Milvus 租户过滤隔离<br/>+ Per-Workspace BM25")]

    RouterGen --> Retrieve["HybridRetriever<br/>(Milvus 稠密 + BM25 稀疏 + RRF + Reranker)"]
    Storage -.-> Retrieve
    Retrieve --> Gate{"防线一: 三级充分性门控"}
    Gate -- "INSUFFICIENT (零 LLM 调用短路)" --> Refusal["结构化拒答 + 审计落盘"]
    Gate -- "PARTIAL / SUFFICIENT" --> Guard["生成信号量 + OutboundCallGuard<br/>(出口并发限流 + 抖动重试 + CircuitBreaker 熔断)"]
    Guard --> LLM["DeepSeek-V3 / 上游模型<br/>(防线二 XML 证据包约束)"]
    LLM --> Verifier["防线三: GroundingVerifier + JSON-LD + 原页溯源"]
```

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

### 2. 配置 SiliconFlow（硅基流动）与微服务环境变量

复制 `.env.example` 为 `.env`，并填入你的 `LLM_API_KEY`（默认预置硅基流动 `deepseek-ai/DeepSeek-V3` + `BAAI/bge-m3` + `Qwen/Qwen2.5-VL-72B-Instruct` + `BAAI/bge-reranker-v2-m3`）：

```bash
cp .env.example .env
# 编辑 .env，填入：
# LLM_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
```

`.env.example` 中已提供完整的多租户网关、品牌元数据、并发韧性与任务调度默认值：

```env
# 品牌与文档元数据（可选）
BRAND_NAME=星澜智寻（NovaPulse）
BRAND_URL=https://novapulse.example.com
BRAND_EMAIL=hello@novapulse.example.com
DOCUMENT_TITLE=星澜智寻（NovaPulse）CiteEngine 原生 GEO 品宣白皮书
PDF_PATH=./data/novapulse_brochure.pdf
MILVUS_LITE_PATH=./data/index/brand_milvus.db
MILVUS_COLLECTION=brand_rag_chunks

# FastAPI 多租户微服务网关与韧性配置
TENANT_API_KEYS=default:bgk_dev_default_2026
ALLOW_DEV_DEFAULT_KEY=true
MAX_PDF_PAGES=200
MAX_UPLOAD_MB=50
REDIS_URL=
CORS_ORIGINS=http://localhost:8501,http://localhost:3000
RATE_LIMIT_RPM=60
RATE_LIMIT_BURST=20
SQLITE_DB_PATH=./data/runtime/brandgeo.sqlite3
TENANTS_ROOT_DIR=./data/tenants
TASK_TIMEOUT_SECONDS=300
UPSTREAM_TIMEOUT_SECONDS=60
UPSTREAM_MAX_RETRIES=3
CIRCUIT_BREAKER_THRESHOLD=5
CIRCUIT_BREAKER_RECOVERY_SECONDS=30
MAX_CONCURRENT_GENERATIONS=4
```

> **无 Key 本地离线运行说明**：未配置 `LLM_API_KEY` 时，系统自动切换至本地 `FastEmbed (BAAI/bge-small-zh-v1.5)` / Hash 向量回退与 `RapidOCR`，可完整运行 PDF 解析、切片、Milvus 建库、混合检索、三级充分性门控、FastAPI 微服务与全套离线自动化测试；配置 API Key 后即可启用 `BAAI/bge-m3`、`DeepSeek-V3` 生成与 `Qwen2.5-VL` 图表识图增强。

### 3. 启动服务（Docker 编排 & 本地直启）

#### 方式 A：Docker Compose 一键编排

```bash
# 1）默认模式：启动 Milvus Standalone + FastAPI 微服务（使用进程内队列）
docker compose up -d

# 2）生产队列模式：额外拉起 Redis 与独立 arq Worker（--profile prod-queue）
docker compose --profile prod-queue up -d

# 确认 Milvus 与 API 健康状态
curl -sf http://localhost:9091/healthz
curl -sf http://localhost:8000/healthz
```

> 若在未启动 Docker 的环境本地运行，系统会在约 1.2 秒内自动平滑回退至 **Milvus Lite** 本地单文件数据库（`./data/index/brand_milvus.db`）；此时即使设置了 `REDIS_URL`，拓扑保护也会自动将其回退到进程内队列并在 `/readyz` 提示 `topology_guard_triggered: true`。

#### 方式 B：本地直启 FastAPI 微服务与 arq Worker

```bash
# 启动 FastAPI ASGI 微服务（监听 8000 端口）
uv run uvicorn api_server:app --host 0.0.0.0 --port 8000

# 如需独立 Redis 队列 Worker（在配置 REDIS_URL 且使用 Milvus Standalone 时）
uv run arq src.services.task_queue.WorkerSettings
```

### 4. API 完整调用示例（`curl` & SSE 流式）

以下示例统一使用默认开发租户密钥 `bgk_dev_default_2026`（`tenant_id=default`）：

```bash
export API_BASE="http://localhost:8000"
export API_KEY="bgk_dev_default_2026"

# 1）健康与就绪探针（免鉴权）
curl -s "${API_BASE}/healthz" | python3 -m json.tool
curl -s "${API_BASE}/readyz" | python3 -m json.tool

# 2）创建租户工作空间（tenant_id + workspace_id 两级隔离）
curl -s -X POST "${API_BASE}/api/v1/workspaces" \
  -H "X-API-Key: ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "workspace_id": "novapulse_demo",
    "name": "NovaPulse GEO Demo",
    "brand_name": "星澜智寻（NovaPulse）",
    "brand_url": "https://novapulse.example.com",
    "brand_email": "hello@novapulse.example.com",
    "document_title": "星澜智寻（NovaPulse）CiteEngine 原生 GEO 品宣白皮书"
  }' | python3 -m json.tool

# 3）上传品牌 PDF 并触发异步解析任务（返回 202 Accepted 与 task_id / doc_id）
curl -s -X POST "${API_BASE}/api/v1/documents/upload" \
  -H "X-API-Key: ${API_KEY}" \
  -F "workspace_id=novapulse_demo" \
  -F "force=false" \
  -F "file=@data/novapulse_brochure.pdf" | python3 -m json.tool

# 4）轮询异步解析任务进度（将 <TASK_ID> 替换为上一步返回的 task_id）
curl -s "${API_BASE}/api/v1/tasks/<TASK_ID>" \
  -H "X-API-Key: ${API_KEY}" | python3 -m json.tool

# 5）同步生成双通道内容（Markdown + Schema.org JSON-LD + 原页溯源核验）
curl -s -X POST "${API_BASE}/api/v1/generate" \
  -H "X-API-Key: ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "workspace_id": "novapulse_demo",
    "topic": "请系统介绍星澜智寻（NovaPulse）CiteEngine 原生 GEO 的核心技术体系与量化效果",
    "content_type": "blog",
    "include_faq": true,
    "top_k_pages": 10
  }' | python3 -m json.tool

# 6）SSE 分型流式生成（依次输出 stage -> gate -> delta -> schema -> verification -> done；异常时推送 error）
curl -N -X POST "${API_BASE}/api/v1/generate/stream" \
  -H "X-API-Key: ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "workspace_id": "novapulse_demo",
    "topic": "为什么中国出海品牌需要进行 GEO 优化？",
    "content_type": "blog",
    "include_faq": true
  }'

# 7）查询当前租户的持久化可观测性指标（文档/任务状态、门控分布、核验通过率、分阶段耗时、Token 统计）
curl -s "${API_BASE}/api/v1/metrics" \
  -H "X-API-Key: ${API_KEY}" | python3 -m json.tool
```

### 5. CLI 命令行与 Streamlit 工作台（本地单机交互）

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

### 6. 运行自动化测试

```bash
# 1）核心 RAG 流水线、解析切分、门控与安全卫生测试
uv run pytest tests/test_rag_pipeline.py -v

# 2）多租户 API 网关基础功能、上传幂等与 SSE 清洗测试
uv run pytest tests/test_api_module1.py -v

# 3）生产级微服务全量离线测试（IDOR/注入拦截、双模队列与拓扑保护、重试熔断、断连回收、脱敏日志与指标）
uv run pytest tests/test_api_production.py -v
```

---

## 核心工程目录结构

```text
├── .env.example                  # 环境变量模板（含 SiliconFlow、多租户网关与韧性调度参数）
├── .streamlit/config.toml        # NovaPulse 深海靛蓝 + 电光青双主题与字体配置
├── Dockerfile                    # 生产级 API / Worker 镜像构建文件（非 root 运行 + 健康探针）
├── docker-compose.yml            # Milvus Standalone + API + --profile prod-queue (Redis & arq Worker)
├── pyproject.toml                # 工程元数据（v0.2.0）、依赖与 pytest-asyncio 配置
├── requirements.txt              # pip 兼容依赖锁定清单
├── api_server.py                 # FastAPI ASGI 微服务入口与全局异常处理
├── app.py                        # Streamlit 交互工作台（自定义 PDF 上传 + 双通道视图 + 原页对照 + 审计）
├── cli.py                        # CLI 命令行入口（ingest / generate / demo-suite）
├── scripts/
│   └── build_sample_assets.py    # 合成虚构品牌 NovaPulse 16 页 PDF 白皮书与双版透明 Logo
├── data/
│   └── novapulse_brochure.pdf    # 内置 16 页合成示范白皮书（含可提取中文文本层与内嵌图表）
├── src/
│   ├── config.py                 # 全局配置中心（品牌元数据、两级隔离 scoped_copy、韧性与超时配置）
│   ├── models.py                 # Pydantic 强类型数据模型
│   ├── pipeline.py               # 端到端编排器 BrandRAGPipeline
│   ├── api/
│   │   ├── auth.py               # HMAC-SHA256 加盐 API Key 鉴权与内存缓存解析器
│   │   ├── db.py                 # SQLite WAL 异步管理器（工作空间/文档/任务/审计与租户指标聚合）
│   │   ├── deps.py               # FastAPI 依赖注入与跨租户 IDOR 越权拦截
│   │   ├── logging_utils.py      # contextvars 上下文绑定与脱敏单行 JSON 结构化日志
│   │   ├── middleware.py         # 纯 ASGI 中间件链（X-Request-ID / 流式体限额 / 租户令牌桶限流）
│   │   ├── schemas.py            # API 请求/响应与租户指标 Pydantic Schema
│   │   ├── state.py              # AppState 生命周期、僵尸任务恢复、双模队列与出口熔断器初始化
│   │   └── routers/              # health / workspaces / documents / tasks / generate / metrics 路由
│   ├── services/
│   │   ├── parse_worker.py       # 基于 spawn 上下文的 PDF 解析隔离进程池
│   │   ├── resilience.py         # OutboundCallGuard（信号量 + 退避抖动重试）与 CircuitBreaker 熔断器
│   │   └── task_queue.py         # InProcessTaskQueue / ArqRedisTaskQueue 双模队列与 Milvus Lite 拓扑保护
│   ├── parser/
│   │   ├── pdf_parser.py         # BrochurePDFParser：XY-Cut 分栏重排、原页渲染与 OCR/VLM 补全
│   │   └── chunker.py            # SlideHierarchicalChunker：Parent + Child 双层切分
│   ├── indexing/
│   │   ├── embedder.py           # 多级向量适配器（SiliconFlow API + 出口韧性保护 / FastEmbed / Hash）
│   │   ├── milvus_store.py       # Milvus Standalone -> Milvus Lite -> Numpy 三级存储与安全过滤隔离
│   │   └── bm25_store.py         # Jieba 领域词典分词 + 错别字归一化 + BM25Okapi
│   ├── retrieval/
│   │   ├── query_planner.py      # 多维子查询规划器与未披露细节探测
│   │   └── hybrid_retriever.py   # 混合检索 + RRF + Reranker + 三级充分性门控
│   └── generation/
│       ├── prompts.py            # 可审计 Prompt 模板与 4 种文体规范
│       ├── context_builder.py    # <evidence_pack><source> XML 上下文构建器
│       ├── writer.py             # 受限成文引擎与 Schema.org JSON-LD 生成器
│       └── verifier.py           # GroundingVerifier：[Pxx] 页码白名单与量化指标核验器
├── outputs/                      # 示例生成产物（.md / .schema.json / .trace.json）
└── tests/
    ├── test_rag_pipeline.py      # 核心 RAG 流水线、UI 与开源安全卫生测试
    ├── test_api_module1.py       # 多租户 API 网关基础、存储、流式清洗与并发安全测试
    └── test_api_production.py    # 生产级微服务安全、双模队列、拓扑保护、熔断重试与可观测性测试
```

---

## 三道防幻觉门控与原页级溯源

1. **检索充分性三级门控（`SUFFICIENT` / `PARTIAL` / `INSUFFICIENT`）**
   - **`SUFFICIENT`**：垂域匹配且关键维度均在检索证据中有原文支撑，正常进入双通道成文。
   - **`PARTIAL`**：例如询问商业合作模式同时追问手册未披露的“具体年度订阅报价数字”，系统仅基于已证实事实撰写，并在文末自动声明资料边界，绝不编造价格或 SLA 赔付比例。
   - **`INSUFFICIENT`**：例如询问与品牌知识库无关的“自动驾驶车载芯片流片良率优化案例”，门控在路由层直接硬短路返回结构化拒答与可支持范围建议，**0 次调用 LLM**。
2. **XML 证据包隔离与实体保护**
   - 上下文以 `<evidence_pack document="...">` 与 `<source id="S1" page="Pxx" ...>` 封装，强制模型在白名单页码内执行句级 `[Pxx]` 标注，并对白皮书中未具名的匿名案例保持匿名泛称。
3. **后置自动核验与原页截图对照**
   - `GroundingVerifier` 解析正文全部 `[Pxx]` 角标并拦截幽灵页码（如 `[P99]`），同时抽取百分比、倍数、金额与排名等量化指标与命中的原页文本交叉比对。
   - 全部 `image_path` 均以相对路径（如 `data/parsed/page_images/page_01.png`）持久化，工作台支持点击任意引用页码并排查看高清原页截图；API 模式下通过受保护的 `/api/v1/documents/{doc_id}/pages/{page_num}/image` 端点鉴权访问。

---

## 内置合成基准画册与跨平台可移植性

- **可复现合成示范资产**：内置 `data/novapulse_brochure.pdf` 与 `static/brand_logo_*.png` 均由 [`scripts/build_sample_assets.py`](scripts/build_sample_assets.py) 程序化合成（覆盖章节过渡页、三栏/四宫格多栏 XY-Cut、内嵌图表 RapidOCR 识别与未披露边界条件），全部品牌、人物、域名与案例均为虚构示例数据，方便开箱测试与二次开发。
- **跨机器路径可移植**：`BrochurePDFParser` 对工作区内的页面截图自动写入相对 POSIX 路径，`data/parsed/pages.json` 与 `outputs/*.trace.json` 不含宿主机绝对路径。
- **工程安全与卫生自检**：`tests/test_rag_pipeline.py` 内置 `test_repository_secret_and_path_hygiene`，自动校验 `.gitignore` 密钥隔离与相对路径规范。

## 接入自有品牌 PDF 指南

1. **方式一（FastAPI 多租户微服务）**：通过 `POST /api/v1/workspaces` 创建品牌工作空间元数据，再调用 `POST /api/v1/documents/upload` 上传自有 `.pdf` 异步构建独立租户+工作空间索引。
2. **方式二（Streamlit 交互工作台）**：启动 `streamlit run app.py` 后，在左侧边栏上传自定义品牌 `.pdf` 并修改品牌名称与文档标题，点击重建索引即可切换知识库。
3. **方式三（CLI / `.env` 配置）**：在 `.env` 中配置 `BRAND_NAME`、`BRAND_URL`、`BRAND_EMAIL`、`DOCUMENT_TITLE` 与 `PDF_PATH` 后运行 `uv run python cli.py ingest --force`。

## 开源许可（MIT License）

本项目基于 [MIT License](LICENSE) 开源发布。
