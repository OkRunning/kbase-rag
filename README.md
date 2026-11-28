# kbase-rag

基于 RAG（检索增强生成）技术的智能问答系统，支持多租户文档导入、向量化存储、增量版本治理和智能问答功能。

## 项目简介

本项目是一个完整的 AI 问答系统，集成了文档处理、向量检索和大语言模型回答生成等功能，主要包括两大核心模块：

- **导入模块 (import_process)**：支持 PDF / Markdown / Office 文档解析、图像提取、分块增量对比、BGE-M3 向量化并存储到 Milvus，同时提供文档版本治理（增量更新、回滚、软删除、审计、向量版本灰度切换）
- **查询模块 (query_process)**：支持查询理解、检索规划、混合检索（向量 + HyDE + 网络搜索）、RRF 融合、重排序门控、证据门控和 LLM 流式回答生成

两个模块均基于 LangGraph 状态图编排，并内置完整的可观测体系（OpenTelemetry + Prometheus/Grafana + Langfuse）与离线评测能力。

## 技术栈

- **后端框架**：FastAPI + Uvicorn
- **工作流编排**：LangGraph（支持 Postgres checkpoint 持久化）
- **向量数据库**：Milvus（稠密 + 稀疏向量）
- **文件存储**：MinIO
- **历史记录 / 版本治理**：MongoDB
- **任务状态**：内存 + Redis 双写
- **Embedding 模型**：BGE-M3（本地 ModelScope 下载）
- **重排序模型**：BGE-Reranker-Large（本地 ModelScope 下载）
- **文档解析**：MinerU API（PDF）、MarkItDown / LibreOffice（Office）
- **LLM**：OpenAI 兼容接口，支持主备模型与熔断降级
- **可观测**：OpenTelemetry（OTLP → Tempo）、Prometheus + Grafana + Loki + Alertmanager、Langfuse（可选）
- **质量评测**：离线评测 CLI + RAGAS Judge + 阈值基线

## 项目结构

```
app/
├── clients/                        # 各种客户端工具
│   ├── document_versioning_utils.py  # 文档版本治理存储（增量/回滚/审计/清理）
│   ├── langfuse.py               # Langfuse v4 客户端与属性透传
│   ├── milvus_utils.py           # Milvus 向量数据库工具
│   ├── minio_utils.py            # MinIO 文件存储工具
│   ├── mongo_history_utils.py    # MongoDB 历史记录工具
│   └── redis_utils.py            # Redis 客户端工具
├── conf/                          # 配置模块
│   ├── bailian_mcp_config.py     # 百炼 MCP 网络搜索配置
│   ├── embedding_config.py       # Embedding 配置
│   ├── langfuse_config.py        # Langfuse 配置
│   ├── lm_config.py              # LLM 配置（主备模型/超时/熔断）
│   ├── milvus_config.py          # Milvus 配置
│   ├── mineru_config.py          # MinerU PDF 解析配置
│   ├── minio_config.py           # MinIO 配置
│   ├── office_parse_config.py    # Office 解析探针配置
│   ├── query_optimization_config.py  # 查询优化灰度开关
│   ├── redis_config.py           # Redis 配置
│   └── reranker_config.py        # 重排序配置
├── core/                          # 核心功能
│   ├── health.py                 # 健康/就绪探测
│   ├── load_prompt.py            # 提示词加载
│   ├── logger.py                 # 日志模块（loguru）
│   ├── observability.py          # 指标/事件/观测上下文统一出口
│   ├── tenant_scope.py           # 租户与知识库 ID 规范化
│   └── tracing.py                # OpenTelemetry 链路追踪
├── evaluation/                    # 离线 RAG 评测
│   ├── run_rag_eval.py           # 评测 CLI 入口
│   ├── rag_runner.py             # 评测执行器
│   ├── metrics.py / thresholds.py  # 指标与阈值基线
│   ├── ragas_judge.py            # RAGAS LLM 评测
│   └── report.py                 # 报告生成
├── import_process/                # 文档导入模块
│   ├── agent/                    # 导入 Agent
│   │   ├── nodes/                # 各个处理节点
│   │   │   ├── node_entry.py
│   │   │   ├── node_document_version_prepare.py  # 版本准备（判断增量/跳过）
│   │   │   ├── node_pdf_to_md.py         # PDF → Markdown（MinerU）
│   │   │   ├── node_office_to_md.py      # Office → Markdown（探针路由）
│   │   │   ├── node_md_img.py            # 图片提取与描述
│   │   │   ├── node_document_split.py    # 文档分块
│   │   │   ├── node_item_name_recognition.py  # 商品名称识别
│   │   │   ├── node_chunk_diff.py        # Chunk 级增量对比
│   │   │   ├── node_bge_embedding.py     # BGE-M3 向量化
│   │   │   ├── node_import_milvus.py     # Milvus 入库
│   │   │   └── node_document_version_activate.py  # 版本激活
│   │   └── state.py              # 导入状态定义
│   ├── api/import_server.py      # 导入 API（默认端口 8002）
│   └── page/                     # import.html / version_diff.html
├── lm/                            # 语言模型工具
│   ├── embedding_utils.py
│   ├── lm_utils.py
│   └── reranker_utils.py
├── observability/                 # 可观测与回放体系
│   ├── api/debug_server.py       # /debug 排障接口
│   ├── automation.py             # 稳定性自动化巡检
│   ├── checkpoints.py            # LangGraph checkpoint 管理
│   ├── snapshots.py / diff.py    # 快照与 diff
│   ├── replay.py                 # 节点/工作流回放
│   ├── jsonl_backfill.py         # JSONL fallback 回灌 Mongo
│   └── metrics.py / events.py    # 指标与事件
├── query_process/                 # 查询问答模块
│   ├── agent/                    # 查询 Agent
│   │   ├── nodes/                # 各个处理节点
│   │   │   ├── node_query_understanding.py   # 查询理解（标准链路）
│   │   │   ├── node_entity_resolution.py     # 实体消歧
│   │   │   ├── node_clarification_decision.py  # 澄清决策
│   │   │   ├── node_item_name_confirm.py     # 商品名称确认
│   │   │   ├── node_retrieval_planner.py     # 检索计划
│   │   │   ├── node_search_embedding.py      # 本地向量检索
│   │   │   ├── node_search_embedding_hyde.py # HyDE 检索
│   │   │   ├── node_web_search_mcp.py        # 网络搜索（MCP）
│   │   │   ├── node_retrieval_gate.py        # 检索门控
│   │   │   ├── node_rrf.py                   # RRF 融合
│   │   │   ├── node_rerank_gate.py           # Rerank 跳过门控
│   │   │   ├── node_rerank.py                # 重排序
│   │   │   ├── node_evidence_gate.py         # 证据门控
│   │   │   └── node_answer_output.py         # 答案生成输出
│   │   └── state.py              # 查询状态定义
│   ├── api/                      # 查询 API（默认端口 8001）
│   ├── page/                     # chat.html / query_monitor.html
│   └── sse/                      # SSE 流式响应示例
├── tool/                          # 辅助工具
│   ├── download_bgem3.py         # ModelScope 下载 BGE-M3
│   └── download_reranker.py      # ModelScope 下载 BGE-Reranker
└── utils/                         # 工具模块
    ├── alert_utils.py            # 熔断与告警（邮件/Server酱）
    ├── rate_limit_utils.py       # 滑动窗口限流
    ├── sse_utils.py              # SSE 工具
    ├── task_utils.py             # 任务状态工具（内存+Redis 双写）
    └── ...                       # office_probe / path_util / format_utils 等
deploy/observability/              # 可观测栈编排（docker-compose + Grafana/Prometheus/告警规则）
docs/                              # 设计与方案文档
prompts/                           # 提示词模板
scripts/                           # 数据运维脚本
test/                              # pytest 测试
```

## 功能特性

### 文档导入

- PDF 文档解析转换为 Markdown（MinerU API）
- Office 文档（docx/pptx/xlsx）结构探针路由：简单文档 MarkItDown 快路径，复杂文档 LibreOffice 转 PDF 复用 MinerU 链路
- 文档智能分块
- Chunk 级增量对比：识别复用/变更/删除切片，避免全量重建
- BGE-M3 向量化（稠密 + 稀疏向量）
- 商品名称识别
- 图片提取、MinIO 托管和描述生成
- Milvus 向量数据库存储
- 文档版本治理：pending → active 版本指针、软删除、回滚、过期清理、审计报表、向量版本灰度切换

### 智能问答

- 查询理解标准链路：查询改写 → 实体消歧 → 澄清决策（可通过灰度开关回退旧链路）
- 检索规划器：按计划动态选择本地向量 / HyDE / 网络搜索召回，支持二次门控补充召回
- RRF 融合多路召回结果
- Rerank 门控：低质结果跳过重排序，节省算力
- Evidence Gate：证据不足时提前终止并提示
- LLM 主备模型 + 熔断降级兜底
- 流式响应输出（两段式 SSE 与单端点 SSE 两种模式）
- 对话历史管理（MongoDB，按租户/知识库隔离）

### 多租户与隔离

- 所有导入与查询请求均携带 `tenant_id` / `kb_id`，检索过滤、历史记录、本地目录均按租户和知识库隔离
- 详细设计见 `docs/3_租户与知识库隔离/TENANT_KB_ISOLATION.md`

### 可观测与稳定性

- OpenTelemetry 链路追踪（HTTP / workflow / LangGraph 节点三级 span）
- Prometheus 指标 + Grafana 面板（Overview / Query / Import / Dependencies / Observability）
- Loki 日志 + Alertmanager 告警
- LangGraph checkpoint Postgres 持久化与快照/回放/diff 排障
- 稳定性自动化巡检（卡死任务、磁盘容量）
- 详见 `deploy/observability/README.md`

## 快速开始

### 环境要求

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)（推荐）
- Milvus、MongoDB、MinIO、Redis

### 安装依赖

```bash
uv sync                      # 安装基础依赖
uv sync --extra observability   # 可选：包含 Langfuse
```

也可以使用 pip：

```bash
pip install -e .
```

### 下载本地模型

BGE-M3 与 BGE-Reranker 默认从本地路径加载，可先用脚本下载：

```bash
python app/tool/download_bgem3.py
python app/tool/download_reranker.py
```

然后在 `.env` 中配置 `BGE_M3_PATH` / `BGE_RERANKER_LARGE` 指向模型目录。

### 配置环境变量

参考 `.env`，配置以下主要环境变量：

```env
# LLM 配置（OpenAI 兼容接口）
OPENAI_API_KEY=your-api-key
OPENAI_BASE_URL=https://api.openai.com/v1
LLM_DEFAULT_MODEL=your-model
VL_MODEL=your-vl-model

# Embedding / Reranker 模型路径
BGE_M3_PATH=/path/to/bge-m3
BGE_DEVICE=cpu
BGE_FP16=0
BGE_RERANKER_LARGE=/path/to/bge-reranker-large

# Milvus 配置
MILVUS_URL=http://localhost:19530
CHUNKS_COLLECTION=kb_chunks
ITEM_NAME_COLLECTION=kb_item_names

# MongoDB 配置
MONGO_URL=mongodb://localhost:27017
MONGO_DB_NAME=kb002

# MinIO 配置
MINIO_ENDPOINT=localhost:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin
MINIO_BUCKET_NAME=knowledge-base-files

# Redis 配置
REDIS_URL=redis://localhost:6379/0

# PDF 解析（MinerU）与网络搜索
MINERU_API_TOKEN=your-mineru-token
MCP_DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/api/v1/mcps/WebSearch/mcp
...
```

### 生产环境 LangGraph Checkpoint

生产环境建议使用 Postgres 持久化 LangGraph checkpoint，避免服务重启后丢失查询、导入和回放状态。

```env
LANGGRAPH_CHECKPOINT_BACKEND=postgres
LANGGRAPH_CHECKPOINT_NAMESPACE=kbase-rag
LANGGRAPH_CHECKPOINT_POSTGRES_DSN=postgresql://dataset_rag:your-password@postgres:5432/dataset_rag_observability
LANGGRAPH_CHECKPOINT_POSTGRES_SETUP=true
LANGGRAPH_CHECKPOINT_POSTGRES_POOL_MIN=1
LANGGRAPH_CHECKPOINT_POSTGRES_POOL_MAX=10
```

本地开发可以继续使用内存后端：

```env
LANGGRAPH_CHECKPOINT_BACKEND=memory
```

生产环境如果配置为 `postgres`，Postgres 初始化失败会阻止服务启动，避免误以为 checkpoint 已持久化。

### 生产回放安全配置

```env
OBSERVABILITY_SNAPSHOT_LEVEL=safe
OBSERVABILITY_REPLAY_ALLOW_LIVE=false
LANGGRAPH_CHECKPOINT_RETENTION_DAYS=30
```

快照级别：

- `safe`：默认生产策略，长文本脱敏/截断，向量省略。
- `debug`：受控调试环境保存更多文本，便于复现。
- `full`：完整保存白名单字段，仅限隔离环境。
- `off`：只写事件，不保存快照 payload。

常用调试接口（前缀 `/debug`，需开启 `OBSERVABILITY_ENABLED`）：

```text
GET  /debug/sessions/{session_id}/timeline
GET  /debug/tasks/{task_id}/timeline
GET  /debug/traces/{trace_id}/timeline
GET  /debug/events/{event_id}
GET  /debug/checkpoints/{thread_id}/audit
POST /debug/replay/failed
POST /debug/replay/node
POST /debug/replay/workflow
POST /debug/snapshots/diff
```

排障时建议按这个顺序走：

1. 从告警里的 `dashboard_url` 打开 Grafana，看 `Dataset RAG Overview` 是否已经指向查询、导入或依赖链路。
2. 用 `trace_id`、`session_id` 或 `task_id` 打开对应的 `/debug/.../timeline`。
3. 定位到异常节点后，使用 `/debug/replay/node`、`/debug/replay/failed` 或 `/debug/replay/failed` 复现。
4. 如果需要比较回放前后的输入输出，继续看 `/debug/snapshots/diff` 和 `/debug/events/{event_id}`。

稳定性自动化：

```env
OBSERVABILITY_AUTOMATION_ENABLED=true
OBSERVABILITY_AUTOMATION_INTERVAL_SECONDS=60
OBSERVABILITY_QUERY_STUCK_SECONDS=600
OBSERVABILITY_IMPORT_STUCK_SECONDS=1800
OBSERVABILITY_CAPACITY_WARNING_PERCENT=85
OBSERVABILITY_CAPACITY_CRITICAL_PERCENT=95
```

JSONL fallback 回灌 Mongo：

```bash
python -m app.observability.jsonl_backfill          # dry-run
python -m app.observability.jsonl_backfill --write  # 实际写入
```

告警规则校验：

```bash
python deploy/observability/validate_prometheus_rules.py
```

### 启动服务

导入与查询是两个独立服务，分别启动：

```bash
# 查询服务（默认端口 8001）
uvicorn app.query_process.api.query__server:app --host 0.0.0.0 --port 8001

# 导入服务（默认端口 8002）
uvicorn app.import_process.api.import_server:app --host 0.0.0.0 --port 8002
```

或直接运行模块：

```bash
python -m app.query_process.api.query__server    # 127.0.0.1:8001
python -m app.import_process.api.import_server   # 127.0.0.1:8002
```

服务启动后访问：
- 问答页面：`http://localhost:8001/chat`
- 导入页面：`http://localhost:8002/import`
- 版本 Diff 页面：`http://localhost:8002/version-diff`

### 可观测栈（可选）

```bash
docker compose -f deploy/observability/docker-compose.yml up -d
```

本地端点：Grafana `http://localhost:13000`（admin/admin）、Prometheus `http://localhost:19090`、Alertmanager `http://localhost:19093`、Loki `http://localhost:3100`、Tempo `http://localhost:3200`、OTLP Collector `http://localhost:4318`、checkpoint Postgres `localhost:15432`。

### 离线评测

```bash
python -m app.evaluation.run_rag_eval \
  --dataset data/eval/rag_cases.jsonl \
  --profile baseline
```

支持指标阈值基线与 RAGAS LLM 评测，详见 `docs/2_RAG质量评测/RAG_质量评测基线使用指南.md`。

## API 接口

### 查询服务（默认 8001）

| 接口 | 方法 | 说明 |
|------|------|------|
| `/chat` | GET | 问答页面 |
| `/query` | POST | 提交问答请求（`is_stream=true` 时返回 session_id 异步处理） |
| `/query/stream` | POST | 单端点 SSE 流式问答（LangGraph messages 模式） |
| `/query/status/{session_id}` | GET | 查询任务状态与已生成答案 |
| `/stream/{session_id}` | GET | 两段式 SSE 流式获取回答 |
| `/history/{session_id}` | GET | 获取历史记录（支持 tenant_id/kb_id 过滤） |
| `/history/{session_id}` | DELETE | 删除历史记录 |
| `/health`、`/health/live`、`/health/ready`、`/health/observability` | GET | 健康探测 |

### 导入服务（默认 8002）

| 接口 | 方法 | 说明 |
|------|------|------|
| `/import` | GET | 导入页面 |
| `/version-diff` | GET | 版本 Diff 页面 |
| `/upload` | POST | 上传文件（支持多文件，Form 传 tenant_id/kb_id/user_id/doc_id） |
| `/status/{task_id}` | GET | 导入任务状态查询 |
| `/kb/{kb_id}/documents` | GET | 知识库文档列表 |
| `/kb/{kb_id}/documents/{doc_id}/versions` | GET | 文档版本列表 |
| `/kb/{kb_id}/documents/{doc_id}/diff` | GET | 对比两个版本 |
| `/kb/{kb_id}/version-audit` | GET | 版本审计报表 |
| `/kb/{kb_id}/version-cleanup` | POST | 清理过期版本向量（支持 dry_run） |
| `/kb/{kb_id}/vector-versions` | GET | 查询向量版本配置 |
| `/kb/{kb_id}/vector-versions/{version}/activate` | POST | 激活向量版本（支持 fallback 灰度） |
| `/documents/{doc_id}` | DELETE | 软删除逻辑文档 |
| `/documents/{doc_id}/rollback` | POST | 回滚文档到指定版本 |
| `/health`、`/health/live`、`/health/ready`、`/health/observability` | GET | 健康探测 |

## 开发说明

### 运行测试与代码检查

```bash
uv run pytest test/
uv run ruff check app
```

### 添加新的导入节点

1. 在 `app/import_process/agent/nodes/` 目录下创建新的节点文件
2. 实现节点函数，接收 `ImportGraphState` 并返回更新后的状态
3. 在 `app/import_process/agent/main_graph.py` 中用 `observe_node` 包装并注册节点、添加边

### 添加新的查询节点

1. 在 `app/query_process/agent/nodes/` 目录下创建新的节点文件
2. 实现节点函数，接收 `QueryGraphState` 并返回更新后的状态
3. 在 `app/query_process/agent/main_graph.py` 中用 `observe_node` 包装并注册节点、添加边

### 查询链路灰度开关

`app/conf/query_optimization_config.py` 提供以下开关，可在不改代码的情况下回退链路：

- `use_standard_understanding`：标准查询理解链路 vs 旧商品名确认链路
- `use_retrieval_planner`：检索规划器 vs 固定三路并行召回
- `enable_rerank_gate`：Rerank 跳过门控
- `enable_evidence_gate`：证据门控

## 许可证

MIT License
