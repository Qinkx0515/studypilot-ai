# StudyPilot AI

[![CI](https://github.com/Qinkx0515/studypilot-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Qinkx0515/studypilot-ai/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

StudyPilot AI 是一个本地优先、支持多个知识库的 RAG 学习系统。它把 PDF、Markdown、TXT、HTML 文件和公开网页转换为可检索、可引用、可形成知识图谱的学习空间，并通过 LangGraph 提供知识问答、主动回忆测验和学习计划。

## 核心能力

- 多知识库：创建多个隔离知识库；每个会话可同时挂载一个或多个知识库。
- 可追溯导入：支持 PDF、Markdown、TXT、HTML 和网页 URL，保存文件、网址、章节、页码和原文片段。
- 混合检索：BM25 + Dense 双路召回、RRF 融合和 query-passage 联合评分重排。
- 可靠回答：LangGraph 编排“检索—评分—改写重试—回答/澄清”，低置信度拒答。
- 学习教练：同一条检索链支持问答、主动回忆题和学习计划。
- 过程可见：FastAPI SSE 逐步输出 Agent 节点状态。
- 知识图谱：抽取概念与关系，SQLite 持久化，浏览器原生 SVG 交互展示并保留来源。
- 可切换索引：默认 SQLite 演示后端，可切换 Qdrant。
- 评测观测：Recall@K、MRR；可选 Ragas 和 Langfuse。
- 部署配置：Docker Compose、LoRA 参数和 vLLM GPU profile。

## 架构

```text
PDF / Markdown / TXT / HTML / Website URL
        │
        ▼
解析 → 父块 → 子块 → Embedding ──► SQLite / Qdrant
                 │                    │
                 ├─► BM25 ───────────┤
                 └─► 实体关系抽取 ──► SQLite Knowledge Graph

问题 → BM25 + Dense → RRF → Cross-Encoder → LangGraph 评分
                                              ├─ 高置信度 → 回答 + 引用
                                              └─ 低置信度 → 改写重试 → 澄清/拒答
```

## 本地运行

要求 Python 3.10+。

```bash
cd StudyPilot-AI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```

浏览器访问 <http://127.0.0.1:8001>。

复制配置模板后填写自己的模型凭据：

```bash
cp config.example.json config.local.json
```

`config.local.json`、`.env*`（模板除外）、本地数据库和上传文件均被 `.gitignore` 排除，不应提交或分享。设置 `STUDYPILOT_OFFLINE=true` 可完全使用本地可解释后备能力运行测试和演示。

## 操作顺序

1. 创建知识库。
2. 选择知识库，上传 PDF、Markdown、TXT、HTML，或点击“导入网站”填写网页 URL。
3. 等待文档状态变为 `ready`。
4. 在“学习对话”中勾选一个或多个知识库。
5. 选择问答、主动回忆或学习计划模式并发送问题。
6. 在“知识图谱”中选择知识库查看实体关系。

可以先上传 `sample_data/studypilot-rag.md`，快速体验混合检索、引用、拒答和知识图谱。

扫描版 PDF 没有文本层时，界面会明确提示先使用 MinerU/OCR 解析，不会悄悄产生空索引。

网页导入支持公开 HTTP/HTTPS 页面，按页面标题、层级标题、段落、列表、引用和表格单元解析。为了安全，系统拒绝 localhost、局域网和保留网络地址，并限制单页最多 8 MB。主要依赖浏览器端 JavaScript 才渲染正文的动态网站，需要先导出 HTML、PDF 或 TXT 后上传。

## SQLite 与 Qdrant

默认 SQLite 后端无需额外服务：

```bash
STUDYPILOT_INDEX_BACKEND=sqlite uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```

切换 Qdrant：

```bash
python -m pip install -e '.[qdrant]'
docker compose --profile qdrant up -d qdrant
STUDYPILOT_INDEX_BACKEND=qdrant STUDYPILOT_QDRANT_URL=http://localhost:6333 uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```

## Cross-Encoder

默认重排器会把 query 与 passage 放入同一个评分请求中联合评分。若需要本地专用 Cross-Encoder：

```bash
python -m pip install -e '.[rerank]'
export STUDYPILOT_CROSS_ENCODER_MODEL=/path/to/local/cross-encoder
```

## 评测与测试

```bash
pytest
python -m app.evaluate --dataset evals/golden_cases.json -k 5
python -m app.evaluate --dataset evals/golden_cases.json -k 5 --ragas
```

测试套件固定覆盖 7 个功能面。`evals/golden_cases.json` 可替换为自己的问题和期望证据词。

安装可选评测能力：

```bash
python -m pip install -e '.[eval]'
export LANGFUSE_PUBLIC_KEY=...
export LANGFUSE_SECRET_KEY=...
export LANGFUSE_HOST=...
```

## Docker、vLLM 与 LoRA

```bash
docker compose up --build
docker compose --profile qdrant up --build
MODEL_DIR=/path/to/models VLLM_MODEL_PATH=/models/base VLLM_LORA_PATH=/models/lora \
  docker compose --profile gpu up vllm
```

`deploy/lora_config.json` 提供 LoRA 训练参数；vLLM 以 OpenAI 兼容接口暴露服务。将 `config.local.json` 的聊天模型地址指向本地 vLLM 即可切换。

StudyPilot 使用宿主机 `8001` 端口；GPU profile 中的 vLLM 使用宿主机 `8002` 端口，二者不会冲突。

## API 摘要

- `GET/POST /api/knowledge-bases`
- `POST /api/knowledge-bases/{id}/documents`
- `POST /api/knowledge-bases/{id}/websites`
- `GET /api/documents/{id}`
- `POST /api/sessions`
- `PUT /api/sessions/{id}/knowledge-bases`
- `POST /api/chat`、`POST /api/chat/stream`
- `GET /api/graph?knowledge_base_ids=...`
- `POST /api/feedback`
- `POST /api/evaluations/run`
- `GET /api/health`

完整 OpenAPI 文档位于 <http://127.0.0.1:8001/docs>。

## 项目结构

```text
StudyPilot-AI/
├── app/                 # FastAPI、检索、Agent、知识图谱和静态前端
├── tests/               # 自动化测试
├── evals/               # 离线评测数据
├── sample_data/         # 可公开的演示资料
├── deploy/              # LoRA / vLLM 配置样例
├── config.example.json  # 不含真实密钥的配置模板
└── docker-compose.yml   # 本地服务编排
```

## 安全与协作

- 不要提交 `config.local.json`、`.env`、数据库、上传文件或模型产物。
- 若密钥曾进入 Git 历史，请立即吊销并重新生成；仅删除最新版本中的密钥并不安全。
- 提交变更前运行 `pytest`。贡献流程见 [CONTRIBUTING.md](CONTRIBUTING.md)，安全问题见 [SECURITY.md](SECURITY.md)。

## 开源协议

基于 [MIT License](LICENSE) 开源，欢迎学习、参考与二次开发。
