# Enterprise Knowledge Base RAG — 系统架构设计（v0.1）

> 状态：待评审。评审通过后进入 Phase 0。
> 本文档只描述设计与决策，不包含实现代码。

---

## 1. 技术方案评估

### 1.1 总体结论

技术栈**合理**，属于"个人开发者能在一到两周内跑通、且每个组件都能讲出原理"的组合。
但原方案有 5 处需要修正，否则项目会退化成"能跑通、讲不深"的 demo。

### 1.2 逐项评估

| 组件 | 判断 | 结论 / 调整 |
| --- | --- | --- |
| FastAPI | 合适 | 保留。Pydantic v2 做请求/响应/内部数据结构，依赖注入管理单例（模型、索引、DB 连接） |
| Streamlit | 合适 | 保留。只做上传、提问、引用展示、参数面板，不做复杂状态管理 |
| LangChain | ⚠️ 高风险 | **降级为"对照实现 + 可选演示"**。核心链路（切分、检索、融合、重排、装配）全部自研。LangChain 仅用于 (a) `RecursiveCharacterTextSplitter` 作为自研切分器的对照实验，(b) 可选 LCEL 版本作为"框架版 vs 自研版"说明 |
| BGE Embedding | 合适 | 固定 `bge-small-zh-v1.5`（512 维，约 100MB，CPU 可跑）；`bge-m3` 作为可替换项。索引元数据必须记录模型名/维度/归一化方式/距离度量，加载时校验 |
| FAISS / Chroma | 二选一，不要都上 | 选 **FAISS**（`IndexFlatIP` 做基线、`HNSW` 做性能对比）+ SQLite 存元数据。向量库通过 `VectorStore` 接口隔离，Chroma 可作为后续适配器 |
| BGE Reranker | 合适 | 选 `bge-reranker-base`。只对初检 top-N 重排，N 可配（默认 20），记录 N×K 次前向的延迟 |
| OpenAI 兼容 API | 合适 | `openai` SDK + `base_url`，模型名与供应商走配置；不在代码里出现任何厂商硬编码 |
| Docker | 合适 | **CPU-only 镜像**，模型权重挂载卷而不是打进镜像，避免 3GB+ 镜像 |
| Pytest | 必须 | 单元测试不加载真实模型（用 Fake/Protocol 替身），慢测试打 `@pytest.mark.slow` |

### 1.3 必须修正的 5 处

1. **LangChain 不能承载主流程。** 框架把 chunk 切分规则、检索器组合、prompt 装配藏在链里，面试时无法解释中间产物，
   也无法做公平的消融实验（例如控制"相同的候选集"再比较是否重排）。自研后每一层都有明确的中间数据结构，可单独测试、单独打点。
2. **索引与查询必须共用同一套 Embedding 契约。** 换模型、换归一化方式、换距离度量而不重建索引，会静默产出错误排序。
   因此索引目录里写一份 `index_meta.json`，加载时强校验，不匹配直接抛错。
3. **评测不能依赖 RAGAS 一键出分。** RAGAS 的 faithfulness 同样是 LLM judge，prompt 黑盒、结果波动大、成本不可控。
   自研评估框架：检索指标纯代码计算（可复现），生成指标用"固定 prompt + temperature=0 的 LLM judge + 人工抽检校准"。
4. **金标准必须在"字符区间"层面标注，而不是 chunk_id。** 一旦按 chunk_id 标注，改变 chunk size 就得重新标注，
   对比实验立刻失效。改为标注 `(doc_id, char_start, char_end)`，任意切分策略下都能计算证据覆盖率。
5. **控制规模。** 语料 5–10 万字（30–60 个文档页），200–500 个 chunk，评测集 50–80 题。
   这是 CPU 单机能在一晚跑完全部实验的规模，也是"能讲清"的规模。追求大语料只会让项目烂尾。

### 1.4 主要风险

| 风险 | 影响 | 应对 |
| --- | --- | --- |
| PDF 解析（双栏、页眉页脚、表格、扫描件） | 高，最容易吃掉一半时间 | 一期只承诺"文字型 PDF"；页眉页脚用规则清洗；扫描件明确写入"不支持"；表格文本化后作为普通文本 |
| 中文 BM25 分词 | 中，直接决定稀疏检索效果 | jieba `search` 模式 + 停用词表 + 项目领域词典；分词方式作为实验变量之一 |
| LLM judge 不稳定 | 高，评估结论不可信 | 固定 prompt/模型/温度；同一配置重复采样报告方差；人工抽检 30 条算一致率 |
| 实验矩阵耗时 | 中 | **两级评估**：检索指标跑全矩阵（便宜），生成指标只跑代表性配置（贵） |
| 首次运行下载模型 | 低 | `scripts/download_models.py` 做预下载与校验，README 说明国内镜像 |

### 1.5 成本量级（需按当期价格核对，只给估算方法）

| 项目 | 方式 | 量级 |
| --- | --- | --- |
| Embedding | 本地 BGE | 0 元（CPU 慢但可接受） |
| Rerank | 本地 BGE Reranker | 0 元 |
| LLM 生成 | 云端 OpenAI 兼容 API | 单次问答输入 ~2–3k token、输出 ~300 token，一次不到 1 分钱 |
| 评测 judge | 同一套 API | 60 题 × 6 配置 × 2 次调用 ≈ 700 次，几元量级 |
| 存储 | 本地磁盘 | 索引 + 原文件 < 200MB |

---

## 2. 系统架构

### 2.1 双管道

系统分成两条独立管道，共享配置层和存储层。这也是面试时第一个要讲清的结构决策：
**离线做重活、在线只做查表**，二者可以独立扩容、独立失败。

```
OFFLINE  INGEST PIPELINE  (idempotent, rebuildable)

  upload ──> Loader ──> Cleaner ──> Splitter ──> Embedder ──> VectorStore (FAISS)
                │           │           │            │              │
                │           │           └──> Chunk ─┼──────────────┼──> BM25 index
                │           └──> Page[text, page_no, offsets]      │
                └──> Document(sha256) ───────────────────────────> SQLite (metadata)
```

```
ONLINE  QUERY PIPELINE  (latency-critical)

  question
     │
     ├──> [Query Rewriter]  (multi-turn only, uses history)
     │            │
     │      standalone query
     │            ├──> Dense Retriever  (top-N)  ─┐
     │            └──> Sparse Retriever (top-N)  ─┤
     │                                            ├──> RRF Fusion ──> Reranker ──> top-K
     │                                            │                                    │
     │                                     (candidate pool top-M)            [Evidence Gate]
     │                                                                              │
     │                                                                  Context Builder (token budget)
     │                                                                              │
     └──> history ──────────────────────────────> Prompt Assembler ────────────────┘
                                                          │
                                                          ▼
                                                    LLM (streaming)
                                                          │
                                                          ▼
                                              Answer + Citations[] + usage
```

### 2.2 分层与依赖方向

```
api/            HTTP 边界：鉴权、校验、序列化、错误码映射
  ↓
services/      用例编排：ingestion / retrieval / generation / conversation
  ↓
core/          领域逻辑：splitter / fusion / metrics / prompt / token budget
  ↓
infra/         外部依赖适配：embeddings / reranker / llm / vectorstore / bm25 / sqlite
  ↓
config, schemas, logging, exceptions   （最底层，被所有层引用，不反向依赖）
```

规则：**禁止跨层反向依赖**（core 不许 import api），**禁止 service 直接调第三方 SDK**（必须经过 infra 的 Protocol）。
好处是单元测试可以用 Fake 替身跑满整条链路，不需要模型和网络。

### 2.3 关键设计原则

1. **每一步都有 Pydantic 中间结构**，管道是纯函数组合，可单独测试、可单独打点。
2. **外部模型统一抽象为 Protocol**：`Embedder`、`Reranker`、`LLMClient`。生产实现 + Fake 实现 + 可选缓存装饰器。
3. **索引不可变、原子重建**：先构建到 `index/tmp-<ts>/`，校验通过后原子 rename 覆盖，避免重建期间读写冲突。
4. **所有可调参数进配置**，代码里不出现魔法数字；实验通过配置覆盖，不改代码。
5. **写路径幂等**：以文件 sha256 去重，重复上传直接返回已有 doc_id。

---

## 3. 目录结构

```
enterprise-rag/
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml                # ruff / pytest / mypy 配置
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── Makefile                      # make ingest / api / ui / test / eval
│
├── config/
│   ├── settings.yaml             # 非敏感配置：切分、检索、生成、模型名
│   └── experiments/
│       ├── chunk_size.yaml
│       ├── overlap.yaml
│       ├── strategy.yaml
│       ├── retrieval.yaml
│       └── rerank.yaml
│
├── src/rag/
│   ├── config.py                 # yaml + env 合并，pydantic-settings，启动即校验
│   ├── logging.py                # 结构化日志 + request_id 贯穿
│   ├── exceptions.py             # 领域异常 → HTTP 错误码映射
│   ├── schemas.py                # Document/Chunk/Hit/Citation/Answer/ChatMessage
│   │
│   ├── ingestion/
│   │   ├── loaders/              # base.py, pdf.py, txt.py, markdown.py
│   │   ├── cleaner.py            # 空白、页眉页脚、零宽字符、控制字符
│   │   ├── splitter/
│   │   │   ├── base.py           # Splitter 协议 + 元数据透传
│   │   │   ├── fixed.py          # Fixed-size
│   │   │   ├── recursive.py      # 分隔符优先级递归
│   │   │   └── sliding.py        # Sliding window
│   │   └── pipeline.py           # 解析→清洗→切分→向量化→入库（可回滚）
│   │
│   ├── retrieval/
│   │   ├── dense.py              # FAISS 检索 + 相似度阈值
│   │   ├── sparse.py             # BM25 检索
│   │   ├── fusion.py             # RRF / weighted sum
│   │   ├── rerank.py             # cross-encoder 重排
│   │   └── pipeline.py           # 组合检索器，统一返回 RankedHit[]
│   │
│   ├── generation/
│   │   ├── llm.py                # OpenAI 兼容客户端：重试、超时、流式、用量统计
│   │   ├── prompts.py            # 模板集中管理，含拒答指令
│   │   ├── context.py            # token 预算、去重、相邻块扩展
│   │   └── answerer.py           # 组装 → 生成 → 引用解析 → 拒答判定
│   │
│   ├── conversation/
│   │   ├── rewrite.py            # 多轮问题改写（独立 query）
│   │   └── memory.py             # 历史裁剪策略
│   │
│   ├── storage/
│   │   ├── db.py                 # SQLite 连接、迁移、事务
│   │   ├── repository.py         # documents/chunks/sessions/messages 的 CRUD
│   │   ├── vector_store/
│   │   │   ├── base.py
│   │   │   └── faiss_store.py    # flat + hnsw，index_meta.json 校验
│   │   └── bm25_store.py         # 持久化倒排 + idf
│   │
│   ├── embeddings/
│   │   ├── base.py
│   │   ├── bge.py                # normalize_embeddings=True，batch_size 可配
│   │   └── cache.py              # 按 (model, text_hash) 缓存，避免重跑实验重算
│   │
│   ├── api/
│   │   ├── main.py               # lifespan 里预热模型与索引
│   │   ├── deps.py
│   │   └── routes/
│   │       ├── documents.py      # upload / list / delete
│   │       ├── retrieval.py      # search（仅检索，不含生成）
│   │       ├── chat.py           # ask（RAG 问答，支持 stream）
│   │       ├── sessions.py       # create / list / history / clear / delete
│   │       └── health.py
│   │
│   └── evaluation/
│       ├── dataset.py            # 金标准加载 + 校验 + 字符区间 → chunk 映射
│       ├── metrics_retrieval.py  # Precision@K / Recall@K / MRR / HitRate / nDCG
│       ├── metrics_generation.py # Faithfulness / AnswerRel / ContextRel / CitationPrec
│       ├── judge.py              # LLM judge：固定 prompt、temperature=0、重试
│       ├── runner.py             # 实验矩阵执行 + 结果落盘（jsonl）
│       └── report.py             # 生成 markdown 表格与失败案例分析
│
├── frontend/
│   └── streamlit_app.py
│
├── scripts/
│   ├── download_models.py
│   ├── ingest_corpus.py
│   ├── build_index.py
│   ├── run_experiments.py
│   ├── make_golden_set.py        # 半自动：LLM 生成候选问题，人工筛选标注
│   └── calibrate_judge.py        # judge 与人工标注的一致率
│
├── data/
│   ├── corpus/                   # 示例语料（公开文档，注意版权）
│   ├── golden/                   # qa.jsonl + 标注说明
│   └── index/                    # 运行时产物，gitignore
│
├── tests/
│   ├── unit/                     # splitter / fusion / metrics / citation 解析 / config
│   ├── integration/              # API 端到端（Fake LLM + Fake Embedder）
│   └── fixtures/
│
└── docs/
    ├── architecture.md           # 本文档
    ├── evaluation.md             # 评估设计
    ├── experiments.md            # 实验结果
    └── interview-notes.md        # 每阶段面试题 + 参考回答
```

---

## 4. 数据模型

### 4.1 运行时结构（Pydantic）

| 结构 | 关键字段 | 说明 |
| --- | --- | --- |
| `Document` | `doc_id, filename, sha256, size, n_pages, status, created_at` | 文档级元数据 |
| `Page` | `page_no, text, char_start` | 解析产物，保留页内偏移用于引用 |
| `Chunk` | `chunk_id, doc_id, filename, page_no, chunk_index, text, char_start, char_end, token_count, strategy` | 检索与引用的最小单位 |
| `Hit` | `chunk_id, score, rank, source` | `source ∈ {dense, sparse, fused, rerank}` |
| `Citation` | `marker, doc_id, filename, page_no, chunk_id, snippet` | 与答案里的 `[1]` 对应 |
| `Answer` | `text, citations, used_chunks, refused, usage, latency_ms` | `refused=True` 表示"知识库无依据" |
| `ChatMessage` | `role, content, citations, created_at` | 会话历史 |

### 4.2 SQLite

```sql
documents(id TEXT PK, filename TEXT, sha256 TEXT UNIQUE, size INT, n_pages INT,
          chunk_count INT, status TEXT, error TEXT, created_at TEXT)

chunks(id TEXT PK, doc_id TEXT REFERENCES documents(id) ON DELETE CASCADE,
       chunk_index INT, text TEXT, page_no INT, char_start INT, char_end INT,
       token_count INT, strategy TEXT)
CREATE INDEX idx_chunks_doc ON chunks(doc_id);

sessions(id TEXT PK, title TEXT, created_at TEXT, updated_at TEXT)

messages(id TEXT PK, session_id TEXT REFERENCES sessions(id) ON DELETE CASCADE,
         role TEXT, content TEXT, citations_json TEXT, created_at TEXT)

query_logs(id TEXT PK, session_id TEXT, question TEXT, rewritten TEXT,
           config_json TEXT, hits_json TEXT, refused INT, latency_ms INT, created_at TEXT)
```

`query_logs` 不是可有可无：调参与 badcase 分析全靠它，也是 README 里"可观测性"的证据。

---

## 5. 数据流

### 5.1 写入路径（上传 → 可检索）

```
POST /documents
 1. 流式落盘到 tmp/，计算 sha256
 2. 查 documents.sha256 → 已存在则直接返回（幂等）
 3. 按扩展名选 Loader → Page[]（保留 page_no 与 char_start）
 4. Cleaner：去页眉页脚、去重空白、去零宽字符
 5. Splitter(strategy, size, overlap) → Chunk[]
 6. Embedder 批量编码（batch=32）→ float32 [n, 512]，已 L2 归一化
 7. 单个 DB 事务：插 documents(status='processing') + chunks
 8. 写 FAISS（add_with_ids，chunk_id 做外部 id）+ 更新 BM25 倒排
 9. 更新 status='ready'；任一步失败 → status='failed' + error，并清理已写入向量
10. 落 index_meta.json（embedding 模型/维度/归一化/距离度量）
```

幂等与原子性在这里是硬要求：半成品索引比"没索引"更糟，会让检索结果不可信。

### 5.2 读取路径（提问 → 答案）

```
POST /chat/ask  {session_id, question, top_k, strategy}
 1. 取会话历史（最近 M 轮，受 token 预算裁剪）
 2. 若开启多轮：Rewriter(history, question) → standalone_query
 3. dense:  encode(query) → FAISS top-N（N 默认 20），附带 (score >= 阈值) 过滤
    sparse: jieba 分词 → BM25 top-N
 4. fusion: RRF(dense, sparse, k=60) → 候选池 top-M（M 默认 20）
 5. rerank: cross-encoder(query, chunk) 逐对打分 → 取 top-K（K 默认 5）
 6. 证据门控：top1 rerank 分 < 阈值 或 候选为空 → 直接拒答，不调 LLM
 7. context builder：按 token 预算、按 chunk_id 去重、可选相邻块扩展
 8. prompt = system(角色+引用规范+拒答规范) + context(编号) + history + question
 9. LLM（temperature=0.1~0.3，流式）
10. 解析 [n] → Citation[]；引用不存在或空 → 标记违规并降级为"无依据"
11. 落 messages + query_logs，返回 Answer
```

### 5.3 一次问答的时间线（CPU 单机，目标值）

| 阶段 | 典型耗时 | 优化手段 |
| --- | --- | --- |
| query embedding | 5–15 ms | 模型常驻、单条不批 |
| dense 检索 | < 5 ms | `IndexFlatIP` 在 500 chunk 规模足够；1 万+ 换 HNSW |
| BM25 检索 | 1–3 ms | 倒排预加载、jieba 词典预热 |
| RRF | < 1 ms | 纯内存 |
| rerank（20 对） | 200–600 ms | 这是 CPU 上的主要瓶颈；只对 top-N 做 |
| LLM 生成 | 1–4 s | 流式首字延迟是体验关键 |
| **合计** | **1.5–5 s** | 首 token 目标 < 1.5s |

---

## 6. 配置示例（`config/settings.yaml` 骨架）

```yaml
embedding:
  provider: bge
  model: BAAI/bge-small-zh-v1.5
  dim: 512
  normalize: true
  batch_size: 32
  device: cpu            # 有 GPU 时改 cuda
  query_prefix: ""       # bge 中文版查询侧指令前缀，按模型卡说明

chunking:
  strategy: recursive    # fixed | recursive | sliding
  size: 512              # 字符数（不是 token）
  overlap: 64
  separators: ["\n\n", "\n", "。", "！", "？", "；", " ", ""]

retrieval:
  dense_top_n: 20
  sparse_top_n: 20
  score_threshold: 0.35
  fusion: rrf            # rrf | weighted
  rrf_k: 60
  hybrid_alpha: 0.5      # weighted 模式下的稠密权重
  rerank: true
  rerank_model: BAAI/bge-reranker-base
  rerank_top_n: 20
  final_top_k: 5
  evidence_gate: 0.2     # rerank 分数低于此值直接拒答

generation:
  base_url: https://api.example.com/v1
  model: your-model
  temperature: 0.2
  max_context_tokens: 3000
  max_history_turns: 4
  stream: true

conversation:
  rewrite_enabled: true
  rewrite_model: your-cheap-model
```

敏感项（`OPENAI_API_KEY`、`OPENAI_BASE_URL`）只从环境变量读，`.env.example` 给占位符。

---

## 7. 失败模式与非目标

| 场景 | 处理 |
| --- | --- |
| 空文档 / 纯图片 PDF | 解析后字符数 < 阈值 → 入库即拒，返回明确错误 |
| 模型未下载 / 维度不匹配 | 启动时快速失败，不允许"带着坏索引启动" |
| LLM 超时 / 429 | 指数退避重试 2 次；仍失败返回 503 + 已检索到的引用（降级不静默） |
| 引用编号越界 | 视为生成违规，重试一次，仍违规则回答"未找到可靠依据" |
| 会话不存在 | 404，不自动建会话 |

**非目标（明确不做，写进 README）：** 扫描件 OCR、图片/表格深度解析、多租户与权限、分布式向量库、
多模态问答、Agent 工具调用、模型微调。做不减分，做不深才减分。
