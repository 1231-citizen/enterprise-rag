# Enterprise Knowledge Base RAG

面向企业知识库的检索增强问答系统：上传 PDF / TXT / Markdown，自动解析、切分、向量化，
用 **Dense + BM25 混合检索 + Cross-Encoder 重排** 找出依据，再由大模型生成**带引用**的回答；
知识库里没有依据时明确拒答。

> 设计原则：**先把每个环节讲清楚，再把它做对**。
> 所有指标、耗时、表格都来自本机真实运行（见 `docs/benchmarks.md` 与 `docs/experiments.md`），
> 没跑过的东西写在「不足」里，不写进结果表。

```
323 passed, 3 skipped  ·  ruff clean  ·  CPU 可跑（GPU 可选加速）
```

---

## 1. 系统架构

两条管道，共享配置层与存储层。**离线做重活，在线只做查表**。

```
OFFLINE  INGEST
  PDF/TXT/MD ──> Loader ──> Cleaner ──> Splitter ──> Embedder ──> FAISS
                    │          │           │            │           │
                    └─> Page[页码/偏移] ──> Chunk ──────┴───────────┴─> SQLite
                                                                        │
                                                                  index_meta.json
                                                                  (版本目录 + CURRENT 指针)

ONLINE   QUERY
  question ──> [多轮改写] ──> Dense(top-N) ─┐
                    │                       ├─> RRF 融合 ──> Rerank ──> top-K
                    └──> BM25(top-N) ───────┘                          │
                                                              Context 组装 (token 预算)
                                                                        │
                                              Prompt + 历史 ──> LLM ──> Answer + Citations
```

分层与依赖方向（禁止反向依赖）：

```
api/           HTTP 边界（FastAPI 路由、依赖注入）
  ↓
conversation/  多轮编排（改写 → 检索 → 生成 → 落库）
  ↓
retrieval/     dense / sparse / hybrid / reranked（只认接口）
generation/    prompt / context / answerer
  ↓
storage/       SQLite（chunk、会话）、FAISS（向量）、index_meta
embeddings/    BGE / Fake / 缓存装饰器
  ↓
config · schemas · logging · exceptions · text_utils
```

## 2. 技术选型及原因

| 选择 | 原因 | 代价 |
| --- | --- | --- |
| **BGE-small-zh-v1.5**（512 维，95MB） | 中文检索质量好，CPU 可跑，零 API 成本 | 比 base/large 略弱；换模型需重建索引 |
| **FAISS `IndexFlatIP`** | 精确、零训练、易解释；归一化后内积=余弦 | O(N)，十万级需换 HNSW |
| **自实现 BM25** | 分词可控（bigram/jieba 可插拔），无额外依赖 | 没有 rank_bm25 的成熟优化 |
| **RRF 融合** | 只用名次，不依赖分数尺度，无超参要调 | 丢掉"差多远"的信息 |
| **BGE-reranker-base** | cross-encoder 精度显著高于 bi-encoder | 1.1GB 模型 + 约 196ms/对（CPU） |
| **SQLite** | 零部署、事务、单文件；元数据可版本化 | 单写者，并发写入受限 |
| **OpenAI 兼容接口** | DeepSeek / 通义 / vLLM / Ollama 都能接 | 需要一个 Key（没有 Key 时检索仍可用） |
| **不深度依赖 LangChain** | RAG 的面试价值全在中间产物（候选池、名次、分数） | 要自己写融合/重排/引用解析 |

## 3. 核心功能

- **文档处理**：三种切分（Fixed / Recursive / Sliding），保留文件名、页码、字符偏移；
  页眉页脚按「页边缘 + 跨页重复」双信号剔除。
- **向量化**：BGE 批量编码 + SQLite 缓存（模型/维度/归一化/模式全部进缓存键）；
  空文本零向量、空查询报错、token 级截断检测。
- **检索**：Dense / BM25 / Hybrid(RRF) / Rerank 四种模式，统一返回 `Hit`（含 source、rank、score）。
- **生成**：上下文按 token 预算组装、引用编号 `[n]` 解析、两道拒答闸门。
- **多轮**：追问改写成独立问题**只用于检索**，历史只进生成；会话与消息落 SQLite。
- **工程**：`index_meta.json` 强校验（模型/维度/归一化/切分），版本目录 + `CURRENT` 原子发布。

## 4. 安装与运行

```bash
git clone https://github.com/1231-citizen/enterprise-rag.git && cd enterprise-rag
python -m venv .venv && . .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                # 填入 OPENAI_API_KEY / BASE_URL / MODEL
```

> `.env` 会在 `load_config()` 时自动读取（**不覆盖**已导出的环境变量，路径可用
> `RAG_ENV_FILE` 覆盖）。所以"写进 `.env`"和"`export` 一次"二选一即可。

```bash
# 1) 构建索引（语料没变会直接复用；--force 强制重建）
python scripts/build_index.py --corpus data/corpus

# 2) 命令行检索（四种模式）
python scripts/search_index.py --query "试用期最长多久" --top-k 5
python scripts/search_index.py --query "五险一金缴存比例" --mode hybrid
python scripts/search_index.py --query "试用期多久" --mode hybrid+rerank

# 3) 命令行问答（真实 LLM：检索 → 组装上下文 → 生成 → 引用解析 → 落库）
python scripts/ask.py --query "试用期最长多久"
python scripts/ask.py --query "那转正之后呢" --session <上一步返回的 session_id>
python scripts/ask.py --query "出差住宿标准是多少" --mode hybrid+rerank --json out.json

# 4) API（没有 Key 时 /chat 返回 503，检索照常可用）
#    --app-dir src 让 uvicorn 找到 src 布局的包；也可以先 pip install -e .
uvicorn rag.api.main:app --app-dir src --reload --port 8000

# 5) 前端
streamlit run frontend/streamlit_app.py

# 6) 测试与实验
pytest -q
python scripts/run_experiments.py --embedder bge --output docs/experiments.md
```

Docker：

```bash
docker compose up --build        # api:8000  ui:8501
```

> 本机直接跑（不装包）时，命令行脚本已自行把 `src` 加进 `sys.path`；
> 只有 `uvicorn` 需要 `--app-dir src`（或 `pip install -e .`）。

## 5. API 示例

```bash
curl -X POST localhost:8000/sessions -H 'Content-Type: application/json' -d '{"title":"试用期"}'
# → {"session_id":"s_ab12cd34ef56", ...}

curl -X POST localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"s_ab12cd34ef56","question":"试用期最长多久"}'
# → {"answer":{"text":"试用期最长不得超过六个月。[1]","citations":[{"marker":1,
#     "filename":"sample_handbook.md","page_no":1,...}],"refused":false},
#    "rewritten":false,"standalone_query":"试用期最长多久"}

curl -X POST localhost:8000/retrieve -H 'Content-Type: application/json' \
  -d '{"query":"年假有几天","top_k":3,"mode":"hybrid"}'

curl -F 'file=@data/corpus/sample_handbook.md' localhost:8000/documents
```

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 索引版本、向量数、生成能力是否可用 |
| POST | `/documents` | 上传并重建索引（同步） |
| GET | `/documents` | 文档列表 |
| DELETE | `/documents/{doc_id}` | 删除上传的文档并重建 |
| POST | `/retrieve` | 纯检索（dense/sparse/hybrid/hybrid+rerank） |
| POST | `/chat` | 带引用的问答（多轮） |
| POST/GET/DELETE | `/sessions…` | 会话管理、消息历史、清空 |

## 6. RAG 流程说明

1. **写入**：解析 → 清洗（页眉页脚/零宽字符）→ 切分（带偏移）→ 批量编码 → FAISS + SQLite
   → 写 `index_meta.json` → 校验 → `CURRENT` 原子切换。
2. **查询**：改写（多轮）→ Dense top-N ‖ BM25 top-N → RRF → Rerank top-K →
   阈值/证据门控 → 上下文装配（token 预算）→ LLM → 引用解析 → 落库。
3. **拒答**：检索为空或全部低于阈值**不调 LLM**；模型输出固定标记 `未找到依据` 也算拒答。

## 7. 实验结果与性能

**索引构建**（2 篇示例文档 / 6 chunk，CPU）：

```
模型加载 6264 ms · 编码 614 ms（9.9 条/秒）· 总耗时 20845 ms
```

**缓存**（SQLite）：同一批文本第二次编码 **344.4 ms → 0.3 ms（1117 倍）**，结果逐位相同。

**检索**（同一查询 `五险一金缴存比例是多少`）：

| 模式 | 首条分数 | 检索耗时 | 说明 |
| --- | --- | --- | --- |
| dense | 0.5975（余弦） | <1 ms | 需加载 95MB 模型 |
| sparse | 9.7571（BM25） | 0 ms | **不加载模型**，端到端 15ms |
| hybrid | 0.0328（RRF） | 2 ms | 共识文档被两路加权 |
| hybrid+rerank | 0.7060（sigmoid） | 1176 ms（6 对） | 约 196 ms/对 |

**检索评测**（12 题：10 可回答 + 2 无答案；真实 BGE；K=5，详见 `docs/experiments.md`）：

| 配置 | Recall@5 | MRR@5 | 平均延迟 |
| --- | --- | --- | --- |
| recursive-256-50 + dense | 1.000 | **0.850** | 8 ms |
| recursive-256-50 + sparse | 1.000 | 1.000 | 0 ms |
| recursive-512-64 + dense | 1.000 | 1.000 | 9 ms |
| fixed-512-64 + dense | 1.000 | 0.900 | 8 ms |

**必须说清楚的三点**：

1. 语料只有 2 篇文档 / 5–10 个 chunk，**指标已经饱和**（多数配置 Recall=1.0），
   这些数字只能证明"链路与指标口径正确"，**不能用来选型**。
2. 唯一有区分度的信号是 MRR：`recursive-256` 的 dense 排序不如 sparse 稳定，
   符合"小块 + 语义检索容易把相邻主题排到前面"的直觉，但样本太小，不下结论。
3. **生成质量指标（Faithfulness / Answer Relevance / Context Relevance）没有跑**：
   当前环境没有可用的 judge 模型，代码已实现（`evaluation/metrics_generation.py`），
   配好 Key 后可直接跑，但**不能拿假数据填表**。

## 8. 项目不足与改进方向

- **语料太小**：要到几百篇文档才能验证召回/延迟的规模效应；这是 P7 之后最该补的事。
- **生成链路**：`Answerer` 的分支全部由 `FakeLLM` 覆盖；**2026-12-13 起已用真实
  DeepSeek（`deepseek-chat`）跑通 CLI 与 API 端到端**（含引用、拒答、多轮改写、401/无 Key
  两条失败路径），证据见 [`docs/llm-integration.md`](docs/llm-integration.md)。仍未覆盖的是
  **规模与鲁棒性**：2 篇语料、单轮数次的样本不足以谈提示稳定性。
- **Flat 索引**：十万级需要换 HNSW/IVF，并重新评估召回损失。
- **上传即同步重建**：语料大时会阻塞请求，应换成后台任务 + 进度查询。
- **没有 OCR**：扫描版 PDF 明确不支持。
- **单机单进程**：模型常驻内存，多实例部署会重复加载（可换独立 embedding 服务）。
- **中文分词**：默认 char_bigram，未与 jieba 做同等条件下的对比实验。

## 9. 文档索引

| 文档 | 内容 |
| --- | --- |
| `docs/architecture.md` | 架构、目录、数据模型、失败模式 |
| `docs/design-p2.md` / `design-p3.md` | 索引与检索的设计决策 |
| `docs/evaluation.md` | 评测设计（指标定义、实验矩阵、反造假清单） |
| `docs/benchmarks.md` | 真实性能记录 |
| `docs/experiments.md` | 实验脚本产出的结果表 |
| `docs/interview-notes.md` | 每个模块的面试题与参考回答（30 题） |
