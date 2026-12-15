# P2 设计：Embedding + FAISS 索引 + Dense Retrieval

> 状态：待评审。评审通过后按 §7 的顺序逐模块实现，每个模块跑一次测试。
> 本文档只描述设计，不含实现代码。

---

## 1. 现状核对（已读代码，非猜测）

| 已有 | 位置 | P2 如何复用 |
| --- | --- | --- |
| 四层配置合并 + `extra="forbid"` | `src/rag/config.py` | 只**新增字段**，不改合并逻辑 |
| `RagError` 异常体系（code + http_status） | `src/rag/exceptions.py` | 新增 5 个异常子类，沿用 code 约定 |
| `contextvars` 日志 + request_id | `src/rag/logging.py` | builder/retriever 直接打点 |
| `LoadedDocument` / `Chunk` / `IngestResult` | `src/rag/schemas.py` | `Chunk` 原样作为检索与引用的最小单位；**新增 `Hit`** |
| `prepare_document()` → `PreparedDocument(document, chunks, result)` | `src/rag/ingestion/pipeline.py` | build_index 直接调用，不重复实现解析 |
| `inspect_chunking.py` 的 CLI 风格（`_variant` / `format_table`） | `scripts/` | 两个新脚本沿用同一套参数与输出风格 |
| pytest 配置（`pythonpath=src`、`slow`/`integration` 标记） | `pyproject.toml` | 真实模型测试打 `@pytest.mark.slow` |

**确认不存在**、P2 需要新建的：`Hit`、Embedder、VectorStore、Chunk 的持久化（SQLite）、索引元数据。

环境实测（本机 `bge_train`）：

```
numpy 2.2.6 · torch 2.12.0+cu126 (CUDA 可用) · faiss 1.13.2 · sentence-transformers 5.4.1
hf-mirror.com / huggingface.co 均可直连（HEAD 200，0.3–0.9s）
本地已有一份完整 ST 格式模型：bge-base-zh-v1.5（768 维，max_pos 512，409MB）
```

---

## 2. 扩展设计

### 2.1 五个接口，各自只做一件事

```
Embedder      : 文本 → 归一化 float32 向量        （不关心检索、不关心存储）
VectorStore   : 向量 → (id, score)               （不关心文本来自哪）
ChunkStore    : chunk_id → Chunk 元数据          （不关心向量）
DenseRetriever: 编排上面三者                      （不关心 HTTP）
IndexBuilder  : 编排 P1 管道 + Embedder + 两个 Store + 原子发布
```

接口抽象的直接收益：单测用 `FakeEmbedder` + 真 FAISS + 内存 SQLite 就能跑完整链路，
**不需要下载模型**；真模型只出现在一个 `@pytest.mark.slow` 集成测试里。

### 2.2 Embedder（`embeddings/base.py`）

```python
class Embedder(Protocol):
    model_id: str          # "BAAI/bge-small-zh-v1.5"
    revision: str          # HF revision，进缓存键与 meta
    dim: int
    normalize: bool
    max_seq_length: int    # token 数，不是字符数

    def encode_documents(self, texts: Sequence[str], *, batch_size: int | None = None) -> np.ndarray
    def encode_query(self, text: str) -> np.ndarray
```

- **文档 / 查询分开两个方法**，因为二者在 BGE 上的处理不等价：文档侧永远不加前缀，
  查询侧是否加指令前缀由 `embedding.query_prefix` 决定，**默认空字符串**。
  BGE v1.5 官方说法是 v1.5 起指令非必需，我不替模型做决定——默认不加，
  并在 P7 用同一批问题做一次「加/不加」的 A/B，用数据说话。
- **归一化自己算**（`l2_normalize`），不用 `normalize_embeddings=True`：
  一来可测，二来能对空文本返回零向量而不产生 NaN，三来 mock 时行为一致。
- **截断按 token 检测**：用模型自带 tokenizer 统计 `input_ids` 长度，
  超过 `max_seq_length` 的文本计数并在 `EncodeStats` 里报告。
  512 字符的中文块通常 300–400 token，但代码块/英文段落可能超限——**字符数不能代表 token 数**。
- 空文档文本 → 零向量（余弦恒为 0，永远过不了阈值），计入 `n_empty`；
  空查询 → 抛 `EmbeddingError`（查询为空是调用方的 bug，不该静默）。
- `EncodeStats`：`n_texts / n_truncated / n_empty / max_tokens / elapsed_ms / batch_size / texts_per_sec`。
  挂在 `embedder.last_stats`（与 P1 的 `splitter.last_dropped` 同一套约定，仅作诊断）。

### 2.3 Embedding Cache（`embeddings/cache.py`）

装饰器模式，`CachedEmbedder` 本身实现 `Embedder`，内部持有一个真实 embedder：

```python
key = sha256(f"{model_id}@{revision}|dim={dim}|norm={normalize}|mode={doc|query}|prefix={p}|{text}")
```

- 模型名 / revision / 维度 / 归一化 / 模式 / 前缀**全部进键**，换模型不可能复用旧向量。
- 后端抽象：`CacheBackend`（`get_many` / `set_many`），实现两个——
  `MemoryCache`（LRU，测试与短会话）和 `SqliteCache`（持久化，`cache.db`，zip 压缩 BLOB）。
- 批量接口优先：一次 `get_many(keys)` 决定哪些要算，算完一次 `set_many`。
- 命中率记在 `cache.stats`（hits / misses / hit_rate），build 结束时打印并写进报告。

### 2.4 VectorStore（`storage/vector_store/`）

```python
class VectorStore(Protocol):
    dim: int
    n_vectors: int
    def add(self, vectors: np.ndarray, ids: Sequence[str]) -> AddReport
    def search(self, query: np.ndarray, top_k: int) -> list[list[ScoredId]]
    def save(self, directory: Path) -> None
    @classmethod
    def load(cls, directory: Path) -> "FAISSVectorStore"
```

- **FAISS 的 ID 是 int64，业务 ID 是字符串**：`IndexFlatIP` 用「行号」作为 label，
  自维护 `id_map: list[str]`（`id_map.json`），检索回来先查表再交给 ChunkStore。
  不把字符串塞进 FAISS（`IndexIDMap2` 也只支持 int64，且改动后难做一致性校验）。
- 重复 ID：默认 `skip` 并计数（重建幂等），`on_duplicate_id=error` 可切换为抛错。
- 维度不匹配、空索引（`n_vectors=0` → 返回空列表并 warn）、`top_k > n_vectors` 都要有明确行为。
- 距离度量：`distance_metric = "cosine_via_inner_product"`，即**归一化后的内积 = 余弦**。
  score ∈ [-1, 1]，原样返回，不做 min-max 变换。

### 2.5 index_meta.json

```json
{
  "meta_version": 1,
  "index_version": "20261213T160530Z-a1b2c3d4",
  "embedding_model": "BAAI/bge-small-zh-v1.5",
  "model_revision": "main@<sha 或 unknown>",
  "embedding_dimension": 512,
  "normalize_embeddings": true,
  "distance_metric": "cosine_via_inner_product",
  "index_type": "IndexFlatIP",
  "chunk_count": 213,
  "corpus_hash": "sha256:9f2c...",
  "chunking_strategy": "recursive",
  "chunk_size": 512,
  "chunk_overlap": 64,
  "created_at": "2026-12-13T16:05:30Z",
  "build_elapsed_ms": 8123,
  "faiss_index_sha256": "...",
  "id_map_sha256": "..."
}
```

`corpus_hash = sha256(json.dumps({"docs": sorted(doc_sha256), "chunking": {...}}, sort_keys=True))`。

**加载时校验顺序**（任一失败抛 `IndexMismatchError` / `IndexCorruptError`，绝不静默）：

1. 三个文件齐全 → 2. `meta_version` 兼容 → 3. 文件 sha256 与 meta 一致 →
4. `index.d == embedding_dimension == config.dim` →
5. `index.ntotal == len(id_map) == chunk_count` →
6. 模型 / 归一化 / 度量 / 切分参数与当前配置一致 →
7. （传了 ChunkStore 时）chunk_id 全部能在库里找到。

### 2.6 索引目录与原子发布

```
data/index/
  CURRENT                       # 一行文本：versions/20261213T160530Z-a1b2c3d4
  versions/
    20261213T160530Z-a1b2c3d4/
      index.faiss
      id_map.json
      index_meta.json
```

构建：写 `.tmp-<uuid>/` → **重新加载校验** → 同卷 rename 成正式版本目录 → 原子替换 `CURRENT`
（`os.replace` 一个几字节的文本文件，Windows 上也可靠）→ 可选清理旧版本。

为什么不用「直接覆盖 index 目录」：Windows 上目录 rename 会被打开的文件句柄阻塞，
而指针文件只有一次几字节的替换。顺带得到回滚能力（`CURRENT` 指回旧版本即可）。

### 2.7 DenseRetriever（`retrieval/dense.py`）

```python
class DenseRetriever:
    def __init__(self, embedder: Embedder, store: VectorStore, chunks: ChunkStore,
                 version: str, *, top_k=20, threshold=0.35)
    def retrieve(self, query: str, *, top_k=None, threshold=None) -> RetrievalResult
```

流程：`encode_query` → `store.search(top_k)` → `id_map` → `chunks.get_chunks(version, ids)`
→ 阈值过滤 → 打包 `Hit[]`（rank 1-based、source="dense"）→ 返回 `RetrievalResult(hits, timings)`。

`hit.rank` 是**过滤后**的名次，MRR 用 `1/rank`；`timings` 记录
`query_embed_ms / search_ms / fetch_ms / total_ms`，直接进 P7 的性能表。

---

## 3. 新增与修改的文件

**新增**

```
src/rag/embeddings/{__init__,base,bge,fake,cache}.py
src/rag/storage/{__init__,db,chunk_store}.py
src/rag/storage/vector_store/{__init__,base,faiss_store}.py
src/rag/index/{__init__,builder}.py
src/rag/retrieval/{__init__,dense}.py
scripts/build_index.py
scripts/search_index.py
tests/unit/test_embeddings.py
tests/unit/test_embedding_cache.py
tests/unit/test_chunk_store.py
tests/unit/test_faiss_store.py
tests/unit/test_dense_retriever.py
tests/unit/test_index_builder.py
tests/integration/test_real_bge.py
docs/design-p2.md
```

**修改（只做加法）**

| 文件 | 改动 | 兼容性 |
| --- | --- | --- |
| `src/rag/schemas.py` | 新增 `Hit`、`RetrievalTimings` | 纯新增 |
| `src/rag/config.py` | `embedding` 加 `max_seq_length/revision/local_files_only`；新增 `index`、`storage` 两段；`dim` 改为"期望值"并在加载模型时校验 | 默认值补齐，旧 YAML 仍可加载 |
| `config/settings.yaml` | 同步上述字段 | 同上 |
| `src/rag/exceptions.py` | 新增 `EmbeddingError` `ModelLoadError` `VectorStoreError` `IndexMismatchError` `IndexCorruptError` `ChunkStoreError` | 纯新增 |
| `docs/interview-notes.md` | 追加 P2 的 12 道题 | — |

**不动**：`ingestion/*`、`text_utils.py`、`logging.py`、`exceptions` 既有类、P1 全部测试。

---

## 4. 模块依赖关系

```
config ──┬─> embeddings.base ──> embeddings.bge ──> sentence_transformers
         │        └────────────> embeddings.cache ──> storage.db(sqlite)
         │
         ├─> storage.db ──> storage.chunk_store
         ├─> storage.vector_store.base ──> faiss_store ──> faiss
         ├─> ingestion.pipeline (P1, 不改)
         │
         └─> retrieval.dense ──> (Embedder, VectorStore, ChunkStore)

index.builder ──> ingestion.pipeline + embeddings + vector_store + chunk_store
scripts/*     ──> config + index.builder + retrieval.dense
```

依赖方向仍然单向：`retrieval` 只依赖接口，不依赖 `faiss`；`builder` 是唯一同时认识所有实现的地方
（组装点在最高层，才能替换任意一件）。

---

## 5. 关键数据结构如何衔接

```
P1: File ──> LoadedDocument ──> Chunk[]                     （已有）
                                  │ chunk_id
P2:                               ├──> SQLite.chunks(version, chunk_id)  ← 文本/页码/来源
                                  └──> FAISS 行号 ──> id_map.json[row] = chunk_id
                                                        │
检索: query ──> embed ──> FAISS(top_k) ──> (row, score) ──┘
                                   └──> chunk_id ──> SQLite ──> Chunk ──> Hit
```

新增数据结构：

```python
class Hit(BaseModel):            # 扁平，直接可序列化为 API 响应
    chunk_id: str; score: float; rank: int; source: str
    text: str; filename: str; doc_id: str
    page_no: int; page_end: int; section: str | None
    @classmethod
    def from_chunk(cls, chunk: Chunk, score: float, rank: int, source: str) -> "Hit": ...

class ScoredId(BaseModel):       # VectorStore 的返回单元，不带文本
    id: str; score: float; row: int

class AddReport(BaseModel):
    added: int; skipped_duplicate: int; skipped_empty: int

class RetrievalResult(BaseModel):
    hits: list[Hit]; timings: RetrievalTimings; total_scanned: int
```

`Hit` 与 `Chunk` 字段有重叠是有意的：`Chunk` 是存储层事实，`Hit` 是**一次检索的视图**
（带分数、名次、来源），两者生命周期不同，硬合并会让 `Chunk` 长出与存储无关的字段。

### SQLite schema（`user_version = 1`）

```sql
documents(doc_id PK, filename, doc_type, sha256 UNIQUE, n_chars, n_pages, created_at)

chunks(version, chunk_id, doc_id→documents, chunk_index, text, char_start, char_end,
       page_no, page_end, token_count, strategy, size, overlap, section,
       PRIMARY KEY(version, chunk_id))
CREATE INDEX idx_chunks_version ON chunks(version);

index_versions(version PK, created_at, chunk_count, corpus_hash, path, active)
```

`PRIMARY KEY(version, chunk_id)` 而不是 `chunk_id`：同一份文本在不同切分参数下 chunk_id 会变，
但跨版本可能有交集；用复合主键才既支持回滚、又不会互相覆盖。

---

## 6. 与既有设计的三处冲突及处理

| # | 冲突 | 处理 |
| --- | --- | --- |
| 1 | `EmbeddingConfig.dim = 512` 是**配置**，但真实维度由模型决定（本地兜底模型是 768） | `dim` 降级为"期望值"：加载模型后比对，不一致时抛 `ModelLoadError` 并提示改配置，**不自动覆盖**（静默改配置会让索引元数据不可信） |
| 2 | `paths.index_dir` 原本语义是"索引目录"，现在变成"版本根目录 + CURRENT" | 保持配置名不变，`index.versions_dir` 由它派生；CLI `--output` 语义仍是"索引根"，老路径不会失效 |
| 3 | `retrieval.score_threshold=0.35` 当初是占位值 | 明确其含义为"归一化后的余弦"，并在 P2 实测后回到 `docs/experiments.md` 校准；不在此阶段拍死 |

---

## 7. 分阶段开发计划

| 阶段 | 内容 | 验收（必须真实跑） | 测试 |
| --- | --- | --- | --- |
| **P2.1** | `Embedder` 协议 + `BGEEmbedder` + `FakeEmbedder` + `EncodeStats` | 真模型编码 1 条中文 → 打印 dim=512、耗时；CPU 与 `cuda` 各跑一次 | 维度、dtype、L2 范数=1、批量=逐条、空文本、截断计数 |
| **P2.2** | `EmbeddingCache` 装饰器 + 内存/SQLite 后端 | 第二次编码同一批文本，命中率 > 0 | 命中、换模型失效、批量 get/set、命中率统计 |
| **P2.3** | SQLite `db.py` + `ChunkStore` | 写入 P1 产物 → 读回 → `Chunk` 逐字段比对 | 写入/读取/版本隔离/删版本/统计 |
| **P2.4** | `FAISSVectorStore` + `index_meta` + 原子发布 | 建 200 向量 → 存 → 重载 → top-k 完全一致 | 增删查、保存加载、维度不匹配、重复 ID、空索引、meta 校验拒绝 |
| **P2.5** | `Hit` + `DenseRetriever` | FakeEmbedder 造 3 个语义簇，query 命中预期 chunk | Top-K、阈值、rank、source、空索引、元数据映射 |
| **P2.6** | `build_index.py` / `search_index.py` | **真 BGE + 真语料**完整跑通，输出 5 条带分数的结果 | CLI 参数、`--force`、索引不存在时报错 |
| **P2.7** | 性能与文档 | 记录真实耗时/吞吐/命中率，写入 README 素材 | 全量 `pytest -q` + `ruff check` |

合计约 **4 个工作日**。每个阶段结束都跑一次 `pytest -q`，保证 P1 的 61 个测试始终绿。

---

## 8. 技术风险与对策

| 风险 | 实测/判断 | 对策 |
| --- | --- | --- |
| 模型下载失败 | hf 与 hf-mirror 均可达（实测 200） | 默认走 `cache_folder`；失败时 `HF_ENDPOINT=https://hf-mirror.com`；再不行用本地 `bge-base-zh-v1.5`（768 维）离线兜底，**但必须改 `dim` 并重建索引** |
| CPU 编码慢 | 待实测（bge-small，batch 32，预计 30–80 条/秒） | 批量编码 + 缓存；`--batch-size` 可调；先测后调 |
| ST 5.4.1 API 变动 | `encode(...)` 仍支持 `normalize_embeddings`，但我们自己归一化 | 只依赖 `encode(..., convert_to_numpy=True)` + `tokenizer` + `max_seq_length` 三个稳定点 |
| Windows 原子替换 | 目录 rename 可能被句柄阻塞 | 版本目录 + `CURRENT` 指针文件，`os.replace` 只换几字节 |
| FAISS × numpy 2.x | faiss 1.13.2 官方支持 numpy≥2 | 入参统一 `np.ascontiguousarray(dtype=np.float32)` |
| SQLite 并发 | build 与 search 可能同时开库 | WAL + `busy_timeout=5000` + 写操作单事务 |
| 字符数 ≠ token 数 | 512 字符中文约 300–400 token，代码块可能超 512 | 用 tokenizer 做 token 级截断检测，超限比例 >5% 时 build 阶段告警 |
| 索引与库不一致 | 重建后旧 chunk 仍在库 | 复合主键 + `index_versions` + 加载时抽样校验 chunk_id 存在性 |
| 单测依赖模型 | 会拖慢并需要网络 | 全部单测用 `FakeEmbedder`；真实模型只有一个 `@pytest.mark.slow` 集成测试 |

---

## 9. 本阶段要讲清的原理（对应 P2.1–P2.4 的讲解）

| 问题 | 落在哪一步 |
| --- | --- |
| Embedding 原理、对比学习、为什么语义近的向量也近 | P2.1 |
| BGE 的 512 维意味着什么、与普通 sentence embedding 的差别 | P2.1 |
| 余弦 vs 内积、为什么必须 L2 归一化 | P2.1 / P2.4 |
| IndexFlatIP 怎么工作、Flat vs HNSW | P2.4 |
| 为什么向量库还要存元数据 | P2.3 / P2.4 |
| 模型升级后旧索引怎么办 | P2.4（meta 校验 + 版本目录） |
| 大规模文档怎么加速 Embedding | P2.6 / P2.7（批量、缓存、并行、量化） |
