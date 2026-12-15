# P3 设计：Sparse / Hybrid / Rerank

> 在 P2（Dense 检索）之上增加两路互补与一层精排。本文只记录决策与边界。

## 1. 为什么默认分词是 char_bigram 而不是 jieba

| 方案 | 优点 | 代价 |
| --- | --- | --- |
| char_bigram | 零依赖、未登录词不会切错、可解释（"这两个字连续出现"） | 没有词级归并 |
| jieba | 词级语义更强、可加领域词典 | 需安装；企业文档里的产品名/编号容易切错 |

结论：bigram 作默认（能跑、可解释），jieba 作可插拔选项（同一接口，实验可对比）。
ASCII 片段整体当一个 token（`RAG` 不该被切成 `RA`/`AG`）。

## 2. 为什么 BM25 索引不落盘

倒排索引可以从 chunk 文本**确定性重建**。另存一份只会多一个需要校验一致性的产物
（而 `index_meta` 已经证明了"多一个产物就多一类不一致"）。
代价是启动时一次全量分词：6 条 chunk 毫秒级，十万条约几秒，可接受。

## 3. 融合：默认 RRF，weighted 保留

- 余弦 0–1、BM25 无上界，分数不可比 → 必须先归一化，而 min-max 惧离群值；
- RRF 只用名次，`Σ 1/(k+rank)`，k=60，无需按数据集调参；
- weighted 保留作为实验项，可暴露"两路分数尺度差异"的问题。

融合结果 `score` 是 RRF 分数（量级 0.01–0.03），**与余弦不可比**，
所以 `HybridRetriever` 刻意不接受 threshold——阈值应在单路生效。

## 4. 重排：只对 top-N

cross-encoder 无法预计算，实测 CPU 约 196 ms/对，N=20 即约 4 秒。
所以它只能接在召回之后；`top_n` 是"效果 vs 延迟"的旋钮，
且**重排救不回没召回的文档**。

## 5. 四种模式的分数语义（最容易踩的坑）

| 模式 | score | threshold 作用于 |
| --- | --- | --- |
| dense | 余弦 [0,1] | 余弦 |
| sparse | BM25（无上界） | BM25 分 |
| hybrid | RRF（~0.01） | **不生效** |
| hybrid+rerank | sigmoid (0,1) | 重排分 |

## 6. 文件

```
src/rag/retrieval/tokenizer.py   # Tokenizer 协议 + char_bigram / jieba
src/rag/retrieval/bm25.py        # 自实现 BM25（k1/b/idf 平滑）
src/rag/retrieval/sparse.py      # SparseRetriever
src/rag/retrieval/fusion.py      # RRF / min-max / weighted
src/rag/retrieval/hybrid.py      # HybridRetriever
src/rag/rerank/{base,bge,fake}.py
src/rag/retrieval/reranked.py    # 召回 + 重排
src/rag/retrieval/pipeline.py    # 四种模式的装配工厂（P4 API 复用）
scripts/search_index.py          # --mode dense|sparse|hybrid|hybrid+rerank
```
