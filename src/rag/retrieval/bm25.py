"""BM25 倒排索引（自己实现，不依赖 rank_bm25）。

公式（Robertson/Sparck Jones，带正 IDF 平滑）::

    score(q, d) = Σ_{t ∈ q} idf(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1-b + b·|d|/avgdl))
    idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

三个参数各自解决一个问题：

- ``k1``：词频饱和。tf 从 1 涨到 2 的收益，远大于从 9 涨到 10——防止一个词刷屏。
- ``b``：文档长度归一。长文档天然包含更多词，不归一的话"长就赢"。
- ``idf``：区分度。在几乎所有文档里都出现的词（"公司"、"员工"）贡献趋近 0。

``+1`` 的平滑保证 idf 恒为正：经典写法 ``ln((N-df+0.5)/(df+0.5))`` 在
df > N/2 时会变成负数，一个高频但相关的词反而会**扣分**，这是很多人踩过的坑。

索引是构建时一次性建好的**不可变**结构：语料变了就重建，不做增量更新——
增量维护 idf 与 avgdl 很容易出现"分数随插入顺序漂移"，那比重建更贵。
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from rag.retrieval.tokenizer import Tokenizer


@dataclass(frozen=True)
class BM25Params:
    k1: float = 1.5
    b: float = 0.75


class BM25Index:
    """不可变 BM25 倒排索引。"""

    def __init__(
        self,
        *,
        tokenizer: Tokenizer,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.tokenizer = tokenizer
        self.k1 = float(k1)
        self.b = float(b)

        self._ids: list[str] = []
        self._doc_len: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._df: Counter[str] = Counter()
        self._avgdl: float = 0.0
        self._built = False

    # ------------------------------------------------------------------ #
    # 构建
    # ------------------------------------------------------------------ #
    def build(self, ids: Sequence[str], texts: Sequence[str]) -> int:
        """建索引，返回实际收录的文档数（重复 id 只保留第一条）。"""
        if len(ids) != len(texts):
            raise ValueError(f"ids 与 texts 数量不一致：{len(ids)} vs {len(texts)}")

        seen: set[str] = set()
        postings: dict[str, list[tuple[int, int]]] = {}
        doc_len: list[int] = []
        kept_ids: list[str] = []

        for chunk_id, text in zip(ids, texts, strict=True):
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            row = len(kept_ids)
            tokens = self.tokenizer.tokenize(text)
            frequencies = Counter(tokens)
            kept_ids.append(chunk_id)
            doc_len.append(len(tokens))
            for term, tf in frequencies.items():
                postings.setdefault(term, []).append((row, tf))
                self._df[term] += 1

        self._ids = kept_ids
        self._doc_len = doc_len
        self._postings = postings
        self._avgdl = (sum(doc_len) / len(doc_len)) if doc_len else 0.0
        self._built = True
        return len(kept_ids)

    # ------------------------------------------------------------------ #
    # 检索
    # ------------------------------------------------------------------ #
    def idf(self, term: str) -> float:
        """恒为正的 IDF（见模块文档里的平滑说明）。"""
        total = len(self._ids)
        df = self._df.get(term, 0)
        if total == 0 or df == 0:
            return 0.0
        return math.log(1 + (total - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        """返回 ``[(chunk_id, score), ...]``，按分数降序、只保留分数 > 0 的结果。"""
        if not self._built:
            raise RuntimeError("BM25Index 尚未 build()")
        if top_k <= 0:
            raise ValueError(f"top_k 必须为正数，收到 {top_k}")

        terms = self.tokenizer.tokenize(query)
        if not terms or not self._ids:
            return []

        scores: dict[int, float] = {}
        for term in set(terms):
            idf = self.idf(term)
            if idf <= 0:
                continue
            for row, tf in self._postings.get(term, ()):
                doc_length = self._doc_len[row] or 1
                norm = 1 - self.b + self.b * doc_length / self._avgdl
                scores[row] = scores.get(row, 0.0) + idf * (
                    tf * (self.k1 + 1) / (tf + self.k1 * norm)
                )

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [(self._ids[row], float(score)) for row, score in ranked]

    # ------------------------------------------------------------------ #
    # 诊断
    # ------------------------------------------------------------------ #
    @property
    def size(self) -> int:
        return len(self._ids)

    @property
    def avgdl(self) -> float:
        return round(self._avgdl, 2)

    @property
    def vocabulary_size(self) -> int:
        return len(self._postings)

    def stats(self) -> dict[str, object]:
        return {
            "documents": self.size,
            "vocabulary": self.vocabulary_size,
            "avgdl": self.avgdl,
            "k1": self.k1,
            "b": self.b,
            "tokenizer": self.tokenizer.name,
        }
