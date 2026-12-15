"""确定性假 Reranker：字符 bigram 覆盖率。

用途与 ``FakeEmbedder`` 相同——把"重排这一步的编排"与"模型质量"解耦：
单测要验证的是"候选是否被重新排序、名次是否重编号、source 是否改成 rerank"，
这些和模型无关。

它给分的方式很朴素：query 的字符 bigram 有多大比例出现在候选里。
所以它只能识别字面重叠，**不能**替代真实 cross-encoder 做效果结论。
"""

from __future__ import annotations

from collections.abc import Sequence

from rag.rerank.base import RerankStats
from rag.schemas import Hit


class FakeReranker:
    """按字面覆盖率重排（确定性，无依赖）。"""

    model_id = "fake/lexical-reranker"

    def __init__(self) -> None:
        # 延迟导入：rag.retrieval.__init__ 会导入 pipeline，而 pipeline 又要导入 rerank，
        # 模块级导入会形成环。
        from rag.retrieval.tokenizer import CharBigramTokenizer

        self._tokenizer = CharBigramTokenizer()
        self.last_stats: RerankStats | None = None

    def rerank(
        self, query: str, hits: Sequence[Hit], *, top_k: int | None = None
    ) -> list[Hit]:
        items = list(hits)
        if not items:
            self.last_stats = RerankStats(n_pairs=0)
            return []

        query_terms = set(self._tokenizer.tokenize(query))
        scored: list[tuple[float, Hit]] = []
        for hit in items:
            if not query_terms:
                scored.append((0.0, hit))
                continue
            document_terms = set(self._tokenizer.tokenize(hit.text))
            overlap = len(query_terms & document_terms) / len(query_terms)
            scored.append((overlap, hit))

        scored.sort(key=lambda item: item[0], reverse=True)
        if top_k is not None:
            scored = scored[:top_k]

        self.last_stats = RerankStats(n_pairs=len(items), batch_size=len(items))
        return [
            hit.model_copy(update={"score": float(score), "rank": rank, "source": "rerank"})
            for rank, (score, hit) in enumerate(scored, start=1)
        ]
