"""检索指标：Precision@K / Recall@K / MRR@K / HitRate@K / 证据覆盖率。

**命中判据**：chunk 与某条证据的字符区间重叠比例 ≥ ``MIN_OVERLAP``（默认 0.5）。
这个阈值写在常量里、不随实验调整——否则不同配置用不同判据，结果就不可比。

**为什么要证据覆盖率**：换 chunk_size 之后，一条证据可能被切成 2 块，
"命中 chunk 数 / K" 会失真；按字符覆盖率算则与切分方式无关，
是跨 chunk 配置唯一公平的口径。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from rag.evaluation.dataset import EvidenceRef
from rag.schemas import Chunk

#: 判定"该 chunk 命中了该证据"的最小重叠比例
MIN_OVERLAP = 0.5


def overlap_ratio(chunk: Chunk, evidence: EvidenceRef) -> float:
    """chunk 覆盖了这条证据的多少比例。"""
    if chunk.doc_id != evidence.doc_id or evidence.length <= 0:
        return 0.0
    start = max(chunk.char_start, evidence.char_start)
    end = min(chunk.char_end, evidence.char_end)
    if end <= start:
        return 0.0
    return (end - start) / evidence.length


@dataclass
class RetrievalScore:
    precision: float = 0.0
    recall: float = 0.0
    mrr: float = 0.0
    hit_rate: float = 0.0
    coverage: float = 0.0
    #: 命中的证据下标（调试用）
    matched: list[int] = field(default_factory=list)


def score_retrieval(
    ranked_chunks: list[Chunk],
    evidence: list[EvidenceRef],
    *,
    k: int,
    min_overlap: float = MIN_OVERLAP,
) -> RetrievalScore:
    """对一条问题的 top-k 结果打分。

    :param ranked_chunks: 已按分数降序排列的 chunk（最多取前 k 个）
    """
    top = ranked_chunks[:k]
    if not evidence:
        # 无答案题：检索层不判对错
        return RetrievalScore()

    matched_chunks = 0
    first_hit_rank = 0
    covered: list[float] = []
    matched_evidence: set[int] = set()

    for index, chunk in enumerate(top, start=1):
        best = 0.0
        for position, ref in enumerate(evidence):
            ratio = overlap_ratio(chunk, ref)
            if ratio >= min_overlap:
                matched_evidence.add(position)
            best = max(best, ratio)
        if best >= min_overlap:
            matched_chunks += 1
            if first_hit_rank == 0:
                first_hit_rank = index

    for ref in evidence:
        best = 0.0
        for chunk in top:
            best = max(best, overlap_ratio(chunk, ref))
        covered.append(min(best, 1.0))

    total_evidence = len(evidence)
    return RetrievalScore(
        precision=matched_chunks / max(k, 1),
        recall=len(matched_evidence) / total_evidence,
        mrr=(1.0 / first_hit_rank) if first_hit_rank else 0.0,
        hit_rate=1.0 if first_hit_rank else 0.0,
        coverage=sum(covered) / total_evidence,
        matched=sorted(matched_evidence),
    )


def aggregate(scores: list[RetrievalScore]) -> dict[str, float]:
    """对多条问题取平均（空列表返回全 0，不抛错）。"""
    if not scores:
        return {"precision": 0.0, "recall": 0.0, "mrr": 0.0, "hit_rate": 0.0, "coverage": 0.0}
    count = len(scores)
    return {
        "precision": round(sum(item.precision for item in scores) / count, 4),
        "recall": round(sum(item.recall for item in scores) / count, 4),
        "mrr": round(sum(item.mrr for item in scores) / count, 4),
        "hit_rate": round(sum(item.hit_rate for item in scores) / count, 4),
        "coverage": round(sum(item.coverage for item in scores) / count, 4),
    }
