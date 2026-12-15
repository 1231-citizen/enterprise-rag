"""多路检索的分数融合。

**为什么需要融合**：Dense 用余弦（0–1，语义相近但字面可能不重合），
BM25 用无上界的关键词分（字面精确但不懂同义词）。两路召回各有盲区，
融合能同时覆盖"问法不同"和"术语精确"两类查询。

**为什么默认用 RRF 而不是加权求和**：

两个分数根本不可比——余弦 0.62 和 BM25 3.4 谁更"好"没有意义，
加权前必须先归一化，而 min-max 归一化会被单个离群值扭曲
（一个极高分的文档会把其余全部压到接近 0）。

RRF 只用**名次**：``score(d) = Σ_routes 1 / (k + rank_routes(d))``，
k 起到"削弱头部差距"的作用（k=60 时第 1 名与第 2 名只差 0.0027）。
它没有超参需要按数据集调，因此是小团队做混合检索最稳的默认值。

代价：RRF 丢掉了"差多远"的信息——两路都排第 1 但分数悬殊的情况无法体现。
所以 ``weighted`` 作为可选实现保留，实验里对比。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

#: RRF 的默认平滑常数（原论文推荐 60）
DEFAULT_RRF_K = 60

#: 所有分数相同时的归一化结果（取中点，避免某一路被整体清零）
_FLAT_NORMALIZED = 0.5


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], *, k: int = DEFAULT_RRF_K
) -> dict[str, float]:
    """RRF：只用名次融合。

    :param rankings: 每一路的 chunk_id 有序列表（名次从 1 开始）
    :param k: 平滑常数，越大头部差距越小
    """
    if k <= 0:
        raise ValueError(f"RRF 的 k 必须为正数，收到 {k}")

    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


def min_max_normalize(scores: Mapping[str, float]) -> dict[str, float]:
    """把一路分数线性压到 [0, 1]。

    全部相等时返回 0.5：如果返回全 0，这一路在加权融合里等于被静音，
    而那通常是"这一路没有区分度"，不是"这一路没有用"。
    """
    if not scores:
        return {}

    values = list(scores.values())
    low, high = min(values), max(values)
    if high - low < 1e-12:
        return dict.fromkeys(scores, _FLAT_NORMALIZED)
    return {key: (value - low) / (high - low) for key, value in scores.items()}


def weighted_fusion(
    score_maps: Sequence[Mapping[str, float]],
    weights: Sequence[float],
) -> dict[str, float]:
    """归一化后加权求和。权重个数必须与分数路数一致。"""
    if len(score_maps) != len(weights):
        raise ValueError(f"分数路数 {len(score_maps)} 与权重数 {len(weights)} 不一致")

    fused: dict[str, float] = {}
    for scores, weight in zip(score_maps, weights, strict=True):
        if weight == 0:
            # 权重为 0 的一路不参与：否则会把"0 分条目"注入结果，
            # 让下游误以为这个文档也被这一路看见过
            continue
        for chunk_id, value in min_max_normalize(scores).items():
            fused[chunk_id] = fused.get(chunk_id, 0.0) + weight * value
    return fused
