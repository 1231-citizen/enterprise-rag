"""实验结果渲染：Markdown 表格 + 简单结论提示。

刻意不做"自动挑最优"——最优是按指标排序，不是按业务判断；
而且"只看总数不看方差"的结论最容易被面试官拆穿。
"""

from __future__ import annotations

from rag.evaluation.runner import ExperimentRow

HEADERS = [
    "配置",
    "模式",
    "chunk 数",
    "Precision@5",
    "Recall@5",
    "MRR@5",
    "HitRate@5",
    "证据覆盖",
    "平均延迟",
    "构建耗时",
]


def to_markdown(rows: list[ExperimentRow], *, k: int = 5) -> str:
    if not rows:
        return "_没有实验结果_"

    headers = [header.replace("@5", f"@{k}") for header in HEADERS]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row.name,
                    row.mode,
                    str(row.chunk_count),
                    f"{row.precision:.3f}",
                    f"{row.recall:.3f}",
                    f"{row.mrr:.3f}",
                    f"{row.hit_rate:.3f}",
                    f"{row.coverage:.3f}",
                    f"{row.avg_latency_ms:.0f} ms",
                    f"{row.build_ms} ms",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def best_by(rows: list[ExperimentRow], metric: str) -> ExperimentRow | None:
    if not rows:
        return None
    return max(rows, key=lambda row: getattr(row, metric))


def summarize(rows: list[ExperimentRow]) -> str:
    """给出一句**基于数据**的说明，不替用户下业务结论。"""
    if not rows:
        return ""
    best_recall = best_by(rows, "recall")
    fastest = min(rows, key=lambda row: row.avg_latency_ms)
    return (
        f"共 {len(rows)} 组配置；Recall@K 最高的是 `{best_recall.name}`"
        f"（{best_recall.recall:.3f}），平均延迟最低的是 `{fastest.name}`"
        f"（{fastest.avg_latency_ms:.0f} ms）。"
        "样本量小，结论只能作为方向参考，不能当作定论。"
    )
