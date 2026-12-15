# 检索实验结果

> 由 `scripts/run_experiments.py` 生成（embedder=bge）。
> 评测集 `data/golden/qa.jsonl`：12 题（可回答 10 题），K=5。
> 命中判据：chunk 与证据区间重叠 ≥ 50%。

| 配置 | 模式 | chunk 数 | Precision@5 | Recall@5 | MRR@5 | HitRate@5 | 证据覆盖 | 平均延迟 | 构建耗时 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recursive-256-50+dense | dense | 10 | 0.200 | 1.000 | 0.850 | 1.000 | 1.000 | 8 ms | 606 ms |
| recursive-256-50+sparse | sparse | 10 | 0.200 | 1.000 | 1.000 | 1.000 | 1.000 | 0 ms | 216 ms |
| recursive-256-50+hybrid | hybrid | 10 | 0.200 | 1.000 | 0.900 | 1.000 | 1.000 | 8 ms | 225 ms |
| recursive-512-64+dense | dense | 6 | 0.240 | 1.000 | 1.000 | 1.000 | 1.000 | 9 ms | 304 ms |
| recursive-512-64+sparse | sparse | 6 | 0.240 | 1.000 | 1.000 | 1.000 | 1.000 | 0 ms | 265 ms |
| recursive-512-64+hybrid | hybrid | 6 | 0.240 | 1.000 | 1.000 | 1.000 | 1.000 | 9 ms | 265 ms |
| sliding-512-64+dense | dense | 6 | 0.260 | 1.000 | 1.000 | 1.000 | 1.000 | 8 ms | 301 ms |
| sliding-512-64+sparse | sparse | 6 | 0.260 | 1.000 | 1.000 | 1.000 | 1.000 | 0 ms | 293 ms |
| sliding-512-64+hybrid | hybrid | 6 | 0.260 | 1.000 | 1.000 | 1.000 | 1.000 | 10 ms | 293 ms |
| fixed-512-64+dense | dense | 5 | 0.240 | 1.000 | 0.900 | 1.000 | 1.000 | 8 ms | 273 ms |
| fixed-512-64+sparse | sparse | 5 | 0.240 | 1.000 | 1.000 | 1.000 | 1.000 | 0 ms | 260 ms |
| fixed-512-64+hybrid | hybrid | 5 | 0.240 | 1.000 | 0.900 | 1.000 | 1.000 | 10 ms | 252 ms |

共 12 组配置；Recall@K 最高的是 `recursive-256-50+dense`（1.000），平均延迟最低的是 `recursive-256-50+sparse`（0 ms）。样本量小，结论只能作为方向参考，不能当作定论。
