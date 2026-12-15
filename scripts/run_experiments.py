#!/usr/bin/env python
"""跑检索实验矩阵，输出 Markdown 表格。

用法::

    python scripts/run_experiments.py --embedder fake
    python scripts/run_experiments.py --embedder bge --output docs/experiments.md
    python scripts/run_experiments.py --modes dense,sparse,hybrid \
        --chunkings "recursive:256:50,recursive:512:64"

**不伪造数据**：脚本只输出它真的跑出来的数字；样本量小会在报告里注明。
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag.config import ChunkingConfig, load_config
from rag.embeddings import FakeEmbedder, create_embedder
from rag.evaluation import load_golden_set, run_matrix, summarize, to_markdown
from rag.exceptions import RagError
from rag.logging import setup_logging


def parse_chunkings(raw: str) -> list[ChunkingConfig]:
    result: list[ChunkingConfig] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 3:
            raise ValueError(f"chunking 格式应为 strategy:size:overlap，收到 {item!r}")
        strategy, size, overlap = parts
        result.append(
            ChunkingConfig(strategy=strategy, size=int(size), overlap=int(overlap))
        )
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="跑 RAG 检索实验矩阵")
    parser.add_argument("--config", default=None)
    parser.add_argument("--corpus", default=None, help="语料目录，默认 paths.corpus_dir")
    parser.add_argument("--golden", default="data/golden/qa.jsonl")
    parser.add_argument("--embedder", default="fake", choices=["fake", "bge"])
    parser.add_argument("--modes", default="dense,sparse,hybrid")
    parser.add_argument(
        "--chunkings",
        default="recursive:256:50,recursive:512:64,sliding:512:64,fixed:512:64",
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", default=None, help="Markdown 输出路径")
    parser.add_argument("--json", default=None, help="原始结果 JSON 输出路径")
    parser.add_argument("--log-level", default="WARNING")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level)

    try:
        config = load_config(args.config)
        corpus = Path(args.corpus) if args.corpus else config.paths.corpus_root
        questions, warnings = load_golden_set(ROOT / args.golden, corpus)
        modes = [item.strip() for item in args.modes.split(",") if item.strip()]
        chunkings = parse_chunkings(args.chunkings)
    except (RagError, ValueError) as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2

    for warning in warnings:
        print(f"[warn] {warning}", file=sys.stderr)

    embedder = (
        FakeEmbedder(dim=config.embedding.dim)
        if args.embedder == "fake"
        else create_embedder(config.embedding)
    )

    with tempfile.TemporaryDirectory(prefix="rag-eval-") as tmp:
        rows = run_matrix(
            config,
            questions=questions,
            embedder=embedder,
            chunkings=chunkings,
            modes=modes,
            workdir=Path(tmp),
            k=args.k,
        )

    markdown = to_markdown(rows, k=args.k)
    print(markdown)
    print()
    print(summarize(rows))

    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        header = (
            "# 检索实验结果\n\n"
            f"> 由 `scripts/run_experiments.py` 生成（embedder={args.embedder}）。\n"
            f"> 评测集 `{args.golden}`：{len(questions)} 题"
            f"（可回答 {sum(1 for q in questions if q.answerable)} 题），K={args.k}。\n"
            "> 命中判据：chunk 与证据区间重叠 ≥ 50%。\n\n"
        )
        target.write_text(header + markdown + "\n\n" + summarize(rows) + "\n", encoding="utf-8")
        print(f"已写入：{target}")

    if args.json:
        target = Path(args.json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps([row.to_dict() for row in rows], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"已写入：{target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
