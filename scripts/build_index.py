#!/usr/bin/env python
"""构建向量索引。

用法::

    python scripts/build_index.py                                  # 默认语料 + 默认配置
    python scripts/build_index.py --corpus data/corpus --device cuda
    python scripts/build_index.py --batch-size 64 --no-cache
    python scripts/build_index.py --force                          # 语料没变也重建
    python scripts/build_index.py --json out/build.json

退出码：0 成功；2 领域错误（配置/语料/索引）；1 未预期异常。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag.config import load_config
from rag.embeddings import create_embedder
from rag.exceptions import RagError
from rag.index import IndexBuilder
from rag.logging import setup_logging


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建 RAG 向量索引（FAISS）")
    parser.add_argument("--config", default=None, help="实验配置（深合并到 settings.yaml）")
    parser.add_argument("--corpus", default=None, help="语料目录，默认 paths.corpus_dir")
    parser.add_argument("--output", default=None, help="索引根目录，默认 paths.index_dir")
    parser.add_argument("--batch-size", type=int, default=None, dest="batch_size")
    parser.add_argument("--device", default=None, help="cpu 或 cuda")
    parser.add_argument("--force", action="store_true", help="语料未变化也强制重建")
    parser.add_argument("--no-cache", action="store_true", help="关闭 embedding 缓存")
    parser.add_argument(
        "--keep-last", type=int, default=2, dest="keep_last", help="保留最近几个版本"
    )
    parser.add_argument("--log-level", default="INFO", dest="log_level")
    parser.add_argument("--json", default=None, help="把构建报告写入 JSON 文件")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    overrides: dict[str, dict[str, object]] = {}
    if args.device:
        overrides.setdefault("embedding", {})["device"] = args.device
    if args.batch_size:
        overrides.setdefault("embedding", {})["batch_size"] = args.batch_size

    try:
        config = load_config(args.config, overrides=overrides or None)
    except RagError as exc:
        print(f"[{exc.code}] {exc.message}", file=sys.stderr)
        return 2

    setup_logging(args.log_level)
    corpus = Path(args.corpus) if args.corpus else config.paths.corpus_root

    try:
        started = time.perf_counter()
        # 懒加加载：语料未变时直接复用索引，不应该先花 6 秒加载模型
        embedder = create_embedder(
            config.embedding, load=False, with_cache=not args.no_cache
        )
        report = IndexBuilder(config, embedder).build(
            corpus,
            output_root=args.output,
            batch_size=args.batch_size,
            force=args.force,
            keep_last=args.keep_last,
        )
    except RagError as exc:
        print(f"[{exc.code}] {exc.message}", file=sys.stderr)
        return 2

    load_ms = getattr(embedder, "load_ms", None)
    total_ms = int((time.perf_counter() - started) * 1000)

    print("=" * 62)
    print(f"索引版本 : {report.version}{'（复用已有索引）' if report.skipped else ''}")
    print(f"索引目录 : {report.index_dir}")
    print(f"语料     : {corpus}")
    print(f"文档/chunk: {report.doc_count} / {report.chunk_count}（去重 {report.deduplicated}）")
    print(f"向量维度 : {report.dim}  模型: {config.embedding.model}")
    if load_ms is not None:
        print(f"模型加载 : {load_ms} ms")
    print(f"编码耗时 : {report.embed_ms} ms（{report.texts_per_sec} 条/秒）")
    print(f"缓存命中 : {report.cache_hit_rate * 100:.1f}%")
    print(f"超长截断 : {report.truncated} 条")
    print(f"总耗时   : {total_ms} ms")
    print(f"语料指纹 : {report.corpus_hash}")
    print("=" * 62)

    if args.json:
        payload = report.to_dict() | {"total_ms": total_ms, "model": config.embedding.model}
        target = Path(args.json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"报告已写入：{target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
