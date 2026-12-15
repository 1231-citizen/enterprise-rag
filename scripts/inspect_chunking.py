#!/usr/bin/env python
"""切分效果检查工具（Phase 1 的验收手段）。

用法示例::

    # 单文件，默认配置
    python scripts/inspect_chunking.py --file data/corpus/sample_handbook.md

    # 指定参数
    python scripts/inspect_chunking.py --file a.md --strategy sliding --size 384 --overlap 96

    # 三种策略横向对比（同一份文档、同一组 size/overlap）
    python scripts/inspect_chunking.py --file a.md --compare

    # 整个目录统计，并把结果写成 JSON（便于后续实验归档）
    python scripts/inspect_chunking.py --dir data/corpus --json out/chunks.json

它**不写数据库、不加载模型**，所以能在几毫秒内反复试参数——这正是"切分调参"
应该有的反馈速度。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.config import ChunkingConfig, load_config
from rag.exceptions import RagError
from rag.ingestion import STRATEGIES, ingest_directory, prepare_document
from rag.logging import setup_logging
from rag.schemas import Chunk, IngestResult


def _variant(config: ChunkingConfig, **updates: object) -> ChunkingConfig:
    """在已有配置上覆盖若干字段。

    必须走 ``model_validate`` 而不是 ``model_copy(update=...)``：
    后者跳过校验器，会让非法参数（如 overlap ≥ size）悄悄溜进实验。
    """
    merged = config.model_dump()
    merged.update({key: value for key, value in updates.items() if value is not None})
    return ChunkingConfig.model_validate(merged)


def format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [
        max([_display_width(headers[index])] + [_display_width(row[index]) for row in rows])
        for index in range(len(headers))
    ]
    lines = ["  ".join(_pad(headers[i], widths[i]) for i in range(len(headers)))]
    lines.append("  ".join("-" * widths[i] for i in range(len(headers))))
    for row in rows:
        lines.append("  ".join(_pad(row[i], widths[i]) for i in range(len(row))))
    return "\n".join(lines)


def _display_width(text: str) -> int:
    """中文按 2 个字符宽度计算，避免表格错位。"""
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _display_width(text))


def describe(result: IngestResult) -> list[str]:
    return [
        result.filename,
        str(result.n_chars),
        str(result.n_pages),
        str(result.n_chunks),
        f"{result.avg_chunk_chars:.0f}",
        str(result.min_chunk_chars),
        str(result.max_chunk_chars),
        str(result.n_dropped),
        f"{result.elapsed_ms}ms",
    ]


HEADERS = ["文件", "字符", "页", "chunk", "均长", "最短", "最长", "丢弃", "耗时"]


def show_chunks(chunks: list[Chunk], limit: int) -> None:
    print(f"\n前 {min(limit, len(chunks))} 个 chunk 预览：")
    for chunk in chunks[:limit]:
        preview = chunk.text[:70].replace("\n", "⏎")
        print(
            f"  [{chunk.chunk_index:>3}] p.{chunk.page_no} "
            f"{chunk.char_start:>6}-{chunk.char_end:<6} "
            f"{len(chunk.text):>4}字 {chunk.token_count:>4}tok | {preview}"
        )


def run_single(args: argparse.Namespace, config: ChunkingConfig) -> int:
    prepared = prepare_document(args.file, config)
    print(format_table(HEADERS, [describe(prepared.result)]))
    show_chunks(prepared.chunks, args.show)
    if args.json:
        payload = {
            "chunking": config.model_dump(),
            "document": {
                "doc_id": prepared.document.doc_id,
                "filename": prepared.document.filename,
                "n_chars": prepared.document.n_chars,
                "n_pages": prepared.document.n_pages,
                "sections": [s.model_dump() for s in prepared.document.sections][:50],
            },
            "chunks": [chunk.model_dump() for chunk in prepared.chunks],
        }
        _write_json(Path(args.json), payload)
    return 0


def run_compare(args: argparse.Namespace, config: ChunkingConfig) -> int:
    rows: list[list[str]] = []
    for strategy in STRATEGIES:
        prepared = prepare_document(args.file, _variant(config, strategy=strategy))
        rows.append([strategy, *describe(prepared.result)[1:]])
    print(f"同一文档、同一 size={config.size} / overlap={config.overlap}，三种策略对比：\n")
    print(format_table(["策略", *HEADERS[1:]], rows))
    return 0


def run_directory(args: argparse.Namespace, config: ChunkingConfig) -> int:
    results = ingest_directory(args.dir, config)
    rows = [describe(result) for result in results]
    print(format_table(HEADERS, rows))
    ok = [item for item in results if item.ok]
    print(
        f"\n合计：{len(results)} 个文件，成功 {len(ok)}，"
        f"失败 {len(results) - len(ok)}，chunk 总数 {sum(item.n_chunks for item in ok)}"
    )
    if args.json:
        _write_json(Path(args.json), [result.model_dump() for result in results])
    return 0 if len(ok) == len(results) else 1


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写出：{path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检查文档切分效果")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--file", help="单个文档路径")
    target.add_argument("--dir", help="目录（递归处理 pdf/txt/md）")

    parser.add_argument("--strategy", default=None, choices=[*STRATEGIES], help="切分策略")
    parser.add_argument("--size", type=int, default=None, help="块大小（字符）")
    parser.add_argument("--overlap", type=int, default=None, help="重叠字符数")
    parser.add_argument("--min-chunk-chars", type=int, default=None, dest="min_chunk_chars")
    parser.add_argument("--compare", action="store_true", help="单文件模式下横向对比三种策略")
    parser.add_argument("--show", type=int, default=5, help="预览多少个 chunk")
    parser.add_argument("--json", default=None, help="把结果写到 JSON 文件")
    parser.add_argument("--log-level", default="WARNING")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level)

    base_config = load_config()
    config = _variant(
        base_config.chunking,
        strategy=args.strategy,
        size=args.size,
        overlap=args.overlap,
        min_chunk_chars=args.min_chunk_chars,
    )

    try:
        if args.dir:
            return run_directory(args, config)
        if args.compare:
            return run_compare(args, config)
        return run_single(args, config)
    except RagError as exc:
        print(f"[{exc.code}] {exc.message}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
