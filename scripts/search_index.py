#!/usr/bin/env python
"""在已有索引上执行检索（dense / sparse / hybrid / hybrid+rerank）。

用法::

    python scripts/search_index.py --query "试用期最长多久"
    python scripts/search_index.py --query "年假有几天" --mode sparse
    python scripts/search_index.py --query "报销流程" --mode hybrid
    python scripts/search_index.py --query "试用期多久" --mode hybrid+rerank --top-k 3

注意 ``--threshold`` 的含义随模式变化：dense 是余弦、sparse 是 BM25 分、
hybrid 不生效（RRF 分数不可比）、hybrid+rerank 是重排分。

退出码：0 成功（含"没有结果"）；2 领域错误；1 未预期异常。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag.config import load_config  # noqa: E402
from rag.embeddings import create_embedder  # noqa: E402
from rag.exceptions import RagError  # noqa: E402
from rag.index import active_dir  # noqa: E402
from rag.logging import get_logger, setup_logging  # noqa: E402
from rag.retrieval.pipeline import MODES, build_retriever  # noqa: E402
from rag.storage import SqliteChunkStore  # noqa: E402
from rag.storage.vector_store import FAISSVectorStore  # noqa: E402

logger = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="在 RAG 索引上执行检索")
    parser.add_argument("--config", default=None, help="实验配置（深合并到 settings.yaml）")
    parser.add_argument("--index", default=None, help="索引根目录，默认 paths.index_dir")
    parser.add_argument("--query", required=True, help="自然语言查询")
    parser.add_argument(
        "--mode", default="dense", choices=[*MODES, "rerank"], help="检索模式"
    )
    parser.add_argument("--top-k", type=int, default=None, dest="top_k")
    parser.add_argument("--threshold", type=float, default=None, help="见文件头的模式说明")
    parser.add_argument("--show", type=int, default=110, help="每条结果预览字符数")
    parser.add_argument("--json", default=None, help="把结果写入 JSON 文件")
    parser.add_argument("--log-level", default="WARNING", dest="log_level")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()

    try:
        config = load_config(args.config)
    except RagError as exc:
        print(f"[{exc.code}] {exc.message}", file=sys.stderr)
        return 2

    setup_logging(args.log_level)
    index_root = Path(args.index) if args.index else config.paths.index_root
    mode = "hybrid+rerank" if args.mode == "rerank" else args.mode

    try:
        target = active_dir(index_root)
        store, meta = FAISSVectorStore.load(target)
    except RagError as exc:
        print(f"[{exc.code}] {exc.message}", file=sys.stderr)
        print(
            f"提示：先运行 python scripts/build_index.py（索引根目录 {index_root}）",
            file=sys.stderr,
        )
        return 2

    # 模型 / 维度 / 归一化必须匹配；切分参数只提示，因为查询向量与切分无关
    try:
        meta.ensure_compatible(
            model_id=config.embedding.model,
            dim=config.embedding.dim,
            normalize=config.embedding.normalize,
        )
    except RagError as exc:
        print(f"[{exc.code}] {exc.message}", file=sys.stderr)
        return 2

    if (meta.chunking_strategy, meta.chunk_size, meta.chunk_overlap) != (
        config.chunking.strategy,
        config.chunking.size,
        config.chunking.overlap,
    ):
        logger.warning(
            "索引是用 %s/%s/%s 切的，当前配置是 %s/%s/%s；检索仍可用，但重建前不可比",
            meta.chunking_strategy,
            meta.chunk_size,
            meta.chunk_overlap,
            config.chunking.strategy,
            config.chunking.size,
            config.chunking.overlap,
        )

    top_k = args.top_k if args.top_k is not None else config.retrieval.final_top_k
    threshold = (
        args.threshold if args.threshold is not None else config.retrieval.score_threshold
    )

    chunk_store = SqliteChunkStore(config.paths.db_file)
    try:
        # sparse 不需要 embedding 模型：省掉 500MB 的加载时间
        embedder = (
            None
            if mode == "sparse"
            else create_embedder(config.embedding, with_cache=True)
        )
        retriever = build_retriever(
            config,
            mode,
            embedder=embedder,
            store=store if mode != "sparse" else None,
            chunk_store=chunk_store,
            version=meta.index_version,
        )
        if mode == "sparse":
            retriever.build()  # 预热：建索引的耗时不该算进首次查询
        result = retriever.retrieve(args.query, top_k=top_k, threshold=threshold)
    except RagError as exc:
        print(f"[{exc.code}] {exc.message}", file=sys.stderr)
        return 2
    finally:
        chunk_store.close()

    print(f"\n查询：{args.query}")
    print(
        f"模式：{mode} | 索引 {meta.index_version} | {store.n_vectors} 条向量 "
        f"| dim={meta.embedding_dimension} | {meta.embedding_model}"
    )
    print(f"参数：top_k={top_k} threshold={threshold}\n")

    if not result.hits:
        print(
            f"没有满足条件的结果（共扫描 {result.total_scanned} 条候选）。"
            "可以放宽 --threshold 或换一个 --mode。"
        )
    else:
        for hit in result.hits:
            preview = hit.text.replace("\n", " ")[: args.show]
            print(f"[{hit.rank}] 分数 {hit.score:.4f}  {hit.citation()}  ({hit.source})")
            print(f"    {preview}{'…' if len(hit.text) > args.show else ''}")
            print()

    timings = result.timings
    print(
        f"耗时：query 编码 {timings.query_embed_ms}ms | "
        f"检索/融合/重排 {timings.search_ms}ms | 取元数据 {timings.fetch_ms}ms | "
        f"合计 {timings.total_ms}ms"
    )
    print(f"端到端（含解析与模型加载）：{int((time.perf_counter() - started) * 1000)}ms")

    if args.json:
        payload = {
            "query": args.query,
            "mode": mode,
            "index_version": meta.index_version,
            "top_k": top_k,
            "threshold": threshold,
            "timings": result.timings.model_dump(),
            "total_scanned": result.total_scanned,
            "hits": [hit.model_dump() for hit in result.hits],
        }
        target_file = Path(args.json)
        target_file.parent.mkdir(parents=True, exist_ok=True)
        target_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"结果已写入：{target_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
