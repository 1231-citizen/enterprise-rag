#!/usr/bin/env python
"""命令行问答：真实 LLM 走完整链路（检索 → 组装上下文 → 生成 → 引用解析 → 落库）。

与 ``search_index.py`` 的分工：那个只到检索为止，这个回答"检索 + 生成"的最终结果，
用来验证 **真实模型** 下的引用编号、拒答、多轮改写是否成立。

用法::

    # 单轮（自动新建会话）
    python scripts/ask.py --query "试用期最长多久"

    # 指定检索模式（默认 hybrid）
    python scripts/ask.py --query "年假有几天" --mode hybrid+rerank

    # 续上一轮（多轮改写会被触发）
    python scripts/ask.py --session s_ab12cd34ef56 --query "那转正之后呢"

    # 机器可读
    python scripts/ask.py --query "报销流程" --json out.json

Key 的来源（优先级从高到低）：进程环境变量 → 项目根目录 ``.env``。
没有 Key 时本脚本直接退出码 2，并提示去填 ``.env``（检索不受影响）。

退出码：0 成功；2 领域错误（配置/索引/LLM）；1 未预期异常。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag.api.deps import build_state
from rag.config import load_config
from rag.embeddings import create_embedder
from rag.exceptions import RagError
from rag.logging import setup_logging
from rag.retrieval.pipeline import MODES


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="对 RAG 索引提问（真实 LLM）")
    parser.add_argument("--config", default=None, help="实验配置（深合并到 settings.yaml）")
    parser.add_argument("--query", required=True, help="自然语言问题")
    parser.add_argument("--session", default=None, help="已有会话 id；不传则新建会话")
    parser.add_argument("--mode", default="hybrid", choices=[*MODES], help="检索模式")
    parser.add_argument("--snippet", type=int, default=90, help="引用片段预览字符数")
    parser.add_argument("--json", default=None, help="把完整结果写入 JSON 文件")
    parser.add_argument("--log-level", default="WARNING", dest="log_level")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_config(args.config)
    except RagError as exc:
        print(f"[{exc.code}] {exc.message}", file=sys.stderr)
        return 2

    setup_logging(args.log_level)
    state = None
    try:
        # load=True：尽早暴露模型下载/维度不匹配的问题，而不是在第一次提问时才炸
        embedder = create_embedder(config.embedding, load=True, with_cache=True)
        state = build_state(
            config, embedder=embedder, mode=args.mode, require_index=True
        )
        if state.generation_error:
            print(f"[GENERATION_UNAVAILABLE] {state.generation_error}", file=sys.stderr)
            print(
                "提示：把 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL 写进项目根目录的 .env，"
                "或先 export 再运行。",
                file=sys.stderr,
            )
            return 2
        if state.chat is None or state.answerer is None:
            print("[GENERATION_UNAVAILABLE] 生成能力未装配", file=sys.stderr)
            return 2

        session_id = args.session
        if session_id:
            state.sessions.get_session(session_id)  # 不存在会抛 SessionNotFoundError
        else:
            session_id = state.sessions.create_session(title=args.query[:40]).session_id

        outcome = state.chat.ask(session_id, args.query)
        answer = outcome.answer
    except RagError as exc:
        print(f"[{exc.code}] {exc.message}", file=sys.stderr)
        return 2
    finally:
        if state is not None:
            state.close()

    print(f"\n问题：{args.query}")
    print(f"会话：{session_id} | 模式：{args.mode}")
    print(
        f"改写：{'是' if outcome.rewritten else '否'} | 检索用问题：{outcome.standalone_query}"
    )
    print(f"模型：{answer.model or 'unknown'} | 拒答：{'是' if answer.refused else '否'}")
    if answer.invalid_markers:
        print(f"⚠️ 模型引用了不存在的编号：{answer.invalid_markers}")
    print("\n答案：")
    print(f"  {answer.text}")

    if answer.citations:
        print("\n引用：")
        for citation in answer.citations:
            snippet = citation.snippet[: args.snippet].replace("\n", " ")
            print(f"  [{citation.marker}] {citation.label()}  {snippet}…")
    else:
        print("\n引用：（无）")

    usage = answer.usage
    timings = answer.timings
    print(
        f"\n用量：prompt {usage.prompt_tokens} + completion {usage.completion_tokens} "
        f"= {usage.total_tokens} tokens | 上下文 {answer.context_tokens} tokens"
    )
    print(
        f"耗时：总计 {timings.get('total_ms', 0)}ms "
        f"(上下文 {timings.get('context_ms', 0)}ms / LLM {timings.get('llm_ms', 0)}ms)"
    )

    if args.json:
        target = Path(args.json)
        if not target.is_absolute():
            target = ROOT / target
        payload = {
            "session_id": session_id,
            "mode": args.mode,
            "question": args.query,
            "standalone_query": outcome.standalone_query,
            "rewritten": outcome.rewritten,
            "answer": answer.model_dump(mode="json"),
        }
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print(f"\n已写入 {target}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as exc:  # pragma: no cover - 兜底，避免打印整段 traceback 到用户面前
        print(f"[UNEXPECTED] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
