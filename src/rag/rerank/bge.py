"""BGE Cross-Encoder 重排。

模型：``BAAI/bge-reranker-base``（约 1.1GB，CPU 可跑）。
输入是 ``(query, passage)`` 拼接后的序列，输出一个相关性 logit，
sigmoid 后落在 (0, 1)，可以直接当"相关性概率"用，也方便设阈值。

为什么只重排 top-N：cross-encoder 必须逐对前向，N=20 时是 20 次推理；
如果对全库做，成本就是 O(语料大小)，完全不可接受。
**这就是"召回-重排"两阶段架构存在的全部理由。**
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from rag.config import PROJECT_ROOT
from rag.exceptions import ModelLoadError
from rag.logging import get_logger
from rag.rerank.base import RerankStats
from rag.schemas import Hit

logger = get_logger(__name__)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


class BgeReranker:
    """基于 sentence-transformers ``CrossEncoder`` 的重排器。"""

    def __init__(
        self,
        model_id: str = "BAAI/bge-reranker-base",
        *,
        device: str = "cpu",
        batch_size: int = 16,
        max_length: int = 512,
        score_type: str = "sigmoid",
        cache_dir: str = "models",
        local_files_only: bool = False,
    ) -> None:
        if score_type not in {"sigmoid", "logit"}:
            raise ValueError(f"score_type 只能是 sigmoid / logit，收到 {score_type!r}")

        self.model_id = model_id
        self.device = device
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.score_type = score_type
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only

        self._model = None
        self.load_ms: int | None = None
        self.last_stats: RerankStats | None = None

    # ------------------------------------------------------------------ #
    # 加载
    # ------------------------------------------------------------------ #
    def load(self) -> BgeReranker:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover
            raise ModelLoadError(
                "缺少 sentence-transformers，请执行 pip install sentence-transformers"
            ) from exc

        cache_path = Path(self.cache_dir)
        if not cache_path.is_absolute():
            cache_path = PROJECT_ROOT / cache_path
        cache_path.mkdir(parents=True, exist_ok=True)

        import time

        started = time.perf_counter()
        try:
            model = CrossEncoder(
                self.model_id,
                device=self.device,
                max_length=self.max_length,
                cache_folder=str(cache_path),
                local_files_only=self.local_files_only,
            )
        except Exception as exc:
            raise ModelLoadError(
                f"加载重排模型失败：{self.model_id}（device={self.device}）：{exc}"
            ) from exc

        self._model = model
        self.load_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "重排模型加载完成 | model=%s | device=%s | %s ms",
            self.model_id,
            self.device,
            self.load_ms,
        )
        return self

    def _ensure_loaded(self):
        if self._model is None:
            self.load()
        return self._model

    # ------------------------------------------------------------------ #
    # 重排
    # ------------------------------------------------------------------ #
    def rerank(
        self, query: str, hits: Sequence[Hit], *, top_k: int | None = None
    ) -> list[Hit]:
        items = list(hits)
        if not items:
            self.last_stats = RerankStats(n_pairs=0, batch_size=self.batch_size)
            return []

        model = self._ensure_loaded()
        import time

        started = time.perf_counter()
        pairs = [(query, hit.text) for hit in items]
        raw = model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        scores = self._to_scores(np.asarray(raw, dtype=np.float32))

        order = np.argsort(-scores, kind="stable")
        if top_k is not None:
            order = order[:top_k]

        reranked = [
            items[int(index)].model_copy(
                update={
                    "score": float(scores[int(index)]),
                    "rank": rank,
                    "source": "rerank",
                }
            )
            for rank, index in enumerate(order, start=1)
        ]
        self.last_stats = RerankStats(
            n_pairs=len(items),
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            batch_size=self.batch_size,
        )
        return reranked

    def _to_scores(self, raw: np.ndarray) -> np.ndarray:
        """把模型输出统一成"越大越相关"的一维分数。"""
        if raw.ndim == 2:
            # num_labels > 1 的模型输出各类 logit：取正类的 softmax 概率
            shifted = raw - raw.max(axis=1, keepdims=True)
            exp = np.exp(shifted)
            probabilities = exp / exp.sum(axis=1, keepdims=True)
            return probabilities[:, -1].astype(np.float32)

        flat = raw.reshape(-1).astype(np.float32)
        if self.score_type == "sigmoid":
            return _sigmoid(flat)
        return flat

    # ------------------------------------------------------------------ #
    # 诊断
    # ------------------------------------------------------------------ #
    def describe(self) -> dict[str, object]:
        return {
            "type": "rerank",
            "model_id": self.model_id,
            "device": self.device,
            "batch_size": self.batch_size,
            "max_length": self.max_length,
            "score_type": self.score_type,
            "load_ms": self.load_ms,
        }
