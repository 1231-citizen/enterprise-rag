"""索引构建编排。

顺序是刻意设计的：

1. 解析 + 切分（P1）
2. 向量化（可带缓存）
3. **先写 SQLite**（documents / chunks / index_versions）
4. 再写索引到临时目录 → 自校验 → 发布 → 切 CURRENT
5. 最后把新版本设为活动版本

为什么"先写库、后发布"：如果 DB 写成功但发布失败，只是多了一条没人引用的版本记录，
清理即可；反过来（先发布后写库）会让 CURRENT 指向一个"有向量、没元数据"的索引，
检索会静默返回空结果——这种失败模式最难排查。
"""

from __future__ import annotations

import shutil
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from rag.config import AppConfig
from rag.embeddings.base import Embedder
from rag.exceptions import EmptyDocumentError, IngestError
from rag.index.layout import (
    make_staging_dir,
    prune_versions,
    publish,
    read_current,
    versions_root,
)
from rag.ingestion import iter_supported_files, prepare_document
from rag.logging import get_logger
from rag.schemas import Chunk, LoadedDocument
from rag.storage.chunk_store import DocumentRecord, SqliteChunkStore
from rag.storage.vector_store.base import IndexMeta, compute_corpus_hash
from rag.storage.vector_store.faiss_store import FAISSVectorStore

logger = get_logger(__name__)


@dataclass
class BuildReport:
    """一次构建的完整统计，CLI 与 experiments 共用。"""

    version: str
    index_dir: str
    chunk_count: int
    doc_count: int
    deduplicated: int
    dim: int
    corpus_hash: str
    embed_ms: int
    build_ms: int
    texts_per_sec: float
    truncated: int
    cache_hit_rate: float
    skipped: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class IndexBuilder:
    """把"语料目录"变成"一个可检索的索引版本"。"""

    def __init__(self, config: AppConfig, embedder: Embedder) -> None:
        self.config = config
        self.embedder = embedder

    # ------------------------------------------------------------------ #
    # 主流程
    # ------------------------------------------------------------------ #
    def build(
        self,
        corpus_dir: str | Path,
        *,
        output_root: str | Path | None = None,
        batch_size: int | None = None,
        force: bool = False,
        keep_last: int = 2,
    ) -> BuildReport:
        started = time.perf_counter()
        root = Path(output_root) if output_root is not None else self.config.paths.index_root
        corpus = Path(corpus_dir)

        files = iter_supported_files(corpus)
        if not files:
            raise IngestError(f"语料目录中没有受支持的文档：{corpus}")

        documents, raw_chunks = self._load_corpus(files)
        chunks, deduplicated = self._dedupe_chunks(raw_chunks)
        if not chunks:
            raise EmptyDocumentError("所有文档切分后都没有可用 chunk")

        corpus_hash = compute_corpus_hash(
            [document.sha256 for document in documents], self.config.chunking
        )

        if not force:
            existing = self._find_reusable(root, corpus_hash)
            if existing is not None:
                logger.info("语料与配置未变，复用已有索引版本 %s", existing)
                return BuildReport(
                    version=existing.index_version,
                    index_dir=str(versions_root(root) / existing.index_version),
                    chunk_count=existing.chunk_count,
                    doc_count=len(documents),
                    deduplicated=deduplicated,
                    dim=existing.embedding_dimension,
                    corpus_hash=corpus_hash,
                    embed_ms=0,
                    build_ms=int((time.perf_counter() - started) * 1000),
                    texts_per_sec=0.0,
                    truncated=0,
                    cache_hit_rate=0.0,
                    skipped=True,
                )

        version = self._make_version(corpus_hash)
        vectors, embed_ms = self._embed(chunks)

        store = FAISSVectorStore(self.embedder.dim)
        add_report = store.add(vectors, [chunk.chunk_id for chunk in chunks])
        if add_report.skipped_duplicate:
            logger.warning("有 %s 个重复向量被跳过", add_report.skipped_duplicate)

        meta = IndexMeta(
            index_version=version,
            embedding_model=self.embedder.model_id,
            model_revision=self.embedder.revision,
            embedding_dimension=self.embedder.dim,
            normalize_embeddings=self.embedder.normalize,
            chunk_count=store.n_vectors,
            corpus_hash=corpus_hash,
            chunking_strategy=self.config.chunking.strategy,
            chunk_size=self.config.chunking.size,
            chunk_overlap=self.config.chunking.overlap,
            created_at=_utc_now().isoformat(timespec="seconds"),
            build_elapsed_ms=int((time.perf_counter() - started) * 1000),
        )

        target = self._commit(root, version, store, meta, documents, chunks)

        if keep_last > 0:
            removed = prune_versions(root, keep_last=keep_last)
            if removed:
                logger.info("清理旧索引版本：%s", ", ".join(removed))

        stats = self.embedder.last_stats
        cache_stats = getattr(self.embedder, "cache_stats", None)
        build_ms = int((time.perf_counter() - started) * 1000)
        report = BuildReport(
            version=version,
            index_dir=str(target),
            chunk_count=store.n_vectors,
            doc_count=len(documents),
            deduplicated=deduplicated,
            dim=self.embedder.dim,
            corpus_hash=corpus_hash,
            embed_ms=embed_ms,
            build_ms=build_ms,
            texts_per_sec=stats.texts_per_sec if stats else 0.0,
            truncated=stats.n_truncated if stats else 0,
            cache_hit_rate=cache_stats.hit_rate if cache_stats else 0.0,
        )
        logger.info(
            "索引构建完成 | version=%s | %s docs | %s chunks | %s ms | %.1f 条/秒",
            report.version,
            report.doc_count,
            report.chunk_count,
            report.build_ms,
            report.texts_per_sec,
        )
        return report

    # ------------------------------------------------------------------ #
    # 各步骤
    # ------------------------------------------------------------------ #
    def _load_corpus(self, files: list[Path]) -> tuple[list[LoadedDocument], list[Chunk]]:
        documents: list[LoadedDocument] = []
        chunks: list[Chunk] = []
        for path in files:
            try:
                prepared = prepare_document(path, self.config.chunking)
            except IngestError as exc:
                # 单个坏文件不应该毁掉整次构建，但必须留下痕迹
                logger.error("跳过无法处理的文档 %s：%s", path.name, exc)
                continue
            documents.append(prepared.document)
            chunks.extend(prepared.chunks)

        if not documents:
            raise EmptyDocumentError("语料中没有成功解析的文档")
        return documents, chunks

    @staticmethod
    def _dedupe_chunks(chunks: list[Chunk]) -> tuple[list[Chunk], int]:
        """按 chunk_id 去重。

        典型场景：同一个文件被复制成两个名字放进语料目录。
        内容相同 → chunk_id 相同（内容寻址），去重后索引不会出现重复向量。
        """
        unique: dict[str, Chunk] = {}
        for chunk in chunks:
            unique.setdefault(chunk.chunk_id, chunk)
        return list(unique.values()), len(chunks) - len(unique)

    def _find_reusable(self, root: Path, corpus_hash: str) -> IndexMeta | None:
        """同配置、同语料、同模型时直接复用，避免重复编码几分钟的语料。"""
        version = read_current(root)
        if version is None:
            return None
        try:
            _, meta = FAISSVectorStore.load(versions_root(root) / version)
        except Exception as exc:  # 索引坏了就重建，不阻塞流程
            logger.warning("现有索引无法读取，将重建：%s", exc)
            return None

        if (
            meta.corpus_hash == corpus_hash
            and meta.embedding_model == self.embedder.model_id
            and meta.embedding_dimension == self.embedder.dim
            and meta.chunking_strategy == self.config.chunking.strategy
            and meta.chunk_size == self.config.chunking.size
            and meta.chunk_overlap == self.config.chunking.overlap
        ):
            return meta
        return None

    def _make_version(self, corpus_hash: str) -> str:
        """时间戳 + 语料哈希前缀。同秒重建同一份语料 = 内容本就相同。"""
        stamp = _utc_now().strftime("%Y%m%dT%H%M%S")
        return f"{stamp}-{corpus_hash.split(':')[-1][:8]}"

    def _embed(self, chunks: list[Chunk]) -> tuple[object, int]:
        texts = [chunk.text for chunk in chunks]
        started = time.perf_counter()
        vectors = self.embedder.encode_documents(texts)
        embed_ms = int((time.perf_counter() - started) * 1000)
        return vectors, embed_ms

    def _commit(
        self,
        root: Path,
        version: str,
        store: FAISSVectorStore,
        meta: IndexMeta,
        documents: list[LoadedDocument],
        chunks: list[Chunk],
    ) -> Path:
        db = SqliteChunkStore(self.config.paths.db_file)
        staging: Path | None = None
        try:
            db.upsert_documents([DocumentRecord.from_document(item) for item in documents])
            db.replace_chunks(version, chunks)
            # 语料可能变小（用户删了文件）：清掉不再存在的文档记录
            db.prune_documents([item.doc_id for item in documents])
            db.register_version(
                version,
                corpus_hash=meta.corpus_hash,
                chunk_count=len(chunks),
                path=str(versions_root(root) / version),
            )

            staging = make_staging_dir(root, uuid.uuid4().hex[:8])
            store.save(staging, meta)

            # 写完后立刻按"加载路径"读一遍：能在这一步发现的问题，绝不留到线上
            _, loaded_meta = FAISSVectorStore.load(staging)
            loaded_meta.ensure_compatible(
                model_id=self.embedder.model_id,
                dim=self.embedder.dim,
                normalize=self.embedder.normalize,
                chunking_strategy=self.config.chunking.strategy,
                chunk_size=self.config.chunking.size,
                chunk_overlap=self.config.chunking.overlap,
            )

            target = publish(root, staging, version)
            db.set_active_version(version)
            return target
        except Exception:
            if staging is not None and staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            raise
        finally:
            db.close()
