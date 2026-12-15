"""评测集：问题 + 证据区间。

证据用**原文子串**标注，加载时解析成字符区间。
为什么不让标注者手填偏移：填错一次就永久错，且换行/清洗差异会让人怀疑数据。
用子串定位则是**自校验**的——语料一改，找不到子串就直接报错，
而不是悄悄算出错误的召回率。
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from rag.exceptions import ConfigError
from rag.ingestion.loaders import load_document
from rag.schemas import LoadedDocument


class EvidenceSpec(BaseModel):
    """标注文件里的证据（用子串，不写偏移）。"""

    model_config = ConfigDict(extra="forbid")

    filename: str
    text: str = Field(min_length=4, description="原文中的一段连续文本，用于定位区间")


class EvidenceRef(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str
    filename: str
    char_start: int
    char_end: int

    @property
    def length(self) -> int:
        return max(0, self.char_end - self.char_start)


class GoldenSample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    qid: str
    question: str
    answerable: bool = True
    category: str = "single_hop"
    evidence: list[EvidenceRef] = Field(default_factory=list)

    @property
    def evidence_docs(self) -> set[str]:
        return {item.doc_id for item in self.evidence}


def load_documents(corpus_dir: str | Path) -> dict[str, LoadedDocument]:
    """按文件名索引语料里的文档（评测集只引用文件名）。"""
    from rag.ingestion import iter_supported_files

    documents: dict[str, LoadedDocument] = {}
    for path in iter_supported_files(corpus_dir):
        document = load_document(path)
        documents[document.filename] = document
    return documents


def resolve_evidence(
    spec: EvidenceSpec, documents: dict[str, LoadedDocument]
) -> EvidenceRef:
    document = documents.get(spec.filename)
    if document is None:
        raise ConfigError(f"评测集引用了不存在的文档：{spec.filename}")
    start = document.text.find(spec.text)
    if start < 0:
        raise ConfigError(
            f"证据文本在 {spec.filename} 中找不到（语料已变？）：{spec.text[:40]!r}"
        )
    return EvidenceRef(
        doc_id=document.doc_id,
        filename=spec.filename,
        char_start=start,
        char_end=start + len(spec.text),
    )


def load_golden_set(
    path: str | Path, corpus_dir: str | Path
) -> tuple[list[GoldenSample], list[str]]:
    """读取 JSONL 评测集，返回 ``(样本列表, 警告列表)``。"""
    golden_path = Path(path)
    if not golden_path.is_file():
        raise ConfigError(f"评测集不存在：{golden_path}")

    documents = load_documents(corpus_dir)
    samples: list[GoldenSample] = []
    warnings: list[str] = []

    for line_number, line in enumerate(golden_path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"评测集第 {line_number} 行不是合法 JSON：{exc}") from exc

        specs = [EvidenceSpec(**item) for item in payload.pop("evidence", [])]
        refs = [resolve_evidence(spec, documents) for spec in specs]
        if payload.get("answerable", True) and not refs:
            warnings.append(f"{payload.get('qid')}：可回答但没有证据，召回指标会永远为 0")
        samples.append(GoldenSample(evidence=refs, **payload))

    if not samples:
        raise ConfigError(f"评测集为空：{golden_path}")
    return samples, warnings
