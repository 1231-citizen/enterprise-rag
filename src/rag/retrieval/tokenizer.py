"""分词器：BM25 的召回质量有一半取决于这里。

为什么默认用 ``char_bigram`` 而不是 jieba：

1. **零依赖**：演示与 CI 环境不需要额外安装；
2. **对未登录词友好**：企业文档里的产品名、缩写、制度编号，jieba 的词典未必收录，
   而 bigram 天然不会切错；
3. **可解释**：字符 bigram 的命中就是"这两个字连续出现"，排错时一眼能看出原因。

代价是没有词级别的语义归并（"试用期"和"试用"不会共享同一个 term），
所以它是**可选替换**而不是唯一答案：装上 jieba 后把 ``retrieval.tokenizer``
改成 ``jieba`` 即可，两者用同一个接口，实验时可以直接对比。

ASCII 片段（``BGE``、``2024``、``RAG``）整体作为一个 token，不切 bigram——
中文 bigram 切英文会把 ``RAG`` 变成 ``RA``/``AG``，反而制造噪声。
"""

from __future__ import annotations

import re
import unicodedata
from typing import Protocol, runtime_checkable

from rag.exceptions import ConfigError

#: ASCII 词 或 连续 CJK 片段；标点与空白自动成为分隔符
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u3400-\u4dbf\u4e00-\u9fff]+")

#: 单独出现时没有检索意义的字符
_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)


@runtime_checkable
class Tokenizer(Protocol):
    name: str

    def tokenize(self, text: str) -> list[str]: ...


class CharBigramTokenizer:
    """中文字符 bigram + 英文整词，无外部依赖。"""

    name = "char_bigram"

    def tokenize(self, text: str) -> list[str]:
        if not text:
            return []
        # NFKC：全角字母数字转半角、兼容字符归一，避免"ＡＢＣ"与"ABC"被当成两个词
        normalized = unicodedata.normalize("NFKC", text)
        tokens: list[str] = []
        for match in _TOKEN_RE.finditer(normalized):
            piece = match.group(0)
            if piece[0].isascii():
                tokens.append(piece.lower())
            elif len(piece) == 1:
                tokens.append(piece)
            else:
                tokens.extend(piece[index : index + 2] for index in range(len(piece) - 1))
        return tokens


class JiebaTokenizer:
    """词级分词（需要 ``pip install jieba``）。"""

    name = "jieba"

    def __init__(self, *, user_dict: str | None = None) -> None:
        try:
            import jieba
        except ImportError as exc:  # pragma: no cover - 取决于环境
            raise ConfigError(
                "retrieval.tokenizer=jieba 需要先安装 jieba：pip install jieba"
            ) from exc
        self._jieba = jieba
        if user_dict:
            jieba.load_userdict(user_dict)

    def tokenize(self, text: str) -> list[str]:
        if not text:
            return []
        tokens = []
        for piece in self._jieba.lcut(text):
            cleaned = piece.strip().lower()
            if not cleaned or _PUNCT_ONLY_RE.match(cleaned):
                continue
            tokens.append(cleaned)
        return tokens


def create_tokenizer(name: str) -> Tokenizer:
    """按名字构造分词器；未知名字直接失败，不静默回退。"""
    key = (name or "").strip().lower()
    if key in {"char_bigram", "bigram", "char"}:
        return CharBigramTokenizer()
    if key == "jieba":
        return JiebaTokenizer()
    raise ConfigError(f"未知的分词器：{name!r}（可选：char_bigram / jieba）")
