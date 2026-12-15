"""文本清洗。

三条原则：

1. **确定性**——同一输入永远产出同一输出。否则索引不可复现，实验结论也无从谈起。
2. **只做不改变语义的清洗**——空白、控制字符、页眉页脚、断行连字符。
   指代消解、错别字纠正属于生成阶段的事，放进清洗会把检索和生成的问题搅在一起。
3. **不改偏移语义**——清洗函数只负责"把一页变干净"，页面偏移由装配层统一计算，
   这样全文偏移永远等于清洗后文本的偏移，不会出现两套坐标系。
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

#: 零宽字符与软连字符：肉眼不可见，但会切断 BM25 的精确匹配，必须删掉
_INVISIBLE = "\u200b\u200c\u200d\u2060\ufeff\u00ad"
_INVISIBLE_TABLE = {ord(ch): None for ch in _INVISIBLE}

#: 英文断行连字符：``well-\nknown`` → ``wellknown``（只处理小写续行，避免误伤 "A-1"）
_DEHYPHEN_RE = re.compile(r"([A-Za-z])-\n([a-z])")

#: 连续空行折叠
_BLANK_LINES_RE = re.compile(r"\n{3,}")

#: 行内连续空白（保留单个空格）
_INLINE_SPACE_RE = re.compile(r"[ \t]{2,}")

#: 归一化行签名里的数字（页码、日期）
_DIGITS_RE = re.compile(r"\d+")

#: 超过该长度的行不参与"页眉页脚"判定。
#: 页眉页脚都是短行；长行是正文段落，即使多页重复也不该删。
_MAX_HEADER_LINE_CHARS = 120

#: 只看每页首尾各几行。页眉页脚在版面上必然位于边缘，这个约束比"全文重复"安全得多。
_EDGE_WINDOW = 2


def normalize_page_text(raw: str) -> str:
    """把一页原始文本变成规范形式。

    做四件事：统一换行符、删除不可见字符、修复英文断行、折叠空白。
    不做：去页眉页脚（需要跨页信息，见 :func:`strip_repeated_lines`）。
    """
    if not raw:
        return ""

    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = text.translate(_INVISIBLE_TABLE)
    text = text.replace("\u00a0", " ").replace("\u3000", " ")
    text = _DEHYPHEN_RE.sub(r"\1\2", text)

    lines = [_INLINE_SPACE_RE.sub(" ", line).rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def line_signature(line: str) -> str:
    """把一行归一化成可比较的签名。

    数字统一替换成 ``#``，这样"第 3 页"和"第 4 页"被视为同一行，
    页眉页脚检测才有效。
    """
    text = line.strip()
    if not text:
        return ""
    text = _DIGITS_RE.sub("#", text)
    text = re.sub(r"\s+", " ", text)
    return text


def edge_signatures(page: str, window: int = _EDGE_WINDOW) -> set[str]:
    """取一页**首尾若干行**的签名，作为页眉页脚的候选集。

    只数首尾两行而不是全文，是因为"重复"单独出现时很容易误伤：
    正文里"一、适用范围"这类小标题在多页重复是正常的。
    "位置在页边缘" + "跨页重复"两个信号同时成立，误删率才可控。
    """
    lines = [line for line in page.split("\n") if line.strip()]
    if not lines:
        return set()
    candidates = lines[:window] + lines[-window:]
    return {
        sig
        for sig in (line_signature(line) for line in candidates)
        if sig and len(sig) <= _MAX_HEADER_LINE_CHARS
    }


def strip_repeated_lines(
    pages: Sequence[str],
    *,
    min_pages: int = 3,
    ratio: float = 0.6,
) -> list[str]:
    """删除在多页中重复出现的页眉、页脚与页码。

    判定条件同时满足三条才删：

    1. 位于页面首尾 ``_EDGE_WINDOW`` 行内；
    2. 出现在 ``ratio`` 以上的页面；
    3. 行长度不超过 ``_MAX_HEADER_LINE_CHARS``（长段落不是版式）。

    为什么不用"版面坐标"：那需要解析器提供 bbox，pypdf / pdfplumber / PyMuPDF
    的坐标体系互不兼容；而"页边缘 + 跨页重复"在纯文本层面就能拿到，
    且对 txt / markdown 天然无害（``min_pages`` 以下的文档直接跳过）。

    :param min_pages: 少于此页数不做处理（2 页文档里"重复行"可能只是正文）
    :param ratio: 判定为页眉页脚的页面占比阈值
    """
    if len(pages) < min_pages:
        return list(pages)

    counter: Counter[str] = Counter()
    for page in pages:
        counter.update(edge_signatures(page))

    threshold = max(2, int(len(pages) * ratio))
    repeated = {sig for sig, count in counter.items() if count >= threshold}
    if not repeated:
        return list(pages)

    cleaned: list[str] = []
    for page in pages:
        kept = [line for line in page.split("\n") if line_signature(line) not in repeated]
        cleaned.append(normalize_page_text("\n".join(kept)))
    return cleaned
