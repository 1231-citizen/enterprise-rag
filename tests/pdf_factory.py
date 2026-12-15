"""生成最小可用 PDF，供解析测试使用。

为什么自己拼 PDF 而不是引入 reportlab / fpdf：
单元测试不该为了一个 fixture 多装一个依赖，也不该依赖外部二进制。
PDF 结构很简单：对象 + 交叉引用表；偏移量在代码里精确计算即可。
"""

from __future__ import annotations


def _escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def _text_stream(text: str) -> bytes:
    """把多行文本写成 PDF 内容流：每行一次 Tj，然后 T* 换行。"""
    parts = ["BT", "/F1 12 Tf", "72 720 Td", "16 TL"]
    for line in text.split("\n"):
        parts.append(f"({_escape(line)}) Tj")
        parts.append("T*")
    parts.append("ET")
    return "\n".join(parts).encode("latin-1", errors="replace")


def build_pdf(pages: list[str]) -> bytes:
    """构造一个包含 ``len(pages)`` 页的 PDF 字节串（ASCII 文本）。"""
    if not pages:
        raise ValueError("至少需要一页")

    contents = [_text_stream(text) for text in pages]
    n_objects = 3 + 2 * len(pages)

    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        (
            f"<< /Type /Pages /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(len(pages)))}] "
            f"/Count {len(pages)} >>"
        ).encode("ascii"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    for index, data in enumerate(contents):
        content_id = 5 + 2 * index
        objects.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        objects.append(
            b"<< /Length "
            + str(len(data)).encode("ascii")
            + b" >>\nstream\n"
            + data
            + b"\nendstream"
        )

    output = bytearray(b"%PDF-1.4\n")
    offsets = [0] * (n_objects + 1)
    for index, body in enumerate(objects, start=1):
        offsets[index] = len(output)
        output += f"{index} 0 obj\n".encode("ascii")
        output += body
        output += b"\nendobj\n"

    xref_offset = len(output)
    output += f"xref\n0 {n_objects + 1}\n".encode("ascii")
    output += b"0000000000 65535 f \n"
    for index in range(1, n_objects + 1):
        output += f"{offsets[index]:010d} 00000 n \n".encode("ascii")
    output += (
        f"trailer\n<< /Size {n_objects + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("ascii")
    return bytes(output)
