"""
文档解析：PDF / Word / TXT / Markdown → 纯文本
"""
import os

from docx import Document as DocxDocument
from pypdf import PdfReader


def parse_document(file_path: str, filename: str) -> str:
    """按扩展名解析文档，返回纯文本。"""
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf":
        return _parse_pdf(file_path)
    if ext == ".docx":
        return _parse_docx(file_path)
    if ext in (".txt", ".md"):
        return _parse_text(file_path)
    raise ValueError(f"不支持的文件类型: {ext}")


def _parse_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    parts = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        parts.append(f"\n\n【第 {i + 1} 页】\n{text}")
    return "".join(parts).strip()


def _parse_docx(file_path: str) -> str:
    doc = DocxDocument(file_path)
    # 段落 + 表格内容都提取
    parts = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text)
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            parts.append(" | ".join(cells))
    return "\n".join(parts)


def _parse_text(file_path: str) -> str:
    # 兼容 UTF-8 / GBK 编码
    raw = open(file_path, "rb").read()
    for encoding in ("utf-8", "gbk", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")
