"""
文本切块：按字符数切分 + 相邻块重叠，保证语义连续性
（重叠区让跨块内容在两块中都能被检索到）
"""


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """将长文本切成若干块，返回块列表（去除空白块）。"""
    # 统一空白，按段落标记保留换行结构
    text = text.strip()
    if not text:
        return []

    step = max(1, chunk_size - overlap)
    chunks = []
    for i in range(0, len(text), step):
        chunk = text[i:i + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def chunk_by_paragraphs(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """
    段落优先切块：尽量以段落边界为切割点，段落过长再按字符切。
    相比纯字符切块，检索命中更符合"引用一段完整内容"的预期。
    """
    text = text.strip()
    if not text:
        return []

    # 以空行/页标记切分段落
    import re
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        # 段落超长：先结算当前，再单独切
        if len(para) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(chunk_text(para, chunk_size, overlap))
            continue
        # 合并短段落直到接近 chunk_size
        if current and len(current) + len(para) + 1 > chunk_size:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n{para}" if current else para

    if current.strip():
        chunks.append(current)
    return chunks
