"""切块逻辑测试"""
from docqa.services.chunker import chunk_text, chunk_by_paragraphs


class TestChunkText:
    def test_basic_split(self):
        text = "字" * 1000
        chunks = chunk_text(text, chunk_size=400, overlap=80)
        # 1000 字 / 320 步长 → 4 块
        assert len(chunks) == 4
        assert all(len(c) <= 400 for c in chunks)

    def test_overlap_preserves_boundary_content(self):
        text = "甲" * 500
        chunks = chunk_text(text, chunk_size=200, overlap=50)
        # 重叠区内容同时出现在相邻两块
        assert chunks[1].startswith("甲" * 50)

    def test_empty_input(self):
        assert chunk_text("", 400, 80) == []
        assert chunk_text("   \n  ", 400, 80) == []

    def test_short_text_single_chunk(self):
        assert chunk_text("很短", 400, 80) == ["很短"]


class TestChunkByParagraphs:
    def test_paragraphs_merged(self):
        text = "\n\n".join(f"第{i}段内容" for i in range(1, 6))
        chunks = chunk_by_paragraphs(text, chunk_size=100, overlap=20)
        # 短段落合并，块数 < 段落数
        assert 1 <= len(chunks) < 5

    def test_long_paragraph_split(self):
        para = "长" * 500
        chunks = chunk_by_paragraphs(para, chunk_size=100, overlap=20)
        assert len(chunks) >= 5
        assert all(len(c) <= 100 for c in chunks)

    def test_mixed(self):
        text = ("短段落甲。\n\n" * 3) + ("超长段落" + "内容" * 300) + "\n\n收尾段"
        chunks = chunk_by_paragraphs(text, chunk_size=100, overlap=20)
        assert len(chunks) >= 2

    def test_empty(self):
        assert chunk_by_paragraphs("", 100, 20) == []
