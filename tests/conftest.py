"""pytest 共享夹具：隔离的临时数据库 + mock embedding（不依赖模型下载）"""
import sys
from pathlib import Path

import numpy as np
import pytest

# 保证项目根目录在 sys.path 中（直接运行 pytest 时也能 import config）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as config_module


@pytest.fixture
def app(tmp_path, monkeypatch):
    """测试用 Flask 应用：临时 SQLite + 临时上传目录 + mock embedding"""
    monkeypatch.setattr(config_module, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(config_module, "UPLOAD_DIR", str(tmp_path / "uploads"))
    import os
    os.makedirs(config_module.UPLOAD_DIR, exist_ok=True)

    from app import create_app
    app = create_app()
    app.config["TESTING"] = True
    app.config["CHUNK_SIZE"] = 100      # 小切块，测试更快
    app.config["CHUNK_OVERLAP"] = 20

    # mock embedding：返回固定维度随机向量（检索只关心相对相似度）
    def fake_encode(texts):
        rng = np.random.RandomState(42)
        vecs = rng.randn(len(texts), 16).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs

    monkeypatch.setattr("docqa.services.embedder.encode", fake_encode)
    monkeypatch.setattr("docqa.routes.chat.encode", fake_encode)
    monkeypatch.setattr("docqa.routes.knowledge.encode", fake_encode)
    return app


@pytest.fixture
def client(app):
    return app.test_client()


def upload_txt(client, library_id: int, content: str, filename: str = "demo.txt"):
    """上传文本文件的辅助函数"""
    import io
    data = {"file": (io.BytesIO(content.encode("utf-8")), filename)}
    return client.post(f"/api/libraries/{library_id}/upload", data=data,
                       content_type="multipart/form-data")
