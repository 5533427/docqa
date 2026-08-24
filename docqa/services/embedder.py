"""
向量化：BGE 中文 embedding 模型（sentence-transformers）
- 模型首次使用自动下载（可通过 HF_ENDPOINT 指定镜像）
- 懒加载：仅首次调用时加载，避免拖慢应用启动
- 向量为 float32 numpy 数组，统一归一化（余弦相似度 = 点积）
"""
import logging
import os

import numpy as np

from config import EMBEDDING_MODEL, HF_ENDPOINT

logger = logging.getLogger(__name__)

_model = None


def _get_model():
    """懒加载 embedding 模型（线程安全：GIL 下首次加载后原子赋值）"""
    global _model
    if _model is None:
        os.environ.setdefault("HF_ENDPOINT", HF_ENDPOINT)
        from sentence_transformers import SentenceTransformer
        logger.info("首次加载 embedding 模型 %s（约 1-2 分钟，之后缓存）...", EMBEDDING_MODEL)
        try:
            _model = SentenceTransformer(EMBEDDING_MODEL)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                "BGE 向量模型加载失败（首次使用需在线下载模型）。请按下面任一方式解决：\n"
                "1) 切换下载源：export HF_ENDPOINT=https://huggingface.co 后重启；\n"
                "2) 手动下载模型（huggingface.co/BAAI/bge-small-zh-v1.5）到本地目录，"
                "再 export EMBEDDING_MODEL=本地模型目录路径 后重启；\n"
                "3) 代理环境下确保代理可访问 huggingface.co / hf-mirror.com。\n"
                f"原始错误：{e}"
            ) from e
        logger.info("embedding 模型加载完成")
    return _model


def encode(texts: list[str]) -> np.ndarray:
    """文本列表 → 归一化向量矩阵（shape: [n, dim]）"""
    model = _get_model()
    vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


def model_name() -> str:
    return EMBEDDING_MODEL
