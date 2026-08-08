"""
向量检索：余弦相似度 Top-K
- 向量已归一化，余弦相似度 = 点积
- 数据量为教学/个人规模（数千块），numpy 全量计算毫秒级；
  生产级可平滑替换为 faiss / chromadb（README 有说明）
"""
import numpy as np

from docqa.services import embedder


def search(vectors: list[bytes], query_vector: np.ndarray, top_k: int,
           threshold: float) -> list[tuple[int, float]]:
    """
    在向量列表中检索与 query_vector 最相似的 top_k 个。
    返回 [(索引, 相似度)]，按相似度降序；相似度低于 threshold 的结果被过滤。
    """
    if not vectors:
        return []
    matrix = np.frombuffer(vectors[0], dtype=np.float32)
    dim = matrix.shape[0]
    all_vecs = np.empty((len(vectors), dim), dtype=np.float32)
    for i, v in enumerate(vectors):
        all_vecs[i] = np.frombuffer(v, dtype=np.float32)

    # 归一化向量 → 余弦 = 点积
    scores = all_vecs @ query_vector.reshape(-1)

    # 取 top_k（可超过 k 再过滤，保证过滤后尽量保留）
    k = min(len(vectors), max(top_k * 2, top_k))
    top_idx = np.argsort(scores)[::-1][:k]

    results = []
    for i in top_idx:
        score = float(scores[i])
        if score < threshold:
            break  # 已按降序，后续更小
        results.append((int(i), score))
        if len(results) >= top_k:
            break
    return results
