"""
知库 DocQA - 全局配置

所有配置均可通过环境变量覆盖，优先级：环境变量 > 本文件默认值。
"""
import os

# ---------- 基础 ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")          # SQLite 数据库目录
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")     # 上传的原始文档
DB_PATH = os.path.join(DATA_DIR, "docqa.db")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ---------- AI 配置（OpenAI 兼容协议 + Anthropic 双协议）----------
# provider: openai / anthropic
AI_PROVIDER = os.environ.get("AI_PROVIDER", "openai")
AI_BASE_URL = os.environ.get("AI_BASE_URL", "https://api.deepseek.com")
AI_API_KEY = os.environ.get("AI_API_KEY", "")
AI_MODEL = os.environ.get("AI_MODEL", "")
# 未指定模型时的默认值
DEFAULT_MODELS = {"openai": "deepseek-chat", "anthropic": "claude-opus-4-8"}

# ---------- 文档解析 ----------
MAX_FILE_SIZE_MB = 10                       # 单文件大小上限
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

# ---------- 切块参数 ----------
CHUNK_SIZE = 400                            # 每块约 400 字
CHUNK_OVERLAP = 80                          # 相邻块重叠 80 字

# ---------- 检索参数（问答页可调） ----------
DEFAULT_TOP_K = 5                           # 默认取前 5 块
DEFAULT_THRESHOLD = 0.25                    # 相似度阈值（低于则视为无相关内容）

# ---------- 向量化 ----------
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
# 模型下载镜像（中国大陆网络建议开启：HF_ENDPOINT=https://hf-mirror.com）
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")

# ---------- 会话 ----------
SECRET_KEY = os.environ.get("SECRET_KEY", "docqa-dev-secret-key")
