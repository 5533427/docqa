# 📚 知库 DocQA · RAG 知识库问答系统

一个基于 **Flask + BGE 中文向量模型 + Claude/DeepSeek** 的本地知识库问答系统：上传文档 → 自动解析切块向量化 → 自然语言提问，回答**带引用来源**，支持检索调优、多知识库隔离与数据看板。

> 适合作为：课程设计 / 毕业设计 / RAG 入门全栈项目。本地运行、数据不出本机、无外部数据库依赖。

---

## ✨ 功能特性

| 模块 | 功能 |
| --- | --- |
| 📄 **文档入库** | 支持 **PDF / Word / TXT / Markdown**，自动解析 → 段落优先切块（带重叠）→ 向量化入库，状态实时可见 |
| 🧠 **语义检索** | **BGE-small-zh** 中文向量模型（512 维，语义级匹配），numpy 余弦检索，命中块按相似度排序 |
| 💬 **知识库问答** | SSE 流式回答，答案**标注引用编号 [n]**，引用可展开查看原文块与相似度得分 |
| 🔍 **检索调优** | Top-K / 相似度阈值滑条实时调，**检索预览**先看命中再提问（不消耗 Token），可勾选指定资料块参与回答 |
| 🔒 **多库隔离** | 多知识库独立管理；私有库可设访问密码，未解锁无法查看/提问 |
| 📊 **数据看板** | 知识库 / 文档 / 文本块 / 问答次数统计，近 14 天问答趋势图、库分布饼图（ECharts） |
| 🕐 **问答历史** | 全部问答记录持久化，含引用、参数与 Token 消耗 |
| 🔌 **双协议 AI** | **OpenAI 兼容协议**（DeepSeek / OpenAI / Kimi…）+ **Anthropic Claude** 官方 SDK，环境变量一键切换 |

## 🖼 界面预览

| 问答页（流式回答 + 引用标注） | 知识库管理 |
| --- | --- |
| ![问答页](docs/screenshots/chat.png) | ![知识库](docs/screenshots/libraries.png) |

| 数据看板 |
| --- |
| ![数据看板](docs/screenshots/stats.png) |

## 🧱 技术栈

- **后端**：Flask 3 + SQLite（标准库 sqlite3，零 ORM 依赖）
- **向量化**：`sentence-transformers` + `BAAI/bge-small-zh-v1.5`（中文语义模型，约 95MB，首次使用自动下载）
- **检索**：numpy 余弦相似度（向量已归一化，教学级规模毫秒级；可平滑替换 faiss/chromadb）
- **AI**：OpenAI 兼容协议流式客户端（自研，SSE 解析）+ Anthropic 官方 Python SDK
- **前端**：Jinja2 + Bootstrap 5 + ECharts（静态资源本地化，离线可用）
- **文档解析**：pypdf（PDF）+ python-docx（Word）
- **测试**：pytest（19 个用例，embedding 用 mock，CI 无需下载模型）

## 📐 RAG 流程

```mermaid
flowchart LR
    A[上传文档<br/>PDF/Word/TXT/MD] --> B[解析提取文本]
    B --> C[段落优先切块<br/>400字 + 80字重叠]
    C --> D[BGE 中文向量化]
    D --> E[(SQLite<br/>chunks + vector)]
    Q[用户提问] --> F[BGE 向量化]
    F --> G[余弦相似度 Top-K]
    G --> H[按阈值过滤命中块]
    H --> I[组装提示词<br/>引用编号 + 上下文]
    I --> J[AI 流式生成]
    J --> K[回答标注 [n] 引用]
    K --> L[落库问答记录]
```

## 🚀 快速开始

> 需要：**Python 3.10+**（验证于 3.12）

```bash
# 1. 安装依赖（Windows 建议先装 CPU 版 torch，避免下载 CUDA 版）
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 2. 配置 AI Key（二选一，也可问答时再配）
#    export AI_API_KEY=sk-xxx            # DeepSeek / OpenAI
#    export AI_PROVIDER=anthropic        # 切换 Claude（AI_API_KEY 填 Anthropic Key）

# 3. 启动
python app.py
```

打开 **http://localhost:5000**：

1. **知识库** → 新建知识库 → 上传文档（首次向量化会自动下载 BGE 模型，约 1-2 分钟）
2. **问答** → 选知识库 → 输入问题 → 点「检索预览」看命中 → 发送
3. 无 AI Key 也能用「检索预览」体验语义检索；配置 Key 后获得带引用的流式回答

### 配置项（环境变量）

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `AI_PROVIDER` | `openai` | `openai`（兼容协议）/ `anthropic` |
| `AI_BASE_URL` | `https://api.deepseek.com` | OpenAI 兼容接口地址 |
| `AI_API_KEY` | 空 | API Key |
| `AI_MODEL` | 按厂商自动 | 模型名（如 `deepseek-chat` / `claude-opus-4-8`） |
| `EMBEDDING_MODEL` | `BAAI/bge-small-zh-v1.5` | 向量模型 |
| `HF_ENDPOINT` | `https://hf-mirror.com` | 模型下载镜像（中国大陆网络） |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `400` / `80` | 切块参数 |

## 📁 项目结构

```
docqa/
├── app.py                    # Flask 应用工厂与启动入口
├── config.py                 # 全部配置（环境变量可覆盖）
├── requirements.txt
├── docqa/
│   ├── db.py                 # SQLite 数据层（库/文档/块/问答记录）
│   ├── services/
│   │   ├── parser.py         # PDF / Word / TXT / MD 解析
│   │   ├── chunker.py        # 段落优先切块 + 重叠
│   │   ├── embedder.py       # BGE 向量化（懒加载模型）
│   │   ├── retriever.py      # numpy 余弦检索
│   │   └── ai.py             # 双协议 AI 客户端 + RAG 提示词
│   ├── routes/
│   │   ├── knowledge.py      # 库管理、文档上传入库
│   │   ├── chat.py           # 检索预览 + SSE 流式问答
│   │   └── stats.py          # 数据看板
│   ├── templates/            # Jinja2 页面
│   └── static/               # Bootstrap / ECharts（本地化）
├── tests/                    # pytest（mock embedding，CI 友好）
└── docs/screenshots/         # 界面截图
```

## 📡 API 一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/libraries` | 新建知识库（含可选访问密码） |
| POST | `/api/libraries/<id>/delete` | 删除库（级联清理） |
| POST | `/api/libraries/<id>/upload` | 上传文档 → 解析 → 切块 → 向量化 → 入库 |
| POST | `/api/libraries/<id>/unlock` | 私有库密码解锁 |
| POST | `/api/search/preview` | **检索预览**：只检索不调用 AI |
| POST | `/api/chat` | **SSE 流式问答**：`start → delta×N → done / error` |
| GET | `/api/qa/history` | 问答历史 |
| GET | `/api/stats` | 看板数据（总量 / 趋势 / 库分布） |

## ✅ 测试

```bash
pip install pytest
pytest tests/ -q      # 19 个用例：切块、库 CRUD、上传入库、密码隔离、检索、SSE 格式
```

测试中的向量化使用 mock（固定随机向量），**无需下载模型**，CI 可在秒级完成。

## 🤔 常见问题

- **上传扫描版 PDF 报"未能提取到有效文本"**：扫描件是图片，无文字层，需先 OCR。
- **首次上传很慢**：在下载 BGE 模型（~95MB，走 hf-mirror），后续秒级。
- **首次上传文档报错「模型下载失败 / couldn't connect」**：在线下载 BGE 模型失败。按下面任一方式解决：
  1. 切换下载源后重启：`export HF_ENDPOINT=https://huggingface.co`（默认 hf-mirror.com 可能因重定向/网络原因失败）；
  2. 手动下载模型到本地（在 [huggingface.co/BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) 下载整个目录），
     再 `export EMBEDDING_MODEL=/你的路径/bge-small-zh-v1.5` 后重启，完全离线运行；
  3. 使用代理时，确保代理能访问 huggingface.co / hf-mirror.com。
- **Windows 安装 torch 过大**：先执行 `pip install torch --index-url https://download.pytorch.org/whl/cpu`（约 200MB CPU 版）。
- **量化口径**：Token 用量取厂商 usage 返回值。
- **为什么用 numpy 检索而不是 faiss**：教学/个人规模（数千块）numpy 毫秒级足够，代码透明可读；生产规模可替换 `faiss.IndexFlatIP`（接口几乎一致）。

## 🗺 Roadmap

- [ ] 文档重传（增量更新块）
- [ ] 扫描版 PDF OCR（PaddleOCR 接入）
- [ ] 问答结果导出（Markdown）
- [ ] faiss / chromadb 可选后端
- [ ] 多用户与登录鉴权

## 📄 License

[MIT](LICENSE)
