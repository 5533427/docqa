"""
问答路由：检索预览（调优面板）+ SSE 流式问答 + 历史记录
"""
import json
import queue
import threading

from flask import Blueprint, Response, current_app, jsonify, render_template, request, session, url_for
import numpy as np

from docqa.db import (get_library, list_libraries, load_all_vectors, save_qa, list_qa)
from docqa.services.ai import AiConfig, build_rag_prompt, stream_chat
from docqa.services.embedder import encode
from docqa.services.retriever import search

bp = Blueprint("chat", __name__)

LIB_PW_PREFIX = "docqa_lib_pw_"


def _pick_blocks(db_path, library_id: int, question: str, top_k: int,
                 threshold: float) -> list[dict]:
    """检索库中与问题最相关的块，返回 [{id, content, document, score}]"""
    items = load_all_vectors(db_path, library_id)
    if not items:
        return []
    query_vec = encode([question])[0]
    hits = search([i["vector"] for i in items], query_vec, top_k, threshold)
    blocks = []
    for idx, score in hits:
        it = items[idx]
        blocks.append({
            "id": it["id"],
            "content": it["content"],
            "document": it["filename"],
            "score": round(score, 4),
        })
    return blocks


# ---------- 页面 ----------

@bp.route("/")
def index():
    libs = list_libraries(current_app.config["DB_PATH"])
    return render_template("index.html", libraries=libs,
                           active_lib=request.args.get("lib", type=int))


@bp.route("/history")
def history_page():
    return render_template("history.html",
                           records=list_qa(current_app.config["DB_PATH"]))


# ---------- API ----------

@bp.post("/api/search/preview")
def api_search_preview():
    """检索预览：只检索不调用 AI，供调优面板调整 Top-K / 阈值 / 勾选块"""
    body = request.get_json(silent=True) or {}
    library_id = body.get("library_id")
    question = (body.get("question") or "").strip()
    if not library_id or not question:
        return jsonify({"error": "参数不完整"}), 400
    if not _can_access(library_id):
        return jsonify({"error": "该知识库需要密码访问"}), 403

    top_k = max(1, min(int(body.get("top_k", 5)), 10))
    threshold = max(0.0, min(float(body.get("threshold", 0.25)), 0.9))
    blocks = _pick_blocks(current_app.config["DB_PATH"], library_id, question, top_k, threshold)
    return jsonify({"blocks": blocks})


@bp.post("/api/chat")
def api_chat():
    """SSE 流式问答：检索 → 生成 → 落库。
    事件：start → delta×N → done{answer, refs, tokens} / error"""
    body = request.get_json(silent=True) or {}
    library_id = body.get("library_id")
    question = (body.get("question") or "").strip()
    if not library_id or not question:
        return jsonify({"error": "参数不完整"}), 400
    if not _can_access(library_id):
        return jsonify({"error": "该知识库需要密码访问"}), 403
    if len(question) > 2000:
        return jsonify({"error": "问题最长 2000 字"}), 400

    top_k = max(1, min(int(body.get("top_k", 5)), 10))
    threshold = max(0.0, min(float(body.get("threshold", 0.25)), 0.9))
    selected_ids = body.get("chunk_ids")  # 可选：用户勾选指定块
    app = current_app._get_current_object()

    def generate():
        # generator 惰性执行，显式保持应用上下文（测试/长连接场景下请求上下文可能已退出）
        with app.app_context():
            try:
                # 1. 检索
                blocks = _pick_blocks(current_app.config["DB_PATH"], library_id,
                                      question, top_k, threshold)
                # 用户勾选过滤
                if selected_ids:
                    blocks = [b for b in blocks if b["id"] in selected_ids]
                if not blocks:
                    yield _sse("done", {"answer": "未在知识库中找到与问题相关的内容。"
                                                  "可尝试：放宽相似度阈值、增大 Top-K、或补充更多资料。",
                                        "refs": [], "tokens": {}})
                    return

                # 2. 生成（先推送 start 事件，携带检索到的引用块）
                yield _sse("start", {"refs": blocks})
                cfg = AiConfig()
                cfg.require_key()
                prompt = build_rag_prompt(blocks, question)

                # 真实流式：worker 线程把大模型增量放入队列，generator 实时转发 SSE，
                # 避免"全部生成完再一次性推送"导致前端长时间停留在"思考中…"
                delta_q = queue.Queue()

                def _worker():
                    try:
                        full_text, pt, ct = stream_chat(
                            cfg, prompt, question, lambda text: delta_q.put(text))
                        delta_q.put(("__done__", full_text, pt, ct))
                    except Exception as e:  # noqa: BLE001
                        delta_q.put(("__error__", e))

                t = threading.Thread(target=_worker, daemon=True)
                t.start()
                full = ""
                pt = ct = 0
                while True:
                    item = delta_q.get()
                    if isinstance(item, tuple):
                        if item[0] == "__done__":
                            _, full, pt, ct = item
                            break
                        if item[0] == "__error__":
                            raise item[1]
                    else:
                        full += item
                        yield _sse("delta", {"content": item})

                # 3. 落库
                refs = [{k: b[k] for k in ("document", "content", "score")} for b in blocks]
                save_qa(current_app.config["DB_PATH"], library_id, question, full,
                        refs, top_k, threshold, pt, ct)
                yield _sse("done", {"answer": full, "refs": refs,
                                    "tokens": {"prompt": pt, "completion": ct}})
            except Exception as e:
                yield _sse("error", {"message": str(e)})

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@bp.get("/api/qa/history")
def api_history():
    records = list_qa(current_app.config["DB_PATH"])
    return jsonify([{
        "id": r["id"], "library_id": r["library_id"], "question": r["question"],
        "answer": r["answer"], "refs": json.loads(r["refs_json"]),
        "created_at": r["created_at"],
    } for r in records])


def _can_access(library_id: int) -> bool:
    lib = get_library(current_app.config["DB_PATH"], library_id)
    if lib is None:
        return False
    return not lib["password"] or session.get(f"{LIB_PW_PREFIX}{library_id}", False)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
