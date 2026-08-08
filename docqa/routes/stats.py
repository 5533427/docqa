"""
统计路由：全站数据看板（ECharts 展示）
"""
import json
from collections import Counter

from flask import Blueprint, current_app, jsonify, render_template

from docqa.db import db_cursor

bp = Blueprint("stats", __name__)


@bp.route("/stats")
def stats_page():
    return render_template("stats.html")


@bp.get("/api/stats")
def api_stats():
    db = current_app.config["DB_PATH"]
    with db_cursor(db) as cur:
        libraries = cur.execute("SELECT * FROM libraries ORDER BY id DESC").fetchall()
        docs = cur.execute("SELECT * FROM documents").fetchall()
        qa = cur.execute("SELECT * FROM qa_records ORDER BY id").fetchall()

    # 库维度的文档数 / 块数
    chunk_counts = Counter()
    doc_counts = Counter()
    for d in docs:
        doc_counts[d["library_id"]] += 1
        with db_cursor(db) as cur:
            row = cur.execute(
                "SELECT COUNT(*) AS n FROM chunks WHERE document_id = ?", (d["id"],)).fetchone()
        chunk_counts[d["library_id"]] += row["n"]

    # 按日期聚合问答量
    daily = Counter()
    tokens_total = 0
    for q in qa:
        daily[q["created_at"][:10]] += 1
        tokens_total += q["prompt_tokens"] + q["completion_tokens"]

    days = 14
    from datetime import date, timedelta
    today = date.today()
    trend = []
    for i in range(days - 1, -1, -1):
        d = (today - timedelta(days=i)).isoformat()
        trend.append({"date": d, "count": daily.get(d, 0)})

    return jsonify({
        "total": {
            "libraries": len(libraries),
            "documents": len(docs),
            "chunks": sum(chunk_counts.values()),
            "qa": len(qa),
            "tokens": tokens_total,
        },
        "libraries": [{
            "id": l["id"], "name": l["name"],
            "documents": doc_counts.get(l["id"], 0),
            "chunks": chunk_counts.get(l["id"], 0),
        } for l in libraries],
        "trend": trend,
    })
