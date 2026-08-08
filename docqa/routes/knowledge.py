"""
知识库路由：库管理、文档上传/解析/切块/向量化入库
"""
import logging
import os

from flask import (Blueprint, current_app, flash, jsonify, redirect,
                   render_template, request, session, url_for)
from werkzeug.utils import secure_filename

from docqa.db import (create_document, create_library, delete_document,
                      delete_library, get_document, get_library, insert_chunks,
                      list_documents, list_libraries, update_document_status,
                      update_library)
from docqa.services.chunker import chunk_by_paragraphs
from docqa.services.embedder import encode
from docqa.services.parser import parse_document

bp = Blueprint("knowledge", __name__)
logger = logging.getLogger(__name__)

LIB_PW_PREFIX = "docqa_lib_pw_"


def _is_unlocked(library_id: int) -> bool:
    return session.get(f"{LIB_PW_PREFIX}{library_id}", False)


# ---------- 页面 ----------

@bp.route("/libraries")
def libraries_page():
    return render_template("libraries.html", libraries=list_libraries(current_app.config["DB_PATH"]))


@bp.route("/libraries/<int:library_id>")
def library_detail(library_id: int):
    lib = get_library(current_app.config["DB_PATH"], library_id)
    if lib is None:
        flash("知识库不存在", "warning")
        return redirect(url_for("knowledge.libraries_page"))
    docs = list_documents(current_app.config["DB_PATH"], library_id)
    return render_template("library_detail.html", lib=lib, documents=docs)


# ---------- 库管理 API ----------

@bp.post("/api/libraries")
def api_create_library():
    name = (request.form.get("name") or "").strip()
    if not name:
        return jsonify({"error": "库名称不能为空"}), 400
    if len(name) > 50:
        return jsonify({"error": "库名称最长 50 字"}), 400
    lib_id = create_library(
        current_app.config["DB_PATH"], name,
        request.form.get("description", "").strip(),
        request.form.get("password", "").strip(),
    )
    return jsonify({"id": lib_id, "redirect": url_for("knowledge.library_detail", library_id=lib_id)})


@bp.post("/api/libraries/<int:library_id>")
def api_update_library(library_id: int):
    update_library(current_app.config["DB_PATH"], library_id,
                   request.form["name"].strip(),
                   request.form.get("description", "").strip(),
                   request.form.get("password", "").strip())
    return jsonify({"ok": True})


@bp.post("/api/libraries/<int:library_id>/delete")
def api_delete_library(library_id: int):
    delete_library(current_app.config["DB_PATH"], library_id)
    return jsonify({"ok": True})


@bp.post("/api/libraries/<int:library_id>/unlock")
def api_unlock_library(library_id: int):
    lib = get_library(current_app.config["DB_PATH"], library_id)
    if lib is None:
        return jsonify({"error": "知识库不存在"}), 404
    password = request.form.get("password", "")
    if lib["password"] and password != lib["password"]:
        return jsonify({"error": "密码错误"}), 403
    session[f"{LIB_PW_PREFIX}{library_id}"] = True
    return jsonify({"ok": True})


# ---------- 文档上传与入库 ----------

@bp.post("/api/libraries/<int:library_id>/upload")
def api_upload_document(library_id: int):
    """上传文档 → 解析 → 切块 → 向量化 → 入库（同步执行，处理完成返回块数）"""
    lib = get_library(current_app.config["DB_PATH"], library_id)
    if lib is None:
        return jsonify({"error": "知识库不存在"}), 404
    if lib["password"] and not _is_unlocked(library_id):
        return jsonify({"error": "该知识库需要密码访问"}), 403

    file = request.files.get("file")
    if file is None or not file.filename:
        return jsonify({"error": "未选择文件"}), 400

    filename = secure_filename(file.filename)
    ext = os.path.splitext(filename)[1].lower()
    if ext not in current_app.config["ALLOWED_EXTENSIONS"]:
        return jsonify({"error": f"不支持的文件类型 {ext}，支持 PDF / Word / TXT / MD"}), 400

    save_path = os.path.join(current_app.config["UPLOAD_DIR"], f"{library_id}_{filename}")
    file.save(save_path)
    if os.path.getsize(save_path) > current_app.config["MAX_FILE_SIZE_MB"] * 1024 * 1024:
        os.remove(save_path)
        return jsonify({"error": f"文件超过 {current_app.config['MAX_FILE_SIZE_MB']}MB 限制"}), 400

    doc_id = create_document(current_app.config["DB_PATH"], library_id, filename, ext.lstrip("."))
    try:
        # 1. 解析
        text = parse_document(save_path, filename)
        # 2. 切块
        chunks = chunk_by_paragraphs(text, current_app.config["CHUNK_SIZE"],
                                     current_app.config["CHUNK_OVERLAP"])
        if not chunks:
            raise ValueError("未能从文档中提取到有效文本（可能是扫描版 PDF）")
        # 3. 向量化（整批编码，性能好）
        vectors = encode(chunks)
        # 4. 入库
        rows = [(seq, content, vectors[seq].tobytes()) for seq, content in enumerate(chunks)]
        insert_chunks(current_app.config["DB_PATH"], doc_id, rows)
        logger.info("文档 %s 入库完成：%d 块", filename, len(chunks))
        return jsonify({"ok": True, "doc_id": doc_id, "chunk_count": len(chunks)})
    except Exception as e:
        update_document_status(current_app.config["DB_PATH"], doc_id, "failed", str(e))
        logger.exception("文档处理失败: %s", filename)
        return jsonify({"error": f"文档处理失败：{e}"}), 500


@bp.post("/api/documents/<int:doc_id>/delete")
def api_delete_document(doc_id: int):
    doc = get_document(current_app.config["DB_PATH"], doc_id)
    if doc is None:
        return jsonify({"error": "文档不存在"}), 404
    delete_document(current_app.config["DB_PATH"], doc_id)
    return jsonify({"ok": True})
