"""
SQLite 数据层：知识库 / 文档 / 文本块 / 问答记录
使用标准库 sqlite3（轻量透明，教学友好），线程安全通过 check_same_thread=False + 每请求短连接保证。
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime


def get_connection(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


@contextmanager
def db_cursor(db_path: str):
    """短事务：with db_cursor(...) as cur: ... 自动提交/回滚/关闭"""
    conn = get_connection(db_path)
    try:
        cur = conn.cursor()
        yield cur
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


SCHEMA = """
CREATE TABLE IF NOT EXISTS libraries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    description TEXT DEFAULT '',
    password TEXT DEFAULT '',            -- 访问密码，空表示公开
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    library_id INTEGER NOT NULL,
    filename TEXT NOT NULL,
    file_type TEXT NOT NULL,             -- pdf / docx / txt / md
    chunk_count INTEGER DEFAULT 0,
    status TEXT DEFAULT 'processing',    -- processing / ready / failed
    error TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (library_id) REFERENCES libraries(id)
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL,
    seq INTEGER NOT NULL,                -- 块在文档内的序号
    content TEXT NOT NULL,
    vector BLOB NOT NULL,                -- float32 向量（np.ndarray.tobytes）
    FOREIGN KEY (document_id) REFERENCES documents(id)
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);

CREATE TABLE IF NOT EXISTS qa_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    library_id INTEGER NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    refs_json TEXT DEFAULT '[]',         -- [{document, content, score}]
    top_k INTEGER NOT NULL,
    threshold REAL NOT NULL,
    prompt_tokens INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (library_id) REFERENCES libraries(id)
);
CREATE INDEX IF NOT EXISTS idx_qa_lib ON qa_records(library_id);
"""


def init_db(db_path: str) -> None:
    with db_cursor(db_path) as cur:
        cur.executescript(SCHEMA)


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ---------- 知识库 ----------

def create_library(db_path: str, name: str, description: str = "", password: str = "") -> int:
    with db_cursor(db_path) as cur:
        cur.execute(
            "INSERT INTO libraries (name, description, password, created_at) VALUES (?,?,?,?)",
            (name, description, password, now()),
        )
        return cur.lastrowid


def list_libraries(db_path: str) -> list[sqlite3.Row]:
    with db_cursor(db_path) as cur:
        return cur.execute(
            """
            SELECT l.*,
                   (SELECT COUNT(*) FROM documents d WHERE d.library_id = l.id) AS doc_count,
                   (SELECT COUNT(*) FROM chunks c
                      JOIN documents d ON c.document_id = d.id
                     WHERE d.library_id = l.id) AS chunk_count
              FROM libraries l ORDER BY l.id DESC
            """
        ).fetchall()


def get_library(db_path: str, library_id: int) -> sqlite3.Row | None:
    with db_cursor(db_path) as cur:
        return cur.execute("SELECT * FROM libraries WHERE id = ?", (library_id,)).fetchone()


def update_library(db_path: str, library_id: int, name: str, description: str, password: str) -> None:
    with db_cursor(db_path) as cur:
        cur.execute(
            "UPDATE libraries SET name = ?, description = ?, password = ? WHERE id = ?",
            (name, description, password, library_id),
        )


def delete_library(db_path: str, library_id: int) -> None:
    """级联删除：库 → 文档 → 块 → 问答记录"""
    with db_cursor(db_path) as cur:
        doc_ids = [r["id"] for r in cur.execute(
            "SELECT id FROM documents WHERE library_id = ?", (library_id,)).fetchall()]
        for doc_id in doc_ids:
            cur.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
        cur.execute("DELETE FROM documents WHERE library_id = ?", (library_id,))
        cur.execute("DELETE FROM qa_records WHERE library_id = ?", (library_id,))
        cur.execute("DELETE FROM libraries WHERE id = ?", (library_id,))


# ---------- 文档 ----------

def create_document(db_path: str, library_id: int, filename: str, file_type: str) -> int:
    with db_cursor(db_path) as cur:
        cur.execute(
            "INSERT INTO documents (library_id, filename, file_type, status, created_at) VALUES (?,?,?,?,?)",
            (library_id, filename, file_type, "processing", now()),
        )
        return cur.lastrowid


def list_documents(db_path: str, library_id: int) -> list[sqlite3.Row]:
    with db_cursor(db_path) as cur:
        return cur.execute(
            "SELECT * FROM documents WHERE library_id = ? ORDER BY id DESC", (library_id,)
        ).fetchall()


def get_document(db_path: str, doc_id: int) -> sqlite3.Row | None:
    with db_cursor(db_path) as cur:
        return cur.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()


def update_document_status(db_path: str, doc_id: int, status: str, error: str = "") -> None:
    with db_cursor(db_path) as cur:
        cur.execute("UPDATE documents SET status = ?, error = ? WHERE id = ?",
                    (status, error, doc_id))


def delete_document(db_path: str, doc_id: int) -> None:
    with db_cursor(db_path) as cur:
        cur.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
        cur.execute("DELETE FROM documents WHERE id = ?", (doc_id,))


# ---------- 文本块 ----------

def insert_chunks(db_path: str, document_id: int, chunks: list[tuple[int, str, bytes]]) -> None:
    """批量插入块：(seq, content, vector_bytes)"""
    with db_cursor(db_path) as cur:
        cur.executemany(
            "INSERT INTO chunks (document_id, seq, content, vector) VALUES (?,?,?,?)",
            [(document_id, seq, content, vec) for seq, content, vec in chunks],
        )
        cur.execute("UPDATE documents SET chunk_count = ?, status = 'ready' WHERE id = ?",
                    (len(chunks), document_id))


def load_all_vectors(db_path: str, library_id: int) -> list[dict]:
    """加载某库全部块（id / content / vector），供检索"""
    with db_cursor(db_path) as cur:
        rows = cur.execute(
            """
            SELECT c.id, c.content, c.vector, d.filename, c.seq
              FROM chunks c JOIN documents d ON c.document_id = d.id
             WHERE d.library_id = ?
            """,
            (library_id,),
        ).fetchall()
    return [dict(r) for r in rows]


# ---------- 问答记录 ----------

def save_qa(db_path: str, library_id: int, question: str, answer: str,
            refs: list[dict], top_k: int, threshold: float,
            prompt_tokens: int, completion_tokens: int) -> int:
    with db_cursor(db_path) as cur:
        cur.execute(
            """INSERT INTO qa_records (library_id, question, answer, refs_json, top_k, threshold,
                                       prompt_tokens, completion_tokens, created_at) VALUES (?,?,?,?,?,?,?,?,?)""",
            (library_id, question, answer, json.dumps(refs, ensure_ascii=False),
             top_k, threshold, prompt_tokens, completion_tokens, now()),
        )
        return cur.lastrowid


def list_qa(db_path: str, library_id: int | None = None, limit: int = 50) -> list[sqlite3.Row]:
    with db_cursor(db_path) as cur:
        if library_id:
            return cur.execute(
                "SELECT * FROM qa_records WHERE library_id = ? ORDER BY id DESC LIMIT ?",
                (library_id, limit)).fetchall()
        return cur.execute(
            "SELECT q.*, l.name AS library_name FROM qa_records q JOIN libraries l ON q.library_id = l.id "
            "ORDER BY q.id DESC LIMIT ?", (limit,)).fetchall()
