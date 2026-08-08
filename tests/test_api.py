"""接口测试：知识库 CRUD、文档入库、检索预览、问答（mock AI）"""
import io


def upload_txt(client, library_id: int, content: str, filename: str = "demo.txt"):
    """上传文本文件的辅助函数（内联定义，避免与 site-packages 的 tests 包冲突）"""
    data = {"file": (io.BytesIO(content.encode("utf-8")), filename)}
    return client.post(f"/api/libraries/{library_id}/upload", data=data,
                       content_type="multipart/form-data")


class TestLibraryApi:
    def test_create_and_list(self, client):
        resp = client.post("/api/libraries", data={"name": "测试库", "description": "测试"})
        assert resp.status_code == 200
        lib_id = resp.get_json()["id"]

        resp = client.get("/libraries")
        assert "测试库" in resp.get_data(as_text=True)

    def test_create_empty_name_rejected(self, client):
        resp = client.post("/api/libraries", data={"name": "  "})
        assert resp.status_code == 400

    def test_delete_library(self, client):
        lib_id = client.post("/api/libraries", data={"name": "待删除"}).get_json()["id"]
        resp = client.post(f"/api/libraries/{lib_id}/delete")
        assert resp.get_json()["ok"] is True
        assert client.get(f"/libraries/{lib_id}").status_code == 302  # 重定向回列表

    def test_private_library_requires_password(self, client):
        lib_id = client.post("/api/libraries",
                             data={"name": "私密库", "password": "secret"}).get_json()["id"]
        # 未解锁上传 → 403
        resp = upload_txt(client, lib_id, "内容")
        assert resp.status_code == 403
        # 密码错误 → 403
        assert client.post(f"/api/libraries/{lib_id}/unlock",
                           data={"password": "wrong"}).status_code == 403
        # 正确密码解锁
        resp = client.post(f"/api/libraries/{lib_id}/unlock", data={"password": "secret"})
        assert resp.get_json()["ok"] is True
        assert upload_txt(client, lib_id, "内容").status_code == 200


class TestDocumentUpload:
    def test_upload_txt_and_chunk(self, client):
        lib_id = client.post("/api/libraries", data={"name": "文档库"}).get_json()["id"]
        content = "\n\n".join(f"这是第{i}段测试内容，介绍知识库问答系统的基本原理。" for i in range(1, 30))
        resp = upload_txt(client, lib_id, content)
        data = resp.get_json()
        assert data["ok"] is True
        assert data["chunk_count"] >= 2

        # 详情页能看到文档
        page = client.get(f"/libraries/{lib_id}").get_data(as_text=True)
        assert "demo.txt" in page and "已入库" in page

    def test_upload_unsupported_type(self, client):
        lib_id = client.post("/api/libraries", data={"name": "类型库"}).get_json()["id"]
        import io
        resp = client.post(f"/api/libraries/{lib_id}/upload",
                           data={"file": (io.BytesIO(b"x"), "a.exe")},
                           content_type="multipart/form-data")
        assert resp.status_code == 400
        assert "不支持" in resp.get_json()["error"]

    def test_delete_document(self, client):
        lib_id = client.post("/api/libraries", data={"name": "删档库"}).get_json()["id"]
        doc_id = upload_txt(client, lib_id, "内容" * 300).get_json()["doc_id"]
        resp = client.post(f"/api/documents/{doc_id}/delete")
        assert resp.get_json()["ok"] is True


class TestSearchAndChat:
    def test_search_preview(self, client):
        lib_id = client.post("/api/libraries", data={"name": "检索库"}).get_json()["id"]
        upload_txt(client, lib_id, "\n\n".join(
            "系统架构包含前端界面、后端服务与数据库三层。" for _ in range(20)))

        resp = client.post("/api/search/preview", json={
            "library_id": lib_id, "question": "系统架构是什么", "top_k": 3, "threshold": 0.1,
        })
        blocks = resp.get_json()["blocks"]
        assert len(blocks) <= 3
        assert all("document" in b and "score" in b for b in blocks)

    def test_chat_without_api_key_returns_error(self, client):
        lib_id = client.post("/api/libraries", data={"name": "问答库"}).get_json()["id"]
        upload_txt(client, lib_id, "内容" * 300)

        resp = client.post("/api/chat", json={
            "library_id": lib_id, "question": "测试问题", "top_k": 3, "threshold": 0.1,
        })
        assert resp.status_code == 200
        assert "text/event-stream" in resp.content_type
        assert "未配置 AI API Key" in resp.get_data(as_text=True)

    def test_chat_without_library(self, client):
        resp = client.post("/api/chat", json={"question": "你好"})
        assert resp.status_code == 400

    def test_empty_library_returns_no_content(self, client):
        lib_id = client.post("/api/libraries", data={"name": "空库"}).get_json()["id"]
        resp = client.post("/api/chat", json={
            "library_id": lib_id, "question": "有什么内容", "top_k": 3, "threshold": 0.1,
        })
        body = resp.get_data(as_text=True)
        assert "未在知识库中找到" in body
