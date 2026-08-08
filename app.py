"""
知库 DocQA - Flask 应用工厂

用法：
    python app.py            # 开发模式启动（http://localhost:5000）
    flask --app app run      # 或通过 flask CLI
"""
from pathlib import Path

from flask import Flask

import docqa
from docqa.db import init_db
from docqa.routes import chat, knowledge, stats

_PKG_DIR = Path(docqa.__file__).parent


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(_PKG_DIR / "templates"),
        static_folder=str(_PKG_DIR / "static"),
    )
    app.config.from_object("config")

    # 初始化数据库
    init_db(app.config["DB_PATH"])

    # 注册路由蓝图
    app.register_blueprint(knowledge.bp)
    app.register_blueprint(chat.bp)
    app.register_blueprint(stats.bp)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
