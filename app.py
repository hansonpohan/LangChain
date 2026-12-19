import os
import logging

from flask import Flask
from flask_cors import CORS

from module.config import UPLOAD_FOLDER, MAX_CONTENT_LENGTH
from module.routes import blueprint

# 設置日誌
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# 設置上傳文件夾
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# 註冊 Blueprint（包含所有 API 路由）
app.register_blueprint(blueprint)

if __name__ == '__main__':
    from module.rag_system import rag_system
    if rag_system:
        logger.info("啟動 LangChain RAG Flask 應用程序...")
        app.run(debug=True, host='0.0.0.0', port=5001)
    else:
        logger.error("無法啟動應用程序 - RAG 系統初始化失敗")
