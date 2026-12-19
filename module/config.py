import os
from dotenv import load_dotenv

load_dotenv()

# 上傳設定
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'txt', 'pdf'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB

# API 金鑰
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")  # 用於 Embedding 與 LLM 分析

# Pinecone 設定
PINECONE_ENV = os.getenv("PINECONE_ENV", "us-east-1")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "langchain-rag-openai")

# Embedding 設定（OpenAI）；更換模型或維度時須改用新的 Pinecone 索引並重新寫入向量
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "1536"))

# LLM 設定
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-5.4-mini")
# 推理深度：minimal / low / medium / high；留空則不設定（非推理模型如 gpt-4.1 請留空）
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low").strip() or None
