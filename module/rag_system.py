import os
import logging
import time
import traceback

# 在導入 pinecone 之前設置環境變數以禁用插件檢查
os.environ['PINECONE_SKIP_PLUGIN_CHECK'] = 'true'

import PyPDF2
import pdfplumber
from typing import List, Dict, Any, Optional

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_classic.chains import RetrievalQA
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from pinecone import Pinecone, ServerlessSpec

from module.config import (
    PINECONE_API_KEY, OPENAI_API_KEY, PINECONE_ENV, INDEX_NAME,
    LLM_MODEL, LLM_REASONING_EFFORT, EMBEDDING_MODEL, EMBEDDING_DIMENSION
)

logger = logging.getLogger(__name__)


class LangChainRAGSystem:
    def __init__(self):
        self.embeddings = None
        self.llm = None
        self.vectorstore = None
        self.qa_chain = None
        self.pinecone_client = None
        self.initialize_components()

    def initialize_components(self):
        """初始化 LangChain 組件"""
        try:
            # 檢查必要的環境變數
            if not PINECONE_API_KEY or not OPENAI_API_KEY:
                raise ValueError("請設置 PINECONE_API_KEY 和 OPENAI_API_KEY 環境變數")

            # 初始化嵌入模型（OpenAI）
            logger.info(f"初始化 OpenAI Embedding ({EMBEDDING_MODEL}, {EMBEDDING_DIMENSION} 維)...")
            self.embeddings = OpenAIEmbeddings(
                model=EMBEDDING_MODEL,
                dimensions=EMBEDDING_DIMENSION,
                api_key=OPENAI_API_KEY
            )
            logger.info("嵌入模型初始化成功")

            # 初始化 LLM
            logger.info(f"初始化 OpenAI LLM ({LLM_MODEL})...")
            llm_kwargs = {"model": LLM_MODEL, "api_key": OPENAI_API_KEY}
            if LLM_REASONING_EFFORT:
                # 推理模型不支援自訂 temperature，改用較低推理深度縮短回應時間
                llm_kwargs["reasoning_effort"] = LLM_REASONING_EFFORT
            else:
                llm_kwargs["temperature"] = 0.1
            self.llm = ChatOpenAI(**llm_kwargs)
            logger.info("LLM 初始化成功")

            # 初始化 Pinecone
            logger.info("初始化 Pinecone...")
            self.pinecone_client = Pinecone(api_key=PINECONE_API_KEY)

            # 檢查索引是否存在
            existing_indexes = [index_info.name for index_info in self.pinecone_client.list_indexes()]

            if INDEX_NAME not in existing_indexes:
                logger.info(f"創建 Pinecone 索引: {INDEX_NAME}")
                self.pinecone_client.create_index(
                    name=INDEX_NAME,
                    dimension=EMBEDDING_DIMENSION,
                    metric='cosine',
                    spec=ServerlessSpec(
                        cloud='aws',
                        region=PINECONE_ENV
                    )
                )
                time.sleep(10)

            # existing dimension check：索引維度必須與 Embedding 維度一致
            index_dim = self.pinecone_client.describe_index(INDEX_NAME).dimension
            if index_dim != EMBEDDING_DIMENSION:
                raise ValueError(
                    f"Pinecone 索引 {INDEX_NAME} 為 {index_dim} 維，與 Embedding {EMBEDDING_MODEL} 的 "
                    f"{EMBEDDING_DIMENSION} 維不符，請在 .env 的 PINECONE_INDEX_NAME 改用相符的索引"
                )

            # 初始化向量存儲
            logger.info("初始化向量存儲...")
            self.vectorstore = PineconeVectorStore(
                index_name=INDEX_NAME,
                embedding=self.embeddings,
                pinecone_api_key=PINECONE_API_KEY
            )
            logger.info("向量存儲初始化成功")

            # 創建自定義提示詞模板
            custom_prompt = PromptTemplate(
                template="""你是一個專業的AI助手。請根據以下提供的上下文資訊來回答用戶的問題。

                上下文資訊:
                {context}

                用戶問題: {question}

                請根據上述上下文資訊回答問題。如果上下文中沒有足夠的資訊來回答問題，請誠實地說明，並基於你的一般知識提供有幫助的回答。

                回答指引：
                1. 優先使用上下文中的資訊來回答問題
                2. 如果上下文包含相關資訊，請直接引用或概括相關內容
                3. 如果上下文資訊不足或不相關，請明確說明並提供一般性的幫助
                4. 使用繁體中文回答
                5. 結構清晰、邏輯分明
                6. 金管會裁罰案件的上下文開頭有【金管會裁罰案件】標題，標題（及「主旨」）中的罰鍰金額是該案的「罰鍰總額」；「理由及法令依據」段落中各項「核處○○萬元」是總額的「分項」，分項加總即為總額，切勿將總額與分項相加
                7. 同一標題的多段上下文屬於同一案件，請合併理解，不要當成不同案件；引用案件時註明發文日期

                回答:""",
                input_variables=["context", "question"]
            )

            # 初始化 RetrievalQA 鏈
            logger.info("初始化檢索問答鏈...")
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=self.vectorstore.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": 5}
                ),
                chain_type_kwargs={"prompt": custom_prompt},
                return_source_documents=True
            )
            logger.info("檢索問答鏈初始化成功")

        except Exception as e:
            logger.error(f"初始化組件時發生錯誤: {str(e)}")
            raise

    def add_documents(self, texts: List[str], metadatas: List[Dict] = None,
                      chunk_size: Optional[int] = None, chunk_overlap: Optional[int] = None) -> List[str]:
        """添加文檔到向量存儲"""
        try:
            documents = []
            for i, text in enumerate(texts):
                metadata = metadatas[i] if metadatas and i < len(metadatas) else {}
                documents.append(Document(page_content=text, metadata=metadata))

            # 智能分割策略
            if chunk_size is None or chunk_overlap is None:
                total_length = sum(len(doc.page_content) for doc in documents)
                if total_length < 2000:
                    chunk_size = chunk_size or 500
                    chunk_overlap = chunk_overlap or 50
                elif total_length < 10000:
                    chunk_size = chunk_size or 1000
                    chunk_overlap = chunk_overlap or 200
                else:
                    chunk_size = chunk_size or 1500
                    chunk_overlap = chunk_overlap or 300
                logger.info(f"自動選擇分割策略：chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")
            else:
                logger.info(f"使用自定義分割策略：chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""]
            )
            split_docs = text_splitter.split_documents(documents)

            doc_ids = self.vectorstore.add_documents(split_docs)
            logger.info(f"成功添加 {len(split_docs)} 個文檔塊到索引 {INDEX_NAME}")

            return doc_ids

        except Exception as e:
            logger.error(f"添加文檔時發生錯誤: {str(e)}")
            raise

    def process_file(self, file_path: str) -> str:
        """處理文件並提取文字內容"""
        try:
            file_extension = os.path.splitext(file_path)[1].lower()

            if file_extension == '.txt':
                with open(file_path, 'r', encoding='utf-8') as file:
                    content = file.read()
                logger.info(f"成功讀取 TXT 文件: {file_path}")
                return content

            elif file_extension == '.pdf':
                content = self._extract_pdf_content(file_path)
                logger.info(f"成功讀取 PDF 文件: {file_path}")
                return content

            else:
                raise ValueError(f"不支援的文件格式: {file_extension}")

        except Exception as e:
            logger.error(f"處理文件時發生錯誤: {str(e)}")
            raise

    def _extract_pdf_content(self, file_path: str) -> str:
        """從 PDF 文件提取文字內容"""
        content = ""

        try:
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_text = page.extract_text()
                    if page_text:
                        content += f"\n--- 第 {page_num + 1} 頁 ---\n"
                        content += page_text + "\n"

            if content.strip():
                return content
        except Exception as e:
            logger.warning(f"pdfplumber 提取失敗: {e}，嘗試使用 PyPDF2")

        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        content += f"\n--- 第 {page_num + 1} 頁 ---\n"
                        content += page_text + "\n"
            return content

        except Exception as e:
            raise ValueError(f"無法提取 PDF 內容: {e}")

    def get_chunking_strategy_recommendation(self, text: str) -> Dict[str, int]:
        """根據文本特徵推薦分割策略"""
        length = len(text)

        if length < 2000:
            return {"chunk_size": 500, "chunk_overlap": 50}
        elif length < 10000:
            return {"chunk_size": 1000, "chunk_overlap": 200}
        elif length < 50000:
            return {"chunk_size": 1500, "chunk_overlap": 300}
        else:
            return {"chunk_size": 2000, "chunk_overlap": 400}

    def query(self, question: str) -> Dict[str, Any]:
        """處理查詢"""
        try:
            logger.info(f"處理查詢: {question}")
            result = self.qa_chain.invoke({"query": question})

            response = {
                'success': True,
                'query': question,
                'answer': result['result'],
                'source_documents': []
            }

            if 'source_documents' in result:
                for doc in result['source_documents']:
                    response['source_documents'].append({
                        'content': doc.page_content,
                        'metadata': doc.metadata
                    })

            logger.info("查詢處理成功")
            return response

        except Exception as e:
            logger.error(f"處理查詢時發生錯誤: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'traceback': traceback.format_exc()
            }

    def search_documents(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """搜索相似文檔"""
        try:
            t0 = time.perf_counter()
            query_vector = self.embeddings.embed_query(query)
            t1 = time.perf_counter()
            docs = self.vectorstore.similarity_search_by_vector_with_score(query_vector, k=k)
            t2 = time.perf_counter()
            logger.info(
                f"[計時] Embedding: {t1 - t0:.2f}s, Pinecone 查詢: {t2 - t1:.2f}s "
                f"(查詢長度 {len(query)} 字, k={k})"
            )

            results = []
            for doc, score in docs:
                results.append({
                    'content': doc.page_content,
                    'metadata': doc.metadata,
                    'score': float(score)
                })

            return results

        except Exception as e:
            logger.error(f"搜索文檔時發生錯誤: {str(e)}")
            return []

    def get_index_stats(self) -> Dict[str, Any]:
        """獲取索引統計資訊"""
        try:
            index = self.pinecone_client.Index(INDEX_NAME)
            stats = index.describe_index_stats()
            return {
                'total_vector_count': stats.total_vector_count,
                'dimension': stats.dimension
            }
        except Exception as e:
            logger.error(f"獲取索引統計時發生錯誤: {str(e)}")
            return {}


# 初始化全域 RAG 系統單例
logger.info("正在初始化 RAG 系統...")
try:
    rag_system = LangChainRAGSystem()
    logger.info("RAG 系統初始化成功")
except Exception as e:
    logger.error(f"RAG 系統初始化失敗: {str(e)}")
    rag_system = None
