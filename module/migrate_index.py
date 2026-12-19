"""
將舊 Pinecone 索引的資料搬到目前設定的索引，並以目前的 Embedding 模型重新向量化。

用途：更換 Embedding 模型（例如 Gemini → OpenAI）後，舊向量無法沿用，
但每個向量的原文存在 metadata 的 "text" 欄位，因此可以直接取出原文重新 Embedding，
保留原本的向量 ID 與 metadata，不需重新上傳文件。舊索引不會被修改或刪除。

用法（於專案根目錄執行）：
  python -m module.migrate_index --source langchain-rag-demo
"""
import argparse
import logging

from module.config import INDEX_NAME, PINECONE_API_KEY

logger = logging.getLogger(__name__)

FETCH_BATCH = 100
WRITE_BATCH = 100


def main():
    parser = argparse.ArgumentParser(description="以目前的 Embedding 模型重建 Pinecone 索引資料")
    parser.add_argument("--source", required=True, help="舊索引名稱（只讀取）")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.source == INDEX_NAME:
        raise SystemExit("來源索引與目前設定的索引相同，請先在 .env 修改 PINECONE_INDEX_NAME")

    from pinecone import Pinecone
    from module.rag_system import rag_system  # 會依設定建立目標索引
    if rag_system is None:
        raise SystemExit("RAG 系統初始化失敗，請檢查 .env 設定")

    source = Pinecone(api_key=PINECONE_API_KEY).Index(args.source)
    ids = [i for page in source.list() for i in page]
    logger.info(f"來源索引 {args.source} 共 {len(ids)} 個向量，目標索引 {INDEX_NAME}")

    records = []
    for start in range(0, len(ids), FETCH_BATCH):
        fetched = source.fetch(ids=ids[start:start + FETCH_BATCH]).vectors
        for vid, vec in fetched.items():
            meta = dict(vec.metadata or {})
            text = meta.pop("text", None)
            if not text:
                logger.warning(f"向量 {vid} 沒有原文（metadata.text），略過")
                continue
            records.append((vid, text, meta))

    written = 0
    for start in range(0, len(records), WRITE_BATCH):
        batch = records[start:start + WRITE_BATCH]
        rag_system.vectorstore.add_texts(
            texts=[t for _, t, _ in batch],
            metadatas=[m for _, _, m in batch],
            ids=[i for i, _, _ in batch],
        )
        written += len(batch)
        logger.info(f"已寫入 {written}/{len(records)}")

    logger.info(f"完成：搬移 {written} 個向量，目標索引統計 {rag_system.get_index_stats()}")


if __name__ == "__main__":
    main()
