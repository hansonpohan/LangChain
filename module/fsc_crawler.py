"""
金管會「裁罰案件」爬蟲 + 向量化入庫

來源：https://www.fsc.gov.tw/ch/home.jsp?id=131&parentpath=0,2&mcustomize=multimessages_list.jsp

流程：
  1. 逐頁抓取列表（每頁 50 筆），取得每筆案件的 dataserno / 日期 / 資料來源 / 標題
  2. 抓取每筆案件內文（div.page-edit 的裁處書全文），快取到 data/fsc_penalties.jsonl
  3. 以 RecursiveCharacterTextSplitter 切塊，每塊前面加上案件標頭，寫入 Pinecone
     向量 ID 固定為 fsc-penalty-{dataserno}-{序號}，重跑不會產生重複資料
  4. 已入庫的案件記錄在 data/fsc_penalties_ingested.json，下次只處理新案件

用法（於專案根目錄執行）：
  python -m module.fsc_crawler                 # 抓取全部並入庫（增量）
  python -m module.fsc_crawler --dry-run       # 只抓取、切塊並顯示統計，不寫入 Pinecone
  python -m module.fsc_crawler --max-pages 1   # 只抓第 1 頁（最新 50 筆）
  python -m module.fsc_crawler --force         # 忽略已入庫記錄，全部重新寫入
"""
import argparse
import html
import json
import logging
import os
import re
import time
from collections import deque
from typing import Dict, List

import requests
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

BASE_URL = "https://www.fsc.gov.tw/ch/"
LIST_URL = BASE_URL + "home.jsp?id=131&parentpath=0%2C2&mcustomize=multimessages_list.jsp"
VIEW_URL = BASE_URL + "home.jsp?id=131&parentpath=0,2&mcustomize=multimessages_view.jsp&dataserno={sn}&dtable=Penalty"

DATA_DIR = "data"
CACHE_FILE = os.path.join(DATA_DIR, "fsc_penalties.jsonl")
INGESTED_FILE = os.path.join(DATA_DIR, "fsc_penalties_ingested.json")
LOCK_FILE = os.path.join(DATA_DIR, "fsc_crawler.lock")

PAGE_SIZE = 50
REQUEST_DELAY = 0.5      # 每次請求間隔（秒），避免對政府網站造成負擔
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
# OpenAI Embedding 速率上限依帳戶等級而定（Tier 1 為每分鐘 1,000,000 tokens）
BATCH_CHARS = 40000      # 每批送出的字數上限
TOKENS_PER_MIN = 500000  # 每分鐘送出的估計 tokens 上限（留安全餘裕），可用 --tpm 調整

ROW_RE = re.compile(
    r'<span class="date" role="cell">\s*([^<]*?)\s*</span>\s*'
    r'<span class="unit" role="cell">\s*([^<]*?)\s*</span>\s*'
    r'<span class="title" role="cell">.*?'
    r'<a href="[^"]*dataserno=(\d+)&(?:amp;)?dtable=Penalty"\s+title="([^"]*)"',
    re.S,
)
LAST_PAGE_RE = re.compile(r'javascript:list\((\d+)\)" title="最末頁"')
# 舊案件內文含巢狀 <div>，因此抓到「相關連結」註解為止
BODY_RE = re.compile(r'<div class="page-edit">(.*?)<!-- 相關連結 -->', re.S)

session = requests.Session()
session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; RAG-ingest/1.0)"})


def _get(url: str, retries: int = 3) -> str:
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, timeout=30)
            resp.raise_for_status()
            resp.encoding = "utf-8"
            time.sleep(REQUEST_DELAY)
            return resp.text
        except requests.RequestException as e:
            if attempt == retries:
                raise
            logger.warning(f"請求失敗（第 {attempt} 次）：{e}，稍後重試")
            time.sleep(2 * attempt)


def html_to_text(fragment: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", fragment, flags=re.I)
    text = re.sub(r"</(p|div|li|tr)>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text).replace("\xa0", " ")
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def fetch_case_list(max_pages: int = 0) -> List[Dict]:
    """抓取列表頁，回傳 [{dataserno, date, unit, title}]"""
    cases, seen = [], set()
    page, last_page = 1, None
    while True:
        h = _get(f"{LIST_URL}&page={page}&pagesize={PAGE_SIZE}")
        if last_page is None:
            m = LAST_PAGE_RE.search(h)
            last_page = int(m.group(1)) if m else 1
            logger.info(f"列表共 {last_page} 頁（每頁 {PAGE_SIZE} 筆）")
        rows = ROW_RE.findall(h)
        new = 0
        for date, unit, sn, title in rows:
            if sn in seen:
                continue
            seen.add(sn)
            new += 1
            cases.append({"dataserno": sn, "date": date, "unit": html.unescape(unit),
                          "title": html.unescape(title)})
        logger.info(f"第 {page}/{last_page} 頁：{len(rows)} 筆")
        if new == 0 or page >= last_page or (max_pages and page >= max_pages):
            break
        page += 1
    return cases


def fetch_case_body(sn: str) -> str:
    h = _get(VIEW_URL.format(sn=sn))
    m = BODY_RE.search(h)
    return html_to_text(m.group(1)) if m else ""


def load_cache() -> Dict[str, Dict]:
    cache = {}
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    cache[rec["dataserno"]] = rec
    return cache


def append_cache(rec: Dict):
    with open(CACHE_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_ingested() -> set:
    if os.path.exists(INGESTED_FILE):
        with open(INGESTED_FILE, encoding="utf-8") as f:
            return set(json.load(f))
    return set()


def save_ingested(ingested: set):
    with open(INGESTED_FILE, "w", encoding="utf-8") as f:
        json.dump(sorted(ingested), f, ensure_ascii=False, indent=0)


def split_case(rec: Dict, splitter: RecursiveCharacterTextSplitter):
    """切塊並在每塊前加上案件標頭，回傳 (documents, ids)"""
    header = f"【金管會裁罰案件】{rec['title']}\n發文日期：{rec['date']}　資料來源：{rec['unit']}\n"
    chunks = splitter.split_text(rec["content"])
    docs, ids = [], []
    for i, chunk in enumerate(chunks):
        docs.append(Document(
            page_content=header + chunk,
            metadata={
                "source": VIEW_URL.format(sn=rec["dataserno"]),
                "doc_id": f"fsc-penalty-{rec['dataserno']}",
                "category": "金管會裁罰案件",
                "title": rec["title"],
                "date": rec["date"],
                "unit": rec["unit"],
                "dataserno": rec["dataserno"],
                "content_type": "web",
                "chunk_index": i,
                "chunk_count": len(chunks),
                "chunk_size": CHUNK_SIZE,
                "chunk_overlap": CHUNK_OVERLAP,
            },
        ))
        ids.append(f"fsc-penalty-{rec['dataserno']}-{i}")
    return docs, ids


class DailyQuotaExceeded(Exception):
    """Embedding API 每日請求額度已用完"""


def add_with_retry(vectorstore, docs, ids, retries: int = 5):
    for attempt in range(1, retries + 1):
        try:
            return vectorstore.add_documents(docs, ids=ids)
        except Exception as e:
            msg = str(e)
            if "PerDay" in msg:
                # 每日額度用完，重試無用；已入庫的案件已記錄，下次執行會從這裡接續
                raise DailyQuotaExceeded(msg) from e
            if attempt == retries:
                raise
            wait = 65 if ("429" in msg or "quota" in msg.lower() or "RESOURCE_EXHAUSTED" in msg) else 5 * attempt
            logger.warning(f"寫入失敗（第 {attempt} 次）：{msg[:200]}，{wait} 秒後重試")
            time.sleep(wait)


def delete_stale_chunks(index, sn: str, keep_ids: set) -> int:
    """刪除某案件在 Pinecone 中、不屬於本次新切塊的舊向量（例如內文變短後多出來的切塊）"""
    prefix = f"fsc-penalty-{sn}-"
    existing = [i for page in index.list(prefix=prefix) for i in page]
    stale = [i for i in existing if i not in keep_ids]
    for start in range(0, len(stale), 1000):
        index.delete(ids=stale[start:start + 1000])
    return len(stale)


def acquire_lock():
    """防止同時執行多個實例（例如排程與手動執行重疊）。程序結束時系統自動釋放鎖。"""
    f = open(LOCK_FILE, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def main():
    parser = argparse.ArgumentParser(description="金管會裁罰案件爬蟲並寫入向量資料庫")
    parser.add_argument("--max-pages", type=int, default=0, help="最多抓幾頁列表（0 = 全部）")
    parser.add_argument("--dry-run", action="store_true", help="只抓取與切塊，不寫入 Pinecone")
    parser.add_argument("--tpm", type=int, default=TOKENS_PER_MIN, help="每分鐘 Embedding tokens 上限（付費方案可調高）")
    parser.add_argument("--force", action="store_true", help="忽略已入庫記錄，全部重新寫入")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.makedirs(DATA_DIR, exist_ok=True)

    lock = None
    if not args.dry_run:
        lock = acquire_lock()
        if lock is None:
            logger.warning("已有另一個 fsc_crawler 正在執行，本次略過以避免重複寫入")
            return

    # 1. 列表
    cases = fetch_case_list(args.max_pages)
    logger.info(f"列表共取得 {len(cases)} 筆案件")

    # 2. 內文（有快取就不重抓）
    cache = load_cache()
    for idx, c in enumerate(cases, 1):
        if c["dataserno"] in cache:
            continue
        body = fetch_case_body(c["dataserno"])
        if not body:
            logger.warning(f"案件 {c['dataserno']} 沒有內文，略過")
            continue
        rec = {**c, "content": body}
        cache[c["dataserno"]] = rec
        append_cache(rec)
        if idx % 20 == 0:
            logger.info(f"已抓取內文 {idx}/{len(cases)}")

    # 3. 切塊
    ingested = set() if args.force else load_ingested()
    todo = [cache[c["dataserno"]] for c in cases
            if c["dataserno"] in cache and c["dataserno"] not in ingested]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "；", "！", "？", ".", "!", "?", " ", ""],
    )
    total_chunks = sum(len(split_case(r, splitter)[0]) for r in todo)
    logger.info(f"待入庫案件 {len(todo)} 筆（已入庫略過 {len(ingested)} 筆），共 {total_chunks} 個切塊")

    if args.dry_run:
        if todo:
            docs, ids = split_case(todo[0], splitter)
            logger.info(f"[dry-run] 範例切塊 {ids[0]}：\n{docs[0].page_content[:400]}")
        return

    # 4. 寫入 Pinecone（沿用專案的 Embedding 與索引設定）
    from module.config import INDEX_NAME
    from module.rag_system import rag_system
    if rag_system is None:
        raise SystemExit("RAG 系統初始化失敗，請檢查 .env 中的 API 金鑰")
    vectorstore = rag_system.vectorstore
    index = rag_system.pinecone_client.Index(INDEX_NAME)

    batch_docs, batch_ids, batch_sns = [], [], []
    sent = deque()  # (時間, 估計 tokens)，用於每分鐘速率限制
    written = 0

    def est_tokens(docs) -> int:
        return int(sum(len(d.page_content) for d in docs) * 1.1)

    def throttle(tokens: int):
        while True:
            now = time.time()
            while sent and now - sent[0][0] > 60:
                sent.popleft()
            used = sum(t for _, t in sent)
            if not sent or used + tokens <= args.tpm:
                return
            time.sleep(max(1.0, 60 - (now - sent[0][0]) + 0.5))

    def flush():
        nonlocal written
        if not batch_docs:
            return
        tokens = est_tokens(batch_docs)
        throttle(tokens)
        add_with_retry(vectorstore, batch_docs, batch_ids)
        sent.append((time.time(), tokens))
        # 寫入成功後才清除舊切塊，避免案件在過程中暫時查不到
        new_ids = set(batch_ids)
        for sn in batch_sns:
            removed = delete_stale_chunks(index, sn, new_ids)
            if removed:
                logger.info(f"案件 {sn}：已刪除 {removed} 個舊切塊")
        written += len(batch_docs)
        ingested.update(batch_sns)
        save_ingested(ingested)
        logger.info(f"已寫入 {written}/{total_chunks} 個切塊")
        batch_docs.clear(); batch_ids.clear(); batch_sns.clear()

    def write_all():
        for rec in todo:
            docs, ids = split_case(rec, splitter)
            # 加入此案件會超過單批字數上限時，先送出目前批次（同一案件不拆批）
            if batch_docs and sum(len(d.page_content) for d in batch_docs + docs) > BATCH_CHARS:
                flush()
            batch_docs.extend(docs); batch_ids.extend(ids); batch_sns.append(rec["dataserno"])
        flush()

    try:
        write_all()
    except DailyQuotaExceeded:
        remaining = len([r for r in todo if r["dataserno"] not in ingested])
        logger.warning(f"Embedding API 每日額度已用完，本次寫入 {written} 個切塊；"
                       f"剩餘 {remaining} 筆案件將在下次執行時接續")
        return

    logger.info(f"完成：寫入 {written} 個切塊，索引統計 {rag_system.get_index_stats()}")

if __name__ == "__main__":
    main()
