# 台灣金融行銷文宣法遵審查系統

基於 LangChain RAG 架構的智能法遵審查工具，專為台灣金融業行銷文宣合規性檢核設計。系統將金管會、投信投顧公會相關法規建立為向量知識庫，並透過 AI 自動識別文宣中的違規用語，提供具體的修改建議。

## 核心功能

| 功能                  | 說明                                                       |
| --------------------- | ---------------------------------------------------------- |
| 🔍 **行銷文宣掃描**   | 自動偵測保證獲利、零風險等違規用語，回傳風險等級與修改建議 |
| 📄 **文件文字提取**   | 上傳 PDF/TXT 行銷文件，提取文字並立即比對法規資料庫        |
| 📚 **法規知識庫管理** | 將法規文件向量化存入 Pinecone，支援持續擴充法規內容        |
| 💬 **法規問答**       | 基於知識庫的 RAG 問答，快速查詢特定法規條文說明            |
| 🔎 **法規語意搜尋**   | 輸入文宣關鍵字，搜尋最相關的法規依據與案例                 |
| 📊 **系統監控**       | 即時查看向量資料庫狀態與各組件健康狀況                     |

## 違規偵測範圍

系統依據台灣金管會及投信投顧公會規範，偵測以下常見違規態樣：

- **保證性用語**：保證獲利、保本、保息、穩賺不賠、保證年化 X%
- **絕對化誤導用語**：零風險、絕對安全、百分之百賺錢、必然獲利
- **績效誇大**：不當誇大歷史績效、暗示未來報酬與過去表現掛鉤
- **風險揭露不足**：刻意淡化潛在損失、未揭露投資風險

## 技術架構

```
行銷文宣輸入
     │
     ▼
┌─────────────────────────────────────────┐
│           Flask API (routes.py)          │
│  /scan  /extract-text  /upload  /query  │
└────────────────┬────────────────────────┘
                 │
     ┌───────────┴───────────┐
     ▼                       ▼
┌─────────────┐       ┌─────────────────┐
│  Pinecone   │◄──────│ LangChainRAG    │
│ 向量資料庫  │       │ System          │
│ (法規知識庫)│       │ (rag_system.py) │
└─────────────┘       └────────┬────────┘
                               │
                        ┌──────▼──────┐
                        │ OpenAI      │
                        │ LLM         │
                        │ + Embedding │
                        └─────────────┘
```

### 技術棧

| 層級       | 技術                        | 用途                 |
| ---------- | --------------------------- | -------------------- |
| Web 框架   | Flask + Blueprint           | API 服務與路由管理   |
| RAG 框架   | LangChain                   | 檢索增強生成核心     |
| 向量資料庫 | Pinecone (1536 維)          | 法規知識庫儲存與檢索 |
| 嵌入模型   | OpenAI text-embedding-3-small | 文本向量化 (1536 維) |
| 語言模型   | OpenAI（預設 gpt-5.4-mini） | 違規分析與建議生成   |
| 資料爬蟲   | requests                    | 金管會裁罰案件自動匯入 |
| PDF 解析   | pdfplumber + PyPDF2         | 文件文字提取         |
| 前端       | HTML5 / CSS3 / JavaScript   | 操作介面             |

## 系統要求

- **Python**: 3.11.9 或以上
- **作業系統**: Windows 10/11、macOS、Linux
- **記憶體**: 建議 4GB 以上
- **網路**: 需連接 Google AI 及 Pinecone 雲端服務

## 安裝步驟

### 1. 確認 Python 版本

```bash
python --version
# 應顯示: Python 3.11.x
```

### 2. 取得專案

```bash
git clone <repository-url>
cd LangChain
```

### 3. 建立虛擬環境

```bash
# Windows
python -m venv langchainenv
langchainenv\Scripts\activate

# macOS / Linux
python -m venv langchainenv
source langchainenv/bin/activate
```

### 4. 安裝依賴套件

```bash
pip install -r documents/requirements.txt
```

### 5. 設定環境變數

建立 `.env` 文件：

```env
PINECONE_API_KEY=您的Pinecone_API金鑰
PINECONE_ENV=us-east-1
PINECONE_INDEX_NAME=langchain-rag-openai
OPENAI_API_KEY=您的OpenAI_API金鑰
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIMENSION=1536
LLM_MODEL=gpt-5.4-mini
LLM_REASONING_EFFORT=low
```

### 6. 啟動應用

```bash
python app.py
```

### 7. 開啟介面

瀏覽器開啟：`http://localhost:5001`

---

## 使用流程

### 第一步：建立法規知識庫

將 `regulations/` 資料夾中的法規文件上傳至 Pinecone 向量資料庫：

1. 切換到「文檔上傳」標籤
2. 選擇「文件上傳」
3. 依序上傳 `regulations/` 內的所有 `.txt` 檔案
4. 建議設定 `source` 為文件名稱，方便後續追蹤引用來源

**已提供的法規文件：**

| 檔案名稱                            | 說明                 |
| ----------------------------------- | -------------------- |
| `taiwan_fund_regulations_01.txt`    | 台灣基金相關法規條文 |
| `marketing_violations_redlines.txt` | 行銷文宣違規紅線清單 |
| `investment_risk_disclosure.txt`    | 投資風險揭露規範     |
| `sample_case_illegal_marketing.txt` | 違規行銷文宣案例     |
| `sample_case_legal_marketing.txt`   | 合規行銷文宣範例     |

**自動匯入金管會裁罰案件：**

`module/fsc_crawler.py` 會抓取[金管會裁罰案件](https://www.fsc.gov.tw/ch/home.jsp?id=131&parentpath=0,2&mcustomize=multimessages_list.jsp)的全部裁處書，切塊後寫入同一個 Pinecone 索引（於專案根目錄執行）：

```bash
python -m module.fsc_crawler --dry-run   # 只抓取與切塊，不寫入
python -m module.fsc_crawler             # 寫入 Pinecone（增量，只處理新案件）
python -m module.fsc_crawler --force     # 全部重新寫入
```

- 每塊 1000 字、重疊 200 字，每塊開頭附上案件標題、發文日期與資料來源，metadata 含 `category=金管會裁罰案件`、`date`、`unit`、`source`（原文網址）
- 向量 ID 固定為 `fsc-penalty-{dataserno}-{序號}`，重跑不會重複；每個案件寫入成功後，會刪除該案件不在本次切塊中的舊向量（例如 `--force` 重寫時內文變短）
- 抓到的原文快取在 `data/fsc_penalties.jsonl`，已入庫清單在 `data/fsc_penalties_ingested.json`
- 以檔案鎖（`data/fsc_crawler.lock`）防止多個實例同時寫入
- 每日自動更新：Windows 工作排程器的 `FSC_Penalty_Sync` 工作每天 08:00 執行 `fsc_sync.bat`，日誌寫入 `data/fsc_crawler.log`（若當時關機，開機後會補跑）

### 第二步：掃描行銷文宣

**方式一：直接貼入文字**

1. 切換到「合規掃描」標籤
2. 將待審查的行銷文宣貼入文字框
3. 點擊「掃描文宣」
4. 查看風險等級、違規用語清單與修改建議

**方式二：上傳文件**

1. 切換到「文件提取」標籤
2. 上傳 PDF 或 TXT 格式的行銷文件
3. 系統自動提取文字並比對法規資料庫
4. 查看比對結果後，可複製文字至掃描功能進行完整審查

### 第三步：查閱法規依據

- 使用「法規問答」功能，以自然語言詢問特定法規條文
- 使用「語意搜尋」功能，輸入文宣段落找出最相關的法規依據

---

## API 文件

### GET /health

健康檢查，返回系統各組件狀態。

**回應範例：**

```json
{
  "status": "healthy",
  "components": {
    "embedding_model": "text-embedding-3-small",
    "vector_store": "Pinecone",
    "llm": "gpt-5.4-mini",
    "qa_chain": "RetrievalQA"
  },
  "pinecone_stats": {
    "total_vector_count": 1137,
    "dimension": 1536
  }
}
```

---

### POST /scan

**核心功能**：掃描行銷文宣合規性。系統從 Pinecone 檢索相關法規後，交由 LLM 分析並回傳結構化審查結果。

**請求格式：**

```json
{
  "text": "待審查的行銷文宣內容",
  "k": 4
}
```

| 欄位   | 類型    | 必填 | 說明                 |
| ------ | ------- | ---- | -------------------- |
| `text` | string  | ✓    | 行銷文宣全文         |
| `k`    | integer | ✗    | 參考法規筆數，預設 4 |

**回應格式：**

```json
{
  "success": true,
  "risk_level": "high",
  "violations": [
    {
      "phrase": "保證年化報酬 10%",
      "reason": "違反禁止保證獲利規定，屬明確承諾具體報酬率",
      "suggestion": "建議修改為「過去一年平均年化報酬約 10%，惟過去績效不代表未來獲利保證」"
    }
  ],
  "overall_suggestion": "文宣中多處出現保證性用語，建議全面改以客觀陳述方式呈現，並加註風險警語。",
  "referenced_laws_count": 3,
  "referenced_laws": [
    {
      "filename": "marketing_violations_redlines.txt",
      "score": 0.9231,
      "content_preview": "禁止使用保證、確保、零風險等..."
    }
  ]
}
```

**`risk_level` 說明：**

| 等級     | 說明                                     |
| -------- | ---------------------------------------- |
| `high`   | 出現明確保證獲利、保本、零風險等嚴重違規 |
| `medium` | 出現誇大、暗示性或易引人誤解的用語       |
| `low`    | 無明顯違規，提供一般性法遵提醒           |

---

### POST /extract-text

從上傳的 PDF/TXT 文件提取文字，並立即與 Pinecone 法規資料庫進行向量比對。

**請求格式（Multipart Form）：**

| 欄位   | 類型    | 必填 | 說明                 |
| ------ | ------- | ---- | -------------------- |
| `file` | file    | ✓    | PDF 或 TXT 文件      |
| `k`    | integer | ✗    | 比對法規筆數，預設 5 |

**回應格式：**

```json
{
  "success": true,
  "filename": "marketing_brochure.pdf",
  "text": "提取出的文宣純文字...",
  "content_length": 1250,
  "referenced_laws_count": 5,
  "referenced_laws": [
    {
      "filename": "taiwan_fund_regulations_01.txt",
      "score": 0.8812,
      "content": "相關法規條文內容..."
    }
  ]
}
```

---

### POST /upload

將法規文件或文字內容上傳至 Pinecone 向量資料庫。

#### 文字上傳

```json
{
  "id": "law-001",
  "text": "法規條文內容...",
  "source": "taiwan_fund_regulations_01.txt",
  "chunk_size": 1000,
  "chunk_overlap": 200
}
```

#### 文件上傳（Multipart Form）

| 欄位            | 說明                           |
| --------------- | ------------------------------ |
| `file`          | PDF 或 TXT 文件                |
| `doc_id`        | 文件唯一識別碼                 |
| `source`        | 來源描述（建議填入法規名稱）   |
| `chunk_size`    | 分割大小（可選，系統自動推薦） |
| `chunk_overlap` | 重疊大小（可選）               |

---

### POST /query

以自然語言查詢法規知識庫，獲得 RAG 增強的詳細解答。

```json
{ "query": "基金廣告中可以使用哪些績效表達方式？" }
```

---

### POST /search

語意搜尋法規知識庫，找出與輸入內容最相關的法規片段。

```json
{
  "query": "保證獲利 年化報酬",
  "k": 5
}
```

---

### POST /chunking-strategy

根據文本長度取得建議的分割參數。

```json
{ "text": "要分析的文本..." }
```

---

## 配置說明

### 環境變數

| 變數名                | 說明                   | 預設值               | 必需 |
| --------------------- | ---------------------- | -------------------- | ---- |
| `PINECONE_API_KEY`    | Pinecone API 金鑰      | -                    | ✓    |
| `OPENAI_API_KEY`      | OpenAI API 金鑰（Embedding 與 LLM） | -       | ✓    |
| `PINECONE_ENV`        | Pinecone 區域          | `us-east-1`          | ✗    |
| `PINECONE_INDEX_NAME` | 向量索引名稱           | `langchain-rag-openai` | ✗  |
| `EMBEDDING_MODEL`     | OpenAI Embedding 模型  | `text-embedding-3-small` | ✗ |
| `EMBEDDING_DIMENSION` | Embedding 維度（須與索引維度一致） | `1536`   | ✗    |
| `LLM_MODEL`           | OpenAI 模型名稱        | `gpt-5.4-mini`       | ✗    |
| `LLM_REASONING_EFFORT`| 推理深度（非推理模型請留空） | `low`          | ✗    |

> 更換 Embedding 模型或維度時，舊向量無法沿用：請在 `.env` 改用新的 `PINECONE_INDEX_NAME`，再執行 `python -m module.migrate_index --source <舊索引>`，以新模型重新向量化舊索引中的所有資料（保留原 ID 與 metadata，舊索引不會被修改）。

### 文檔分割策略

| 文本長度    | Chunk Size | Chunk Overlap | 適用情境     |
| ----------- | ---------- | ------------- | ------------ |
| < 2,000 字  | 500        | 50            | 短篇文宣     |
| < 10,000 字 | 1,000      | 200           | 一般法規條文 |
| < 50,000 字 | 1,500      | 300           | 長篇法規文件 |
| ≥ 50,000 字 | 2,000      | 400           | 完整法規手冊 |

### Flask 配置

- **Port**: 5001
- **最大文件大小**: 16MB
- **支援格式**: PDF、TXT
- **上傳暫存**: `uploads/`（處理完成後自動刪除）

---

## 項目結構

```
LangChain-local/
├── app.py                  # Flask 入口點（初始化、Blueprint 註冊）
├── module/
│   ├── config.py           # 環境變數與常數集中管理
│   ├── rag_system.py       # LangChainRAGSystem 核心類別與單例
│   ├── routes.py           # Flask Blueprint（所有 API 路由）
│   ├── fsc_crawler.py      # 金管會裁罰案件爬蟲 + 向量化入庫
│   └── migrate_index.py    # 更換 Embedding 模型時的索引搬移工具
├── fsc_sync.bat            # 每日排程執行的裁罰案件同步腳本
├── frontend.html           # Web 操作介面
├── documents/              # 參考文件（含 requirements.txt）
├── data/                   # 爬蟲快取與日誌（自動建立，不納入 git）
├── README.md               # 本說明文件
├── .env                    # API 金鑰配置（需自行建立）
├── regulations/            # 內建法規文件資料夾
│   ├── taiwan_fund_regulations_01.txt
│   ├── marketing_violations_redlines.txt
│   ├── investment_risk_disclosure.txt
│   ├── sample_case_illegal_marketing.txt
│   └── sample_case_legal_marketing.txt
├── uploads/                # 文件上傳暫存（自動建立）
├── langchainenv/           # Python 虛擬環境
└── __pycache__/            # Python 編譯快取
```

---

## 核心模組說明

### `config.py`

集中管理所有環境變數與常數，修改部署設定只需編輯此檔案。

### `rag_system.py`

`LangChainRAGSystem` 類別，包含：

| 方法                                     | 說明                                                   |
| ---------------------------------------- | ------------------------------------------------------ |
| `initialize_components()`                | 初始化 OpenAI Embedding、LLM、Pinecone、RetrievalQA 鏈（檢索 k=5） |
| `add_documents()`                        | 將文件向量化並存入 Pinecone（含智能分割策略）          |
| `process_file()`                         | 提取 PDF/TXT 文字內容                                  |
| `query()`                                | 執行 RAG 問答查詢                                      |
| `search_documents()`                     | 向量相似度搜尋                                         |
| `get_chunking_strategy_recommendation()` | 根據文本長度推薦最佳分割參數                           |

### `routes.py`

Flask Blueprint，包含所有 API 端點：

| 端點                 | 方法 | 功能                           |
| -------------------- | ---- | ------------------------------ |
| `/scan`              | POST | 行銷文宣合規性掃描（核心功能） |
| `/extract-text`      | POST | 文件文字提取與法規比對         |
| `/upload`            | POST | 文件/文字上傳至知識庫          |
| `/query`             | POST | RAG 法規問答                   |
| `/search`            | POST | 法規語意搜尋                   |
| `/chunking-strategy` | POST | 分割策略建議                   |
| `/health`            | GET  | 系統健康檢查                   |

### `app.py`

精簡入口點，負責建立 Flask app、設定上傳資料夾、註冊 Blueprint 並啟動伺服器。

---

## 故障排除

### 套件安裝問題

```bash
pip install --upgrade pip
pip cache purge
pip install -r documents/requirements.txt --no-cache-dir
```

### API 金鑰問題

- 確認 `.env` 文件格式正確且位於專案根目錄
- Pinecone 金鑰格式：`xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`
- OpenAI 金鑰格式：`sk-...`
- 若啟動時出現「索引維度與 Embedding 維度不符」，代表 `PINECONE_INDEX_NAME` 指向了用其他模型建立的索引

### Pinecone 連線問題

- 確認網路可連接 Pinecone 服務：https://status.pinecone.io/
- 首次啟動會自動建立索引（需約 10 秒）

### PDF 解析問題

- 確認 PDF 未設定密碼保護
- 純圖片掃描的 PDF 無法提取文字（需 OCR）
- 系統會自動從 pdfplumber 降級至 PyPDF2

### 端口佔用

```bash
netstat -ano | findstr :5001
taskkill /F /PID <PID>
```

### 掃描結果 JSON 解析失敗

系統已內建多層防呆機制自動修正 LLM 輸出格式。若仍失敗，`debug_raw_response` 欄位會回傳原始輸出供除錯。

---

## 開發指南

### 新增法規文件

1. 將新法規文件放入 `regulations/` 資料夾
2. 透過 `/upload` API 或前端介面上傳至 Pinecone

### 新增 API 端點

1. 在 `routes.py` 的 Blueprint 中新增路由函數
2. 如需新 RAG 功能，在 `rag_system.py` 的 `LangChainRAGSystem` 類中新增方法
3. 在 `frontend.html` 新增對應介面

### 新增支援的文件格式

在 `rag_system.py` 的 `process_file()` 方法中新增處理邏輯，並在 `config.py` 的 `ALLOWED_EXTENSIONS` 中新增副檔名。

---

## 版本歷史

### v1.2.0（當前版本）

- ✅ 新增金管會裁罰案件自動匯入 `module/fsc_crawler.py`（約 500 筆裁處書，增量更新、固定向量 ID 不重複寫入、自動清除舊切塊）
- ✅ Windows 工作排程器每日 08:00 自動同步（`fsc_sync.bat`）
- ✅ 嵌入模型改為 OpenAI text-embedding-3-small (1536 維)，解除 Gemini 免費層級每日 1,000 次上限
- ✅ 新增索引搬移工具 `module/migrate_index.py`
- ✅ 問答提示詞區分裁罰「總額」與「分項」金額，檢索切塊數 3 → 5

### v1.1.0

- ✅ 模組化重構：`config.py`、`rag_system.py`、`routes.py`、`app.py`
- ✅ 嵌入模型升級至 Google Gemini Embedding (3072 維)（v1.2.0 已改為 OpenAI）
- ✅ 新增行銷文宣合規掃描 `/scan`（含 RAG 法規檢索 + 結構化風險回報）
- ✅ 新增文件提取與法規比對 `/extract-text`
- ✅ 新增多層 JSON 防呆清理機制
- ✅ Flask Blueprint 架構

### v1.0.0

- ✅ 基礎 LangChain RAG 系統
- ✅ PDF / TXT 文件上傳與問答
- ✅ Pinecone 向量資料庫整合
- ✅ Web 前端介面

### 規劃中

- 🔄 批量文宣掃描
- 🔄 審查歷史記錄與匯出
- 🔄 更多法規文件支援（公會函令）
- 🔄 DOCX 文件格式支援

---

## 致謝

- [LangChain](https://github.com/langchain-ai/langchain) — RAG 框架
- [Pinecone](https://www.pinecone.io/) — 向量資料庫
- [Google Generative AI](https://ai.google.dev/) — LLM 與嵌入模型
- [Flask](https://flask.palletsprojects.com/) — Web 框架
