import os
import logging
import traceback
import json as _json
import re as _re
import time

from flask import Blueprint, request, jsonify, send_from_directory, current_app
from werkzeug.utils import secure_filename

from module.config import ALLOWED_EXTENSIONS, INDEX_NAME, LLM_MODEL, EMBEDDING_MODEL
from module.rag_system import rag_system

logger = logging.getLogger(__name__)

blueprint = Blueprint('api', __name__)


# ── 輔助函數 ──────────────────────────────────────────────────────────────────

def quota_error_message(error_text: str):
    """若為 API 額度錯誤 (429)，回傳易讀的中文訊息；否則回傳 None"""
    if '429' not in error_text and 'RESOURCE_EXHAUSTED' not in error_text:
        return None
    if 'insufficient_quota' in error_text:
        return 'OpenAI API 額度或餘額不足，請至 OpenAI 帳戶確認付費方案與餘額。'
    if 'PerDay' in error_text or 'per day' in error_text:
        return 'Gemini API 今日免費額度已用完，請明天再試，或至 Google AI Studio 升級付費方案。'
    retry = _re.search(r'(?:retry|try again) in ([\d.]+)\s*(m?s)', error_text, _re.IGNORECASE)
    wait = '稍後'
    if retry:
        seconds = float(retry.group(1)) / (1000 if retry.group(2).lower() == 'ms' else 1)
        wait = f'約 {max(seconds, 1):.0f} 秒後'
    return f'API 請求太頻繁（超過速率上限），請{wait}再試。'


def allowed_file(filename):
    """檢查文件擴展名是否被允許"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def handle_file_upload():
    """處理文件上傳"""
    file = request.files['file']
    doc_id = request.form.get('doc_id', '')
    source = request.form.get('source', '文件上傳')
    chunk_size = request.form.get('chunk_size', type=int)
    chunk_overlap = request.form.get('chunk_overlap', type=int)

    if file.filename == '':
        return jsonify({'success': False, 'error': '沒有選擇文件'}), 400

    if not allowed_file(file.filename):
        return jsonify({'success': False, 'error': '不支援的文件格式，請上傳 TXT 或 PDF 文件'}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        if not doc_id:
            doc_id = os.path.splitext(filename)[0]

        file_path = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        try:
            content = rag_system.process_file(file_path)

            if chunk_size is None and chunk_overlap is None:
                strategy = rag_system.get_chunking_strategy_recommendation(content)
                chunk_size = strategy['chunk_size']
                chunk_overlap = strategy['chunk_overlap']

            metadata = {
                'source': source,
                'doc_id': doc_id,
                'filename': filename,
                'file_type': os.path.splitext(filename)[1],
                'chunk_size': chunk_size,
                'chunk_overlap': chunk_overlap,
                'content_length': len(content)
            }

            doc_ids = rag_system.add_documents(
                [content], [metadata],
                chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )

            os.remove(file_path)

            return jsonify({
                'success': True,
                'message': f'文件 "{filename}" 已成功上傳到索引 "{INDEX_NAME}"，生成 {len(doc_ids)} 個文檔塊',
                'doc_id': doc_id,
                'doc_ids': doc_ids,
                'content_length': len(content),
                'chunk_count': len(doc_ids),
                'chunking_strategy': {'chunk_size': chunk_size, 'chunk_overlap': chunk_overlap}
            })

        except Exception as e:
            if os.path.exists(file_path):
                os.remove(file_path)
            raise e


def handle_text_upload():
    """處理文字上傳"""
    data = request.get_json()
    doc_id = data.get('id', '')
    text = data.get('text', '')
    source = data.get('source', '文字上傳')
    chunk_size = data.get('chunk_size', type=int)
    chunk_overlap = data.get('chunk_overlap', type=int)

    if not text:
        return jsonify({'success': False, 'error': '文字內容不能為空'}), 400

    if chunk_size is None and chunk_overlap is None:
        strategy = rag_system.get_chunking_strategy_recommendation(text)
        chunk_size = strategy['chunk_size']
        chunk_overlap = strategy['chunk_overlap']

    metadata = {
        'source': source,
        'doc_id': doc_id,
        'content_type': 'text',
        'chunk_size': chunk_size,
        'chunk_overlap': chunk_overlap,
        'content_length': len(text)
    }

    doc_ids = rag_system.add_documents(
        [text], [metadata],
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )

    return jsonify({
        'success': True,
        'message': f'文字內容已成功上傳到索引 "{INDEX_NAME}"，生成 {len(doc_ids)} 個文檔塊',
        'doc_id': doc_id,
        'doc_ids': doc_ids,
        'content_length': len(text),
        'chunk_count': len(doc_ids),
        'chunking_strategy': {'chunk_size': chunk_size, 'chunk_overlap': chunk_overlap}
    })


# ── 路由 ──────────────────────────────────────────────────────────────────────

@blueprint.route('/health', methods=['GET'])
def health_check():
    """健康檢查"""
    try:
        if not rag_system:
            return jsonify({'status': 'unhealthy', 'error': 'RAG 系統未初始化'}), 500

        stats = rag_system.get_index_stats()

        return jsonify({
            'status': 'healthy',
            'components': {
                'embedding_model': EMBEDDING_MODEL,
                'vector_store': 'Pinecone',
                'llm': LLM_MODEL,
                'qa_chain': 'RetrievalQA'
            },
            'pinecone_stats': stats
        })

    except Exception as e:
        return jsonify({'status': 'unhealthy', 'error': str(e)}), 500


@blueprint.route('/query', methods=['POST'])
def handle_query():
    """處理查詢請求"""
    try:
        if not rag_system:
            return jsonify({'success': False, 'error': 'RAG 系統未初始化'}), 500

        data = request.get_json()
        query = data.get('query', '').strip()

        if not query:
            return jsonify({'success': False, 'error': '查詢不能為空'}), 400

        result = rag_system.query(query)

        if result['success']:
            context = '\n\n'.join([doc['content'] for doc in result['source_documents']])
            return jsonify({
                'success': True,
                'response': result['answer'],
                'context': context if context else '無相關上下文資訊',
                'source_documents_count': len(result['source_documents'])
            })
        else:
            quota_msg = quota_error_message(result.get('error', ''))
            if quota_msg:
                return jsonify({'success': False, 'error': quota_msg}), 429
            return jsonify(result), 500

    except Exception as e:
        logger.error(f"處理查詢請求時發生錯誤: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500


@blueprint.route('/upload', methods=['POST'])
def upload_document():
    """上傳文檔（支援文字和文件）"""
    try:
        if not rag_system:
            return jsonify({'success': False, 'error': 'RAG 系統未初始化'}), 500

        if 'file' in request.files:
            return handle_file_upload()
        else:
            return handle_text_upload()

    except Exception as e:
        logger.error(f"上傳文檔時發生錯誤: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500


@blueprint.route('/chunking-strategy', methods=['POST'])
def get_chunking_strategy():
    """根據文本內容推薦分割策略"""
    try:
        if not rag_system:
            return jsonify({'success': False, 'error': 'RAG 系統未初始化'}), 500

        data = request.get_json()
        text = data.get('text', '')

        if not text:
            return jsonify({'success': False, 'error': '文字內容不能為空'}), 400

        strategy = rag_system.get_chunking_strategy_recommendation(text)

        return jsonify({
            'success': True,
            'strategy': strategy,
            'text_analysis': {
                'length': len(text),
                'lines': text.count('\n'),
                'words': len(text.split()),
                'characters': len(text)
            }
        })

    except Exception as e:
        logger.error(f"獲取分割策略時發生錯誤: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500


@blueprint.route('/search', methods=['POST'])
def search_documents():
    """搜索文檔"""
    try:
        if not rag_system:
            return jsonify({'success': False, 'error': 'RAG 系統未初始化'}), 500

        data = request.get_json()
        query = data.get('query', '').strip()
        k = data.get('k', 5)

        if not query:
            return jsonify({'success': False, 'error': '搜索查詢不能為空'}), 400

        results = rag_system.search_documents(query, k)

        return jsonify({'success': True, 'query': query, 'results': results})

    except Exception as e:
        logger.error(f"搜索文檔時發生錯誤: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500


@blueprint.route('/scan', methods=['POST'])
def scan_document():
    """
    掃描行銷文宣合規性（結合 Pinecone RAG 檢索與防呆 JSON 清理機制）
    """
    try:
        if not rag_system or not rag_system.llm:
            return jsonify({
                'success': False,
                'error': 'RAG 系統或 LLM 組件未成功初始化，請檢查環境變數與日誌。'
            }), 500

        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': '不合法的請求體（Request Body），需為 JSON 格式。'}), 400

        text = data.get('text', '').strip()
        k_laws = data.get('k', 4)

        if not text:
            return jsonify({'success': False, 'error': '文宣內容不能為空'}), 400

        scan_start = time.perf_counter()

        # 執行 Pinecone 向量檢索 (RAG 核心)
        law_context = ""
        search_results = []
        try:
            logger.info(f"正在從 Pinecone 檢索與文宣相關的合規依據，檢索筆數 k={k_laws}...")
            search_results = rag_system.search_documents(query=text, k=k_laws)

            if search_results:
                context_chunks = []
                for i, res in enumerate(search_results):
                    filename = res.get('metadata', {}).get('filename', '未知法規文件')
                    content = res.get('content', '').strip()
                    score = res.get('score', 0.0)
                    context_chunks.append(
                        f"[法規依據 {i+1} - 來源: {filename} (相關度: {score:.4f})]\n{content}"
                    )
                law_context = "\n\n".join(context_chunks)
                logger.info(f"成功檢索到 {len(search_results)} 筆相關法規內容。")
            else:
                logger.warning("Pinecone 檢索返回空結果，將完全依賴 LLM 內建知識進行審查。")

        except Exception as search_err:
            logger.error(f"Pinecone 檢索期間發生異常: {str(search_err)}。流程將降級為純 LLM 審查。")
            law_context = "（暫時無法連接向量資料庫，請依據你所知最新的台灣金管會、投信投顧公會法規標準進行嚴格審查）"

        # 建構結構化 Prompt
        scan_prompt = f"""你是一位精通台灣金融投資產品法規的法遵專家（Compliance Officer）。
請嚴格分析下方提供的「行銷文宣內容」是否存在違反台灣金管會、投信投顧公會相關法規的用語。

{"--- 參考法規條文（優先引述來源） ---" if search_results else "--- 注意 ---"}
{law_context if law_context else "未找到特定關聯法規。"}
------------------------------------

行銷文宣內容：
{text}

常見違規態樣參考：
1. 承諾或保證獲利、保本、保息、具體回報率（如：保證年化 10%、穩賺不賠）。
2. 使用絕對化誤導字眼（如：絕對安全、零風險、百分之百賺錢、必然獲利）。
3. 誇大過去績效或將未來績效與歷史表現進行不當掛鉤與暗示。
4. 未揭露投資風險，或刻意淡化潛在損失。

請嚴格以下列 JSON 格式回傳分析結果。
注意：你必須只回傳一個合法的 JSON 物件，絕對不能包含任何 markdown 標記（如 ```json）、任何前導說明、或尾隨的備註文字。

{{
  "risk_level": "high", 
  "violations": [
    {{
      "phrase": "抓出的違規字眼或段落原文",
      "reason": "詳細說明此用語違反了什麼法規邏輯（若能呼應或引用上述參考法規更佳）",
      "suggestion": "建議修改為合規的替代表述方式"
    }}
  ],
  "overall_suggestion": "給予用戶的整體法遵修改建議，說明如何修正能使其符合法規要求（2-4句繁體中文）"
}}

risk_level 判斷標準：
- high：文宣中出現明確的保證獲利、保本、零風險等嚴重違規。
- medium：出現誇大、暗示性、或含糊不清容易引人誤解的用語。
- low：無明顯違規，整體表達相對客觀，僅提供一般性法遵提醒。

JSON 回傳："""

        # 調用 LLM 進行分析
        logger.info("送交 Gemini 進行法遵合規性分析...")
        llm_start = time.perf_counter()
        result = rag_system.llm.invoke(scan_prompt)
        llm_end = time.perf_counter()
        logger.info(
            f"[計時] 檢索階段: {llm_start - scan_start:.2f}s, LLM 分析: {llm_end - llm_start:.2f}s"
        )
        content = result.content
        # 新版 Gemini 可能回傳 content blocks 列表，而非純字串
        if isinstance(content, list):
            content = "".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in content
            )
        response_text = content.strip()

        # 多層次 JSON 清理與防呆機制
        cleaned_json_text = response_text
        cleaned_json_text = _re.sub(r'^```(?:json)?\s*', '', cleaned_json_text, flags=_re.IGNORECASE)
        cleaned_json_text = _re.sub(r'\s*```$', '', cleaned_json_text)
        cleaned_json_text = cleaned_json_text.strip()

        if not (cleaned_json_text.startswith('{') and cleaned_json_text.endswith('}')):
            match = _re.search(r'(\{.*\})', cleaned_json_text, _re.DOTALL)
            if match:
                cleaned_json_text = match.group(1)
                logger.warning("偵測到非標準 JSON 格式輸出，已啟動正則截取修正。")

        scan_result = _json.loads(cleaned_json_text)

        meta_info = {
            'success': True,
            'referenced_laws_count': len(search_results),
            'referenced_laws': [
                {
                    'filename': res.get('metadata', {}).get('filename', '未知'),
                    'score': float(res.get('score', 0.0)),
                    'content_preview': res.get('content', '')[:100] + "..."
                } for res in search_results
            ]
        }

        return jsonify({**meta_info, **scan_result}), 200

    except _json.JSONDecodeError as json_err:
        logger.error(f"JSON 解析錯誤。原始回應內容: \n{response_text}\n錯誤細節: {str(json_err)}")
        return jsonify({
            'success': False,
            'error': 'AI 回應的結構解析失敗，可能包含了無法預期的文字格式，請再試一次。',
            'debug_raw_response': response_text[:500]
        }), 500

    except Exception as e:
        quota_msg = quota_error_message(str(e))
        if quota_msg:
            logger.warning(f"Gemini 額度不足: {str(e)[:200]}")
            return jsonify({'success': False, 'error': quota_msg}), 429
        logger.error(f"掃描文宣路由發生未預期系統錯誤: {str(e)}\n{traceback.format_exc()}")
        return jsonify({'success': False, 'error': f'伺服器內部錯誤: {str(e)}'}), 500


@blueprint.route('/extract-text', methods=['POST'])
def extract_text():
    """
    從上傳的文件中提取文字內容，並立刻至 Pinecone 向量資料庫比對關聯法規
    """
    try:
        if not rag_system:
            return jsonify({'success': False, 'error': 'RAG 系統未初始化'}), 500

        if 'file' not in request.files:
            return jsonify({'success': False, 'error': '沒有上傳文件'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': '沒有選擇文件'}), 400

        if not allowed_file(file.filename):
            return jsonify({'success': False, 'error': '不支援的文件格式，請上傳 TXT 或 PDF'}), 400

        filename = secure_filename(file.filename)
        file_path = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        try:
            logger.info(f"正在提取檔案文字: {filename}...")
            content = rag_system.process_file(file_path)
            os.remove(file_path)

            if not content.strip():
                return jsonify({
                    'success': False,
                    'error': '未能從檔案中提取出任何文字內容，請確認檔案是否為掃描圖檔或空白文件。'
                }), 400

            logger.info(f"檔案文字提取成功，長度 {len(content)} 字。")

            # 法規比對統一交給 /scan 處理，避免重複 embedding + Pinecone 查詢
            return jsonify({
                'success': True,
                'filename': filename,
                'text': content,
                'content_length': len(content),
            }), 200

        except Exception as e:
            if os.path.exists(file_path):
                os.remove(file_path)
            raise e

    except Exception as e:
        logger.error(f"提取文字與比對法規時發生未預期錯誤: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500


# ── 靜態文件路由 ───────────────────────────────────────────────────────────────

@blueprint.route('/')
def index():
    """提供前端 HTML 文件"""
    return send_from_directory('.', 'frontend.html')


@blueprint.route('/frontend.html')
def frontend():
    """提供前端 HTML 文件"""
    return send_from_directory('.', 'frontend.html')
