import pandas as pd
import json
from tqdm import tqdm
import xgboost as xgb
import jieba
import re
from jieba import analyse
from gensim import corpora
from gensim import models
from gensim import similarities
from simtext import similarity
from pprint import pprint
import jieba
import re
from elasticsearch import Elasticsearch
import logging
import time
try:
    from vector_store import get_retriever, LAST_RETRIEVAL_TIMING
except Exception:
    from .vector_store import get_retriever, LAST_RETRIEVAL_TIMING
LOGGER = logging.getLogger("rag.chat")
if not LOGGER.handlers:
    logging.basicConfig(level=logging.INFO)


import requests
# 兼容新旧 OpenAI SDK
try:
    from openai import OpenAI  # 新版 SDK
    OPENAI_NEW_SDK = True
except ImportError:
    import openai  # 旧版 SDK
    OPENAI_NEW_SDK = False

import copy

import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'XgBoost'))
terminology_file = os.path.join(BASE_DIR, 'mineral_list.txt')
stop_words_file = os.path.join(BASE_DIR, 'stopwords', 'cn_stopwords.txt')

class FeatureHandler:
    def __init__(self, terminology_file_path=None, stop_words_file_path=None):
        t_path = terminology_file_path or terminology_file
        s_path = stop_words_file_path or stop_words_file
        self.terminology = open(t_path, encoding="utf-8").readlines()
        self.answer_source_id = {'unkonw': 0, 'baidu': 1, 'wiki': 2, 'google': 3, 'bing': 4, 'sougou': 5, 'nimrf': 6}
        jieba.load_userdict(t_path)
        analyse.set_stop_words(s_path)
        self.sim = similarity()
        
    def get_terminology_nums(self, text):
        nums = 0
        for t in self.terminology:
            if t.strip() in text:
                nums += 1
        return nums
        
    def get_answer_source(self, source_name):
        return self.answer_source_id[source_name]
    
    def get_text_len(self, text):
        return len(text)
    
    def get_words_nums(self, text):
        text = text.strip()  #去前后的空格
        text = re.sub(r"[0-9\s+\.\!\/_,$%^*()?;；:-【】+\"\']+|[+——！，;:。？、~@#￥%……&*（）]+", "", text) #去标点符号
        # analyse.set_stop_words('./stopwords/cn_stopwords.txt') # 加载停用词
        rel = jieba.lcut(text, cut_all=False)
        rel = analyse.extract_tags(''.join(rel)) #去掉停用词
        return len(rel)
    
    def get_tf_idf_similarity(self, text, doc):
        docs = [doc, '']
        # 1 分词
        # 1.1 历史比较文档的分词
        all_location_list = []
        for doc in docs:
            doc_list = [word for word in jieba.cut_for_search(doc)] 
            all_location_list.append(doc_list)

        # 1.2 测试文档的分词
        doc_test = text
        doc_test_list = [word for word in jieba.cut_for_search(doc_test)] 
        # 2 制作语料库
        # 2.1 获取词袋
        dictionary = corpora.Dictionary(all_location_list)

        # 2.2 制作语料库
        # 历史文档的二元组向量转换
        corpus = [dictionary.doc2bow(doc) for doc in all_location_list]
        # 测试文档的二元组向量转换
        doc_test_vec = dictionary.doc2bow(doc_test_list)

        # 3 相似度分析
        # 3.1 使用TF-IDF模型对语料库建模
        tfidf = models.TfidfModel(corpus)
        # 获取测试文档中，每个词的TF-IDF值
        tfidf[doc_test_vec]

        # 3.2 对每个目标文档，分析测试文档的相似度
        index = similarities.SparseMatrixSimilarity(tfidf[corpus], num_features=len(dictionary.keys()))
        sim = index[tfidf[doc_test_vec]]
        # 根3.3 据相似度排序
        # sorted(enumerate(sim), key=lambda item: -item[1])
        return sim[0]
    
    def get_simtext_score(self, text, docs):
        # simtext可以计算两文档间四大文本相似性指标，分别为：
        #     Sim_Cosine cosine相似性
        #     Sim_Jaccard Jaccard相似性
        #     Sim_MinEdit 最小编辑距离
        #     Sim_Simple 微软Word中的track changes
        res = self.sim.compute(text, docs)
        return [v for k, v in res.items()]
    
    def get_features(self, json_text, query):
        terminology_nums = self.get_terminology_nums(json_text['entire_answer'])
        # 后续修改，添加answer_source字段
        answer_source = self.get_answer_source('unkonw' if 'answer_source' not in json_text else json_text['answer_source'])
        text_len = self.get_text_len(json_text['entire_answer'])
        words_nums = self.get_words_nums(json_text['entire_answer'])
        tf_idf_similarity = self.get_tf_idf_similarity(query, json_text['entire_answer'])
        simtext_score  = self.get_simtext_score(query, json_text['entire_answer'])
        
        return [terminology_nums, answer_source, text_len, words_nums, tf_idf_similarity, *simtext_score]
feature_handler = FeatureHandler()

# ES检索召回 
ES_HOST = os.getenv("ES_HOST", "http://localhost")
ES_PORT = int(os.getenv("ES_PORT", "9200"))
es = Elasticsearch(hosts=f"{ES_HOST}:{ES_PORT}")
jieba.load_userdict(terminology_file)  # 加载词典，补充默认词典
analyse.set_stop_words(stop_words_file) # 加载停用词

def get_words(text):
    text = text.strip()  #去前后的空格
    text = re.sub(r"[0-9\s+\.\!\/_,$%^*()?;；:-【】+\"\']+|[+——！，;:。？、~@#￥%……&*（）]+", "", text) #去标点符号
    # analyse.set_stop_words('./stopwords/cn_stopwords.txt') # 加载停用词
    rel = jieba.lcut(text, cut_all=False)
    # print(rel)
    rel = analyse.extract_tags(''.join(rel))
    # print(rel)  
    query_mineral_word = []
    for q in rel:
        if q in mineral_words:
            query_mineral_word.append(q) 
    return ''.join(query_mineral_word)

query_body = '''{
  "query": {
    "match": {'#':query} 
  },
  "size": 20
}
'''

# 加载xgb模型
w = 0.1
threshold = 10
top_k = 3
MODEL_READY = True
try:
    xgb_model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'XgBoost', 'model', 'xgb_v1.model'))
    model_xgb = xgb.Booster()
    model_xgb.load_model(xgb_model_path)
except Exception as e:
    print(f"XGBoost 模型加载失败，降级为不重排: {e}")
    MODEL_READY = False

data_mineral_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Data', 'mineral_list.txt'))
if not os.path.exists(data_mineral_path):
	# 兜底：用上面用于 jieba 的术语表
	data_mineral_path = terminology_file
with open(data_mineral_path, encoding="utf-8") as minreal_words_file:
	mineral_words = [x.strip() for x in minreal_words_file.readlines()]
	mineral_words = sorted(mineral_words, key=lambda x: len(x), reverse=True)

                 
def document_retrieval(query):
    # 优先矿物词，失败则用原始查询
    qkey = get_words(query)
    query = qkey or query

    _QUERY_TYPE = {'wiki': '中文名', 'baidu': 'title', 'nimrf': 'name'}

    # 尝试各索引检索，任何一个失败都不影响整体
    try:
        result_wiki = es.search(index="wiki", body=eval(query_body.replace('#', _QUERY_TYPE['wiki'])))
        result_wiki = result_wiki['hits']['hits']
    except Exception:
        result_wiki = []

    try:
        result_baidu = es.search(index="baidu", body=eval(query_body.replace('#', _QUERY_TYPE['baidu'])))
        result_baidu = result_baidu['hits']['hits']
    except Exception:
        result_baidu = []

    try:
        result_nimrf = es.search(index="nimrf", body=eval(query_body.replace('#', _QUERY_TYPE['nimrf'])))
        result_nimrf = result_nimrf['hits']['hits']
    except Exception:
        result_nimrf = []

    # 合并召回（保留更多候选，避免为空）
    candidates = (result_nimrf or []) + (result_wiki or []) + (result_baidu or [])
    candidates = candidates[:max(top_k * 2, 3)]

    if not candidates:
        return []

    # 获取特征值
    feature_scores = []
    for doc in candidates:
        try:
            text = {'entire_answer': json.dumps(doc.get('_source', {}), ensure_ascii=False)}
            feats = feature_handler.get_features(text, query)
            feats.append(doc.get('_score', 0.0))  # ES score
            feature_scores.append(feats)
        except Exception:
            continue

    if not feature_scores:
        return candidates[:top_k]

    # 制作推理数据
    infer_data = pd.DataFrame(
        feature_scores,
        columns=['terminology_nums', 'answer_source', 'text_len', 'words_nums',
                 'tf_idf_similarity', 'Sim_Cosine', 'Sim_Jaccard', 'Sim_MinEdit',
                 'Sim_Simple', 'ES_score']
    )

    # 如果模型不可用，直接返回前 top_k
    if not MODEL_READY:
        return candidates[:top_k]

    infer_data_dm = xgb.DMatrix(infer_data)
    preds = model_xgb.predict(infer_data_dm)
    combined = list(zip(candidates, preds * w + infer_data['ES_score'] * (1 - w)))
    combined.sort(key=lambda x: x[1], reverse=True)
    sorted_docs = [d for d, _ in combined]
    return sorted_docs[:top_k]

def get_answer(query: str, top_k: int = 3):
    """
    Retrieve-only step. Retrieval type is controlled by env RETRIEVER_TYPE in {"bm25","dense","hybrid"}.
    """
    kind = (os.getenv("RETRIEVER_TYPE") or "bm25").lower()
    t0 = time.perf_counter()
    try:
        retriever = get_retriever(kind)
        docs = retriever.search(query, top_k=top_k)
    except Exception as e:
        docs = []
        try:
            LOGGER.warning(f"retrieval_failed kind={kind} query={query[:50]} err={e}")
        except Exception:
            pass
    total_ms = int((time.perf_counter() - t0) * 1000)
    # 尽力而为的结构化日志
    try:
        log_obj = {
            "event": "retrieval_result",
            "kind": kind,
            "query": query,
            "top_k": top_k,
            "result_count": len(docs or []),
            "timing": {"total_ms": total_ms},
        }
        # 合并底层检索器暴露的详细 timing（如有）
        if isinstance(LAST_RETRIEVAL_TIMING, dict) and LAST_RETRIEVAL_TIMING.get("retriever_type"):
            log_obj["timing"].update(LAST_RETRIEVAL_TIMING)
        LOGGER.info(json.dumps(log_obj, ensure_ascii=False))
    except Exception:
        pass
    return "", (docs or [])

# 检索和生成结合，OpenAI接口 
def openai_api(query_messages, model_config):
    # DeepSeek
    api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    base_url = "https://api.deepseek.com"
    model = "deepseek-chat"

    messages = [
        {"role": "system", "content": "你是地质、矿物领域专家助手。"},
        {"role": "user", "content": "从现在开始，你将专门服务于矿物专业知识的问答领域..."},
        {"role": "assistant", "content": "好的...请问有什么我可以帮助您的吗?"}
    ]
    messages.extend(query_messages)

    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY 未配置")

    if OPENAI_NEW_SDK:
        client = OpenAI(api_key=api_key, base_url=base_url)
        return client.chat.completions.create(
            model=model,
            messages=messages,
            stream=model_config.get('use_stream', False),
            max_tokens=model_config.get('max_tokens', 1024),
            temperature=model_config.get('temperature', 0.7),
            top_p=model_config.get('top_p', 0.9),
        )
    else:
        # 旧版 SDK 用 /v1
        import openai
        if hasattr(openai, "api_base"):
            openai.api_base = f"{base_url}/v1"
        elif hasattr(openai, "base_url"):
            openai.base_url = f"{base_url}/v1"
        openai.api_key = api_key
        return openai.ChatCompletion.create(
            model=model,
            messages=messages,
            stream=model_config.get('use_stream', False),
            max_tokens=model_config.get('max_tokens', 1024),
            temperature=model_config.get('temperature', 0.7),
            top_p=model_config.get('top_p', 0.9),
        )

def get_answer_api(query: str, top_k: int = 3, similarity_threshold: float = 0.7):
    """
    返回结构：answer、retrieved_documents(list[dict])、generation_info(dict)、confidence(float)
    """
    # 1) 先走已有检索+生成流程
    try:
        answer, docs = get_answer(query, top_k)
    except Exception:
        answer, docs = "", []

    # 2) 如未得到答案，使用 DeepSeek 兜底生成
    if not answer:
        try:
            cfg = {"use_stream": False, "max_tokens": 1024, "temperature": 0.7, "top_p": 0.9}
            resp = openai_api([{"role": "user", "content": query}], cfg)
            try:
                # 新版 SDK
                answer = resp.choices[0].message.content
            except Exception:
                # 旧版 SDK
                answer = resp["choices"][0]["message"]["content"]
        except Exception as e2:
            return {
                "answer": f"RAG查询失败: {str(e2)}",
                "retrieved_documents": [],
                "generation_info": {},
                "confidence": 0.0
            }

    # 3) 格式化检索文档
    retrieved_documents = []
    if isinstance(docs, list):
        cn_name = {'wiki': '中文名', 'nimrf': 'name', 'baidu': 'title'}
        for d in docs:
            # Accept normalized docs or raw ES hits
            try:
                if isinstance(d, dict) and {"title","content","score"}.issubset(d.keys()):
                    retrieved_documents.append({
                        "title": d.get("title",""),
                        "content": d.get("content",""),
                        "score": float(d.get("score", 0.0)),
                        "source": d.get("source",""),
                        "link": d.get("link",""),
                    })
                elif isinstance(d, dict):
                    src = d.get('_source', {}) if isinstance(d, dict) else {}
                    idx = d.get('_index', '') if isinstance(d, dict) else ''
                    title_key = cn_name.get(idx, 'name')
                    retrieved_documents.append({
                        "title": src.get(title_key, '') if isinstance(src, dict) else '',
                        "content": json.dumps(src, ensure_ascii=False) if src else '',
                        "score": float(d.get('_score', 0.0)) if isinstance(d, dict) else 0.0,
                        "source": idx,
                        "link": ""
                    })
            except Exception:
                continue

    # 追加：对检索文档进行去重（按 title+source+content 前缀）
    try:
        uniq = []
        seen = set()
        for d in retrieved_documents:
            key = (
                d.get("title", ""),
                d.get("source", ""),
                (d.get("content", "")[:128])
            )
            if key in seen:
                continue
            seen.add(key)
            uniq.append(d)
        retrieved_documents = uniq
    except Exception:
        pass

    # 回传简要 timing 信息（便于 API 侧透传给前端 / 评测）
    timing = {}
    try:
        if isinstance(LAST_RETRIEVAL_TIMING, dict) and LAST_RETRIEVAL_TIMING.get("retriever_type"):
            timing = {
                "overall_ms": LAST_RETRIEVAL_TIMING.get("total_ms"),
                "encode_ms": LAST_RETRIEVAL_TIMING.get("encode_ms"),
                "merge_ms": LAST_RETRIEVAL_TIMING.get("merge_ms"),
            }
            # 若为 hybrid，补充 bm/de 细分时延
            try:
                if LAST_RETRIEVAL_TIMING.get("retriever_type") == "hybrid":
                    bm = LAST_RETRIEVAL_TIMING.get("bm25") or {}
                    de = LAST_RETRIEVAL_TIMING.get("dense") or {}
                    timing.update({
                        "bm_ms": bm.get("ms"),
                        "de_ms": de.get("ms"),
                    })
            except Exception:
                pass
    except Exception:
        timing = {}

    gen_info = {"model": "deepseek-chat", "tokens_used": 0, "generation_time": 0.0}
    return {
        "answer": answer or "未得到有效回答。",
        "retrieved_documents": retrieved_documents,
        "generation_info": gen_info,
        "confidence": 0.85 if answer else 0.0,
        "timing": timing
    }
    url = 'http://localhost:8000'
    ans = []

    if docs is not None and len(docs) == top_k:
        prompt = prompt_with_docs
    else:
        prompt = prompt_with_generator
    try:
        # print(prompt)
        req_data = {"prompt": prompt, "history": []} 
        rsp =requests.post(url,data=json.dumps(req_data))
        rsp = rsp.json()['response']
        if '无法回答' in rsp:
            req_data = {"prompt": prompt_with_generator, "history": []} 
            rsp =requests.post(url,data=json.dumps(req_data))
            rsp = rsp.json()['response']
        return rsp, docs
    except Exception as E:
        print(str(E))
        return str(E), docs
    

if __name__ == '__main__':
    rsp = get_answer_api([{'role': 'user', 'content': '石墨一般用于什么'}])