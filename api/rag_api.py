import sys
import os
import re
import time
import json
import importlib
from typing import Dict, Any, List, Optional, Callable
from flask import Flask, request, jsonify, redirect, url_for

# 添加RAG项目路径（rag/QA_main 下应有 chat_mineral.py）
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'rag', 'QA_main'))

app = Flask(__name__)

# 逻辑层
class RAGAPI:
    def __init__(self):
        self.rag_system: Optional[Dict[str, Any]] = None
        self.answer_fn: Optional[Callable] = None
        self.module: Optional[Any] = None
        self.config: Dict[str, Any] = {}
# 绑定问答安苏
    def _bind_answer_fn(self, module: Any) -> Optional[Callable]:
        for name in ['get_answer_api', 'get_answer', 'answer_question', 'answer']:
            fn = getattr(module, name, None)
            if callable(fn):
                return fn
        cls = getattr(module, 'ChatMineral', None)
        if cls:
            try:
                inst = cls()
                for name in ['get_answer_api', 'get_answer', 'answer_question', 'answer']:
                    fn = getattr(inst, name, None)
                    if callable(fn):
                        return fn
            except Exception:
                pass
        return None

    def initialize(self, openai_api_key: str, es_host: str = 'localhost', es_port: int = 9200,
                   retriever_type: str = 'bm25', embedding_model: str = 'bge-m3', dense_index: str = 'wiki,baidu,nimrf'):
        try:
            self.config = {
                "openai_api_key": openai_api_key or "",
                "es_host": es_host,
                "es_port": int(es_port),
                "retriever_type": retriever_type,
                "embedding_model": embedding_model,
                "dense_index": dense_index,
            }
            # Keys to env
            if openai_api_key:
                os.environ["DEEPSEEK_API_KEY"] = openai_api_key
                os.environ["OPENAI_API_KEY"] = openai_api_key
            # ES env
            os.environ["ES_HOST"] = f"http://{es_host}"
            os.environ["ES_PORT"] = str(es_port)
            os.environ["ES_URL"] = f"http://{es_host}:{int(es_port)}"
            # Retrieval env
            os.environ["RETRIEVER_TYPE"] = (retriever_type or "bm25")
            os.environ["EMBEDDING_MODEL"] = (embedding_model or "bge-m3")
            os.environ["DENSE_INDEX"] = (dense_index or "wiki,baidu,nimrf")

            try:
                self.module = importlib.import_module('chat_mineral')
                self.answer_fn = self._bind_answer_fn(self.module)
            except Exception as e:
                import traceback
                print(f"加载 chat_mineral 失败，将进入mock模式: {e}\n{traceback.format_exc()}")

            if self.answer_fn:
                self.rag_system = {"mode": "real", "ready": True}
                print("RAG系统初始化成功（真实模式）")
            else:
                self.rag_system = {"mode": "mock", "ready": True}
                print("RAG系统初始化成功（模拟模式）")
            return True
        except Exception as e:
            print(f"RAG系统初始化失败: {e}")
            self.rag_system = None
            return False

    def _auto_init_from_env(self):
        """当服务重启或未初始化时，尝试从环境变量自动初始化。"""
        try:
            key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY", "")
            host_env = os.getenv("ES_HOST", "http://localhost")
            port_env = os.getenv("ES_PORT", "9200")
            # 去除协议前缀，保持 initialize 的期望（纯 host）
            host = re.sub(r'^https?://', '', host_env)
            port = int(port_env) if str(port_env).isdigit() else 9200
            if key or host:
                self.initialize(key, host, port)
        except Exception:
            pass

    def _mock_answer(self, query: str) -> Dict[str, Any]:
        mock_docs = [
            {
                "title": f"关于{query}的文档1",
                "content": f"这是关于{query}的详细内容...",
                "score": 0.95,
                "source": "百度百科",
                "link": f"https://baike.baidu.com/item/{query}"
            },
            {
                "title": f"关于{query}的文档2",
                "content": f"这是关于{query}的更多详细信息...",
                "score": 0.85,
                "source": "维基百科",
                "link": f"https://zh.wikipedia.org/wiki/{query}"
            }
        ]
        return {
            "answer": f"基于RAG的回答: {query}是一种重要的矿物，具有以下特征...",
            "retrieved_documents": mock_docs,
            "generation_info": {
                "model": "chatglm3-6b",
                "tokens_used": 150,
                "generation_time": 0.8
            },
            "confidence": 0.88,
            "retrieval_success": False,
            "retrieval_count": 0,
            "mode": "mock"
        }

    def _safe_call_answer(self, query: str, top_k: int, similarity_threshold: float):
        assert self.answer_fn is not None
        try:
            return self.answer_fn(query, top_k=top_k, similarity_threshold=similarity_threshold)
        except TypeError:
            try:
                return self.answer_fn(query, top_k=top_k)
            except TypeError:
                return self.answer_fn(query)

    # 统一格式化结果，保持输出格式稳定性
    def _normalize_result(self, raw: Any, elapsed: float) -> Dict[str, Any]:
        answer = ""
        docs: List[Dict[str, Any]] = []
        gen = {"generation_time": round(elapsed, 3)}
        conf = 0.8

        if isinstance(raw, str):
            answer = raw
        elif isinstance(raw, dict):
            answer = raw.get("answer") or raw.get("output") or raw.get("text") or ""
            candidates = raw.get("retrieved_documents") or raw.get("docs") or raw.get("references") or []
            if isinstance(candidates, list):
                for d in candidates:
                    if isinstance(d, dict):
                        docs.append({
                            "title": d.get("title") or d.get("name") or "",
                            "content": d.get("content") or d.get("text") or d.get("snippet") or "",
                            "score": float(d.get("score", 0.0)),
                            "source": d.get("source") or "",
                            "link": d.get("link") or d.get("url") or ""
                        })
                    elif isinstance(d, str):
                        docs.append({"title": "", "content": d, "score": 0.0, "source": "", "link": ""})
            gen.update(raw.get("generation_info") or {})
            conf = float(raw.get("confidence", conf))
        else:
            answer = str(raw)

        return {
            "answer": answer or "未得到有效回答。",
            "retrieved_documents": docs,
            "generation_info": gen,
            "confidence": conf,
            "retrieval_success": len(docs) > 0,
            "retrieval_count": len(docs),
        }
    """
        返回查询结果的主逻辑
    """
    def answer_question(self, query: str, top_k: int = 3, similarity_threshold: float = 0.7) -> Dict[str, Any]:
        if not self.rag_system:
            # 尝试自动初始化（例如 debug reload 后）
            self._auto_init_from_env()
        if not self.rag_system:
            return {
                "answer": "RAG系统未初始化",
                "retrieved_documents": [],
                "generation_info": {},
                "confidence": 0.0
            }

        try:
            if self.rag_system.get("mode") != "real" or not self.answer_fn:
                return self._mock_answer(query)

            t0 = time.time()
            raw = self._safe_call_answer(query, top_k, similarity_threshold)
            result = self._normalize_result(raw, time.time() - t0)
            # 透传底层的 timing 字段（若存在）
            try:
                if isinstance(raw, dict) and isinstance(raw.get("timing"), dict):
                    result.setdefault("timing", {}).update(raw.get("timing"))
            except Exception:
                pass
            result.setdefault("mode", self.rag_system.get("mode"))
            return result
        except Exception as e:
            return {
                "answer": f"RAG查询失败: {str(e)}",
                "retrieved_documents": [],
                "generation_info": {},
                "confidence": 0.0
            }

rag_api = RAGAPI()

@app.route('/api/init-rag', methods=['POST'])
def init_rag():
    try:
        data = request.get_json() or {}
        openai_api_key = data.get('openai_api_key', '')
        es_host = data.get('es_host', 'localhost')
        es_port = data.get('es_port', 9200)
        retriever_type = data.get('retriever_type', 'bm25')
        embedding_model = data.get('embedding_model', 'bge-m3')
        dense_index = data.get('dense_index', 'wiki,baidu,nimrf')

        success = rag_api.initialize(openai_api_key, es_host, es_port,
                                     retriever_type=retriever_type,
                                     embedding_model=embedding_model,
                                     dense_index=dense_index)
        if success:
            return jsonify({"code": 200, "message": "RAG系统初始化成功", "data": {
                "retriever_type": retriever_type,
                "embedding_model": embedding_model,
                "dense_index": dense_index
            }})
        else:
            return jsonify({"code": 500, "message": "RAG系统初始化失败", "data": None})
    except Exception as e:
        return jsonify({"code": 500, "message": f"初始化失败: {str(e)}", "data": None})
        

@app.route('/api/rag', methods=['POST'])
def rag_qa():
    try:
        data = request.get_json() or {}
        query = data.get('query', '').strip()
        top_k = int(data.get('top_k', 3))
        similarity_threshold = float(data.get('similarity_threshold', 0.7))

        # 可选：每次请求覆盖检索配置
        retriever_type = (data.get('retriever_type') or os.getenv("RETRIEVER_TYPE") or "bm25").lower()
        embedding_model = data.get('embedding_model') or os.getenv("EMBEDDING_MODEL") or "bge-m3"
        dense_index = data.get('dense_index') or os.getenv("DENSE_INDEX") or "wiki,baidu,nimrf"

        if not query:
            return jsonify({"code": 400, "message": "查询问题不能为空", "data": None})

        # 应用本次请求的检索配置
        os.environ["RETRIEVER_TYPE"] = retriever_type
        os.environ["EMBEDDING_MODEL"] = embedding_model
        os.environ["DENSE_INDEX"] = dense_index

        # 调用底层 RAG（内部会触发 chat_mineral.get_answer_api）
        result = rag_api.answer_question(query, top_k, similarity_threshold)

        # 附上这次查询用到的检索配置，便于评测记录
        result.setdefault("retrieval_config", {
            "retriever_type": retriever_type,
            "embedding_model": embedding_model,
            "dense_index": dense_index,
            "top_k": top_k
        })
        return jsonify({"code": 200, "message": "success", "data": result})
    except Exception as e:
        return jsonify({"code": 500, "message": f"RAG查询失败: {str(e)}", "data": None})
        
@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        "code": 200,
        "message": "RAG API OK",
        "data": {
            "service": "rag_api",
            "status": "healthy",
            "port": 5003,
            "rag_system_ready": bool(rag_api.rag_system),
            "mode": (rag_api.rag_system or {}).get("mode") if rag_api.rag_system else None
        }
    })

@app.route('/api/routes', methods=['GET'])
def routes():
    return jsonify({
        "code": 200,
        "message": "routes",
        "data": [
            {"path": "/", "method": "GET", "description": "index"},
            {"path": "/api/health", "method": "GET", "description": "健康检查"},
            {"path": "/api/routes", "method": "GET", "description": "路由列表"},
            {"path": "/api/init-rag", "method": "POST", "description": "初始化RAG系统"},
            {"path": "/api/rag", "method": "POST", "description": "RAG问答接口"}
        ]
    })


@app.route('/', methods=['GET'])
def index():
    return redirect(url_for('routes'), code=302)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5003, debug=True)