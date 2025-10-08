from flask import Flask, render_template, request, jsonify
import requests

app = Flask(__name__)

# 统一问答服务
API_BASE_URL = "http://127.0.0.1:5001"

@app.route('/')
def index():
    """首页"""
    return render_template('index.html')

@app.route('/api/ask', methods=['POST'])
def ask_question():
    """提问接口"""
    try:
        data = request.get_json() or {}
        query = (data.get('query') or '').strip()
        mode = (data.get('mode') or 'auto').lower()
        top_k = int(data.get('top_k', 5))

        if not query:
            return jsonify({
                "code": 400,
                "message": "查询问题不能为空",
                "data": None
            })

        route_map = {
            'auto': 'auto',
            'kg_only': 'kg',
            'rag_only': 'rag',
            'hybrid': 'both'
        }
        route_mode = route_map.get(mode, 'auto')

        # 调用统一问答API
        resp = requests.post(
            f"{API_BASE_URL}/api/unified-qa",
            json={
                "query": query,
                "route_mode": route_mode,
                "top_k": top_k,
                "no_summarize": (route_mode in ['kg','rag'])  # both/auto 时为 False
            },
            timeout=300
        )
        return jsonify(resp.json())
    except Exception as e:
        return jsonify({"code": 500, "message": f"提问失败: {str(e)}", "data": None})

@app.route('/api/init-system', methods=['POST'])
def init_system():
    """初始化系统（转发到 KG/RAG 初始化）"""
    try:
        data = request.get_json() or {}
        openai_api_key = data.get('openai_api_key', '')
        neo4j_uri = data.get('neo4j_uri', 'bolt://localhost:7687')
        neo4j_user = data.get('neo4j_user', 'neo4j')
        neo4j_password = data.get('neo4j_password', 'password')
        es_host = data.get('es_host', 'localhost')
        es_port = data.get('es_port', 9200)

        kg_response = requests.post(
            "http://127.0.0.1:5002/api/init-kg",
            json={
                "openai_api_key": openai_api_key,
                "neo4j_uri": neo4j_uri,
                "neo4j_user": neo4j_user,
                "neo4j_password": neo4j_password
            },
            timeout=30
        ).json()

        rag_response = requests.post(
            "http://127.0.0.1:5003/api/init-rag",
            json={
                "openai_api_key": openai_api_key,
                "es_host": es_host,
                "es_port": es_port
            },
            timeout=30
        ).json()

        if kg_response.get("code") == 200 and rag_response.get("code") == 200:
            return jsonify({"code": 200, "message": "系统初始化成功", "data": None})
        return jsonify({
            "code": 500,
            "message": "系统初始化失败",
            "data": {"kg_response": kg_response, "rag_response": rag_response}
        })
    except Exception as e:
        return jsonify({"code": 500, "message": f"初始化失败: {str(e)}", "data": None})

@app.route('/api/health-aggregate', methods=['GET'])
def health_aggregate():
    """聚合健康检查：统一问答、KG、RAG"""
    def safe_get(url, timeout=5):
        try:
            r = requests.get(url, timeout=timeout)
            return r.json()
        except Exception as e:
            return {"code": 500, "message": str(e), "data": None}

    unified = safe_get("http://127.0.0.1:5001/api/health")
    kg = safe_get("http://127.0.0.1:5002/api/health")
    rag = safe_get("http://127.0.0.1:5003/api/health")

    return jsonify({
        "code": 200,
        "message": "ok",
        "data": {"unified": unified, "kg": kg, "rag": rag}
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=True)