import sys
import os
import json
from flask import Flask, request, jsonify, redirect, url_for
from typing import Dict, Any
from knowledge_graph.muti_agent import MineralQAAgents, FEW_SHOT_EXAMPLES, AGENT_PROMPTS
import traceback
import threading

# 添加知识图谱项目路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'knowledge_graph'))

# 导入原项目的类
try:
    from muti_agent import MineralQAAgents
except Exception as e:
    print(f"警告：无法导入MineralQAAgents类，将使用模拟模式: {e}")
    traceback.print_exc()
    MineralQAAgents = None

app = Flask(__name__)

class KnowledgeGraphAPI:
    def __init__(self):
        self.kg_system = None
        self._init_lock = threading.Lock()


    def initialize(self, openai_api_key: str, neo4j_uri: str, neo4j_user: str, neo4j_password: str):
        """初始化知识图谱系统"""
        try:
            if MineralQAAgents is None:
                # 模拟模式
                self.kg_system = {
                    "ready": True,
                    "neo4j_uri": neo4j_uri,
                    "neo4j_user": neo4j_user,
                    "mode": "mock"
                }
                print("知识图谱系统初始化成功（模拟模式）")
                return True
            
            # 真实模式
            self.kg_system = MineralQAAgents(
                openai_api_key=openai_api_key,
                neo4j_uri=neo4j_uri,
                neo4j_user=neo4j_user,
                neo4j_password=neo4j_password,
                agent_prompts=AGENT_PROMPTS,
                few_shot_examples=FEW_SHOT_EXAMPLES
            )
            print("知识图谱系统初始化成功（真实模式）")
            return True
            
        except Exception as e:
            print(f"知识图谱系统初始化失败: {e}")
            return False
    
    def answer_question(self, query: str, focus: str = "", max_iterations: int = 3) -> Dict[str, Any]:
        """回答问题"""
        if not self.kg_system:
            return {
                "answer": "知识图谱系统未初始化",
                "reasoning_path": [],
                "knowledge_nodes": [],
                "confidence": 0.0,
                "execution_time": 0.0
            }
        
        try:
            # 正确的模拟模式判断：kg_system 为 dict 且 mode == 'mock'
            if isinstance(self.kg_system, dict) and self.kg_system.get("mode") == "mock":
                return self._mock_answer(query, focus)
            else:
                # 真实模式 - 兼容不同方法名
                if hasattr(self.kg_system, 'answer_question'):
                    result = self.kg_system.answer_question(query, focus, max_iterations)
                    return self._format_real_result(result)
                elif hasattr(self.kg_system, 'process_question'):
                    result = self.kg_system.process_question(query)
                    return self._format_real_result(result)
                else:
                    raise AttributeError('未找到问答方法（answer_question/process_question）')
        except Exception as e:
            return {
                "answer": f"知识图谱查询失败: {str(e)}",
                "reasoning_path": [],
                "knowledge_nodes": [],
                "confidence": 0.0,
                "execution_time": 0.0
            }
    
    def _mock_answer(self, query: str, focus: str) -> Dict[str, Any]:
        """模拟答案"""
        return {
            "answer": f"基于知识图谱的回答: {query}",
            "reasoning_path": [
                {
                    "step": 1,
                    "agent": "决策智能体",
                    "result": "分析问题并生成推理路径"
                },
                {
                    "step": 2,
                    "agent": "执行智能体", 
                    "result": "执行Cypher查询并获取结果"
                },
                {
                    "step": 3,
                    "agent": "评估智能体",
                    "result": "评估结果并生成最终答案"
                }
            ],
            "knowledge_nodes": [
                {
                    "name": focus or "矿物",
                    "properties": {
                        "化学式": "示例化学式",
                        "硬度": "示例硬度",
                        "颜色": "示例颜色"
                    }
                }
            ],
            "confidence": 0.85,
            "execution_time": 1.2
        }

    def _auto_init_from_env(self):
        """当服务重启或未初始化时，尝试从环境变量自动初始化。"""
        # 双重检查+加锁，避免重复初始化
        if self.kg_system:
            return
        with self._init_lock:
            if self.kg_system:
                return
            openai_api_key = os.getenv("OPENAI_API_KEY", "") or os.getenv("DEEPSEEK_API_KEY", "")
            neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
            neo4j_user = os.getenv("NEO4J_USER", "neo4j")
            neo4j_password = os.getenv("NEO4J_PASSWORD", "neo4j")
            self.initialize(openai_api_key, neo4j_uri, neo4j_user, neo4j_password)
            # 若缺关键配置，可直接返回，不影响服务健康（保持懒加载）
            if not openai_api_key:
                return
		    # 实例化 MineralQAAgents（把 prompts 与 few-shot 传入）
            self.kg_system = MineralQAAgents(
                openai_api_key=openai_api_key,
                neo4j_uri=neo4j_uri,
                neo4j_user=neo4j_user,
                neo4j_password=neo4j_password,
                agent_prompts=AGENT_PROMPTS,
                few_shot_examples=FEW_SHOT_EXAMPLES
            )
    def _format_real_result(self, result):
        """格式化真实结果"""
        # 兼容返回值为原样字典
        if isinstance(result, dict):
            # 若为MineralQAAgents.process_question返回
            if {'success', 'result', 'iterations', 'natural_response'}.issubset(result.keys()):
                return {
                    "answer": result.get("natural_response"),
                    "reasoning_path": result.get("final_reasoning_path") or [],
                    "knowledge_nodes": result.get("result") or [],
                    "confidence": 0.8 if result.get("success") else 0.0,
                    "execution_time": 0.0
                }
            return result
        # 其他类型，做兜底
        return {
            "answer": str(result),
            "reasoning_path": [],
            "knowledge_nodes": [],
            "confidence": 0.8,
            "execution_time": 0.0
        }

    def _ensure_ready(self):
        if not self.kg_system:
            self._auto_init_from_env()
        return self.kg_system is not None

# 初始化知识图谱API
kg_api = KnowledgeGraphAPI()

@app.route('/api/health', methods=['GET'])
def health_check():
    """健康检查接口"""
    return jsonify({
        "code": 200,
        "message": "知识图谱API服务正常运行",
        "data": {
            "service": "knowledge_graph_api",
            "status": "healthy",
            "port": 5002,
            "kg_system_ready": kg_api.kg_system is not None,
            "prompts_loaded": getattr(kg_api, "prompts_loaded", False),
            "few_shot_counts": getattr(kg_api, "few_shot_counts", {})
        }
    })

@app.route('/api/routes', methods=['GET'])
def get_routes():
    """获取所有可用接口"""
    routes = [
        {
            "path": "/api/health",
            "method": "GET",
            "description": "健康检查"
        },
        {
            "path": "/api/init-kg",
            "method": "POST",
            "description": "初始化知识图谱系统"
        },
        {
            "path": "/api/knowledge-graph",
            "method": "POST",
            "description": "知识图谱问答"
        },
        {
            "path": "/api/routes",
            "method": "GET",
            "description": "获取所有接口"
        }
    ]
    
    return jsonify({
        "code": 200,
        "message": "success",
        "data": routes
    })

@app.route('/api/knowledge-graph', methods=['POST'])
def knowledge_graph_qa():
    """知识图谱问答接口"""
    try:
        data = request.get_json()
        query = data.get('query', '')
        focus = data.get('focus', '')
        max_iterations = data.get('max_iterations', 3)
        
        if not query:
            return jsonify({
                "code": 400,
                "message": "查询问题不能为空",
                "data": None
            })
        
        if not kg_api._ensure_ready():
            return jsonify({"code": 503, "message": "知识图谱系统未初始化", "data": None})

        # 调用知识图谱问答系统
        result = kg_api.answer_question(query, focus, max_iterations)
        
        return jsonify({
            "code": 200,
            "message": "success",
            "data": result
        })
        
    except Exception as e:
        return jsonify({
            "code": 500,
            "message": f"知识图谱查询失败: {str(e)}",
            "data": None
        })

@app.route('/api/init-kg', methods=['POST'])
def init_kg():
    """初始化知识图谱系统"""
    try:
        data = request.get_json()
        openai_api_key = data.get('openai_api_key', '')
        neo4j_uri = data.get('neo4j_uri', 'bolt://localhost:7687')
        neo4j_user = data.get('neo4j_user', 'neo4j')
        neo4j_password = data.get('neo4j_password', 'password')
        
        success = kg_api.initialize(openai_api_key, neo4j_uri, neo4j_user, neo4j_password)
        
        if success:
            return jsonify({
                "code": 200,
                "message": "知识图谱系统初始化成功",
                "data": None
            })
        else:
            return jsonify({
                "code": 500,
                "message": "知识图谱系统初始化失败",
                "data": None
            })
        
    except Exception as e:
        return jsonify({
            "code": 500,
            "message": f"初始化失败: {str(e)}",
            "data": None
        })

@app.route('/', methods=['GET'])
def index():
    return redirect(url_for('get_routes'), code=302)

@app.route('/favicon.ico')
def favicon():
    return ('', 204)



if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5002, debug=True)