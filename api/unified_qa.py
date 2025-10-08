# api/unified_qa.py
import os
import time
import json
import requests
from typing import Dict, Any, List
from flask import Flask, request, jsonify, redirect, url_for

app = Flask(__name__)

KG_URL = os.getenv("KG_API_URL", "http://127.0.0.1:5002")
RAG_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:5003")
INTENT_URL = os.getenv("INTENT_API_URL", "http://127.0.0.1:5004")
RAG_TIMEOUT = int(os.getenv("RAG_HTTP_TIMEOUT", "600"))

# 兼容已有的意图分类器（若存在则优先使用）
_intent_clf = None
try:
	from intent_classifier import classify_intent as _clf_func
	_intent_clf = _clf_func
except Exception:
	_intent_clf = None

def _fallback_intent(query: str) -> Dict[str, Any]:
	q = (query or "").lower()
	kg_keys = ["化学式", "硬度", "颜色", "晶系", "晶类", "共伴生", "属于", "关系", "节点"]
	rag_keys = ["用途", "应用", "简介", "是什么", "为什么", "特征", "影响"]
	both_keys = ["比较", "区别", "不同", "对比", "更", "差异"]

	if any(k in query for k in both_keys):
		return {"intent": "both", "confidence": 0.8}
	if any(k in query for k in kg_keys):
		return {"intent": "kg", "confidence": 0.75}
	if any(k in query for k in rag_keys):
		return {"intent": "rag", "confidence": 0.7}
	# 默认保守：先 KG，次 RAG
	return {"intent": "kg", "confidence": 0.6}

def classify(query: str) -> Dict[str, Any]:
	if _intent_clf:
		try:
			return _intent_clf(query)  # 要求返回 {"intent":"kg|rag|both", "confidence": float}
		except Exception:
			pass
	return _fallback_intent(query)

# 顶部常量
KG_TIMEOUT = int(os.getenv("KG_HTTP_TIMEOUT", "600"))
# 调用知识图谱
def call_kg(query: str, focus: str = "", max_iterations: int = 3) -> Dict[str, Any]:
	url = f"{KG_URL}/api/knowledge-graph"
	payload = {"query": query}
	if focus:
		payload["focus"] = focus
	if max_iterations:
		payload["max_iterations"] = max_iterations
	r = requests.post(url, json=payload, timeout=KG_TIMEOUT)
	r.raise_for_status()
	body = r.json()
	return body.get("data") or {}
# 调用rag
def call_rag(query: str, top_k: int = 3, similarity_threshold: float = 0.7) -> Dict[str, Any]:
	url = f"{RAG_URL}/api/rag"
	payload = {"query": query, "top_k": top_k, "similarity_threshold": similarity_threshold}
	r = requests.post(url, json=payload, timeout=RAG_TIMEOUT)
	r.raise_for_status()
	body = r.json()
	return body.get("data") or {}
# 调用意图分类
def call_intent(query: str, use_llm: bool = True) -> Dict[str, Any]:
	r = requests.post(f"{INTENT_URL}/api/intent-classify", json={"query": query, "use_llm": use_llm}, timeout=60)
	r.raise_for_status()
	body = r.json() or {}
	data = body.get("data") or {}
	plan = data.get("route_plan")
	if not plan:
		raise RuntimeError("intent service returned no route_plan")
	return plan

def summarize_with_llm(prompt: str) -> str:
	key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY", "")
	if not key:
		# 无密钥时直接返回截断版
		return prompt[:1200]
	# 兼容新旧 openai SDK
	try:
		from openai import OpenAI
		client = OpenAI(api_key=key, base_url="https://api.deepseek.com")
		resp = client.chat.completions.create(
			model="deepseek-chat",
			messages=[{"role": "user", "content": prompt}],
			temperature=0.5,
			max_tokens=800,
		)
		return resp.choices[0].message.content.strip()
	except Exception:
		try:
			import openai
			openai.api_key = key
			openai.base_url = "https://api.deepseek.com/v1"
			resp = openai.ChatCompletion.create(
				model="deepseek-chat",
				messages=[{"role": "user", "content": prompt}],
				temperature=0.5,
				max_tokens=800,
			)
			return resp["choices"][0]["message"]["content"].strip()
		except Exception:
			return prompt[:1200]

def integrate(query: str, kg_res: Dict[str, Any], rag_res: Dict[str, Any], summarize: bool = True) -> Dict[str, Any]:
	parts: List[str] = []
	if kg_res:
		ans = kg_res.get("answer") or ""
		parts.append(f"[知识图谱]\n{ans}")
	if rag_res:
		ans = rag_res.get("answer") or ""
		parts.append(f"[RAG]\n{ans}")

	evidence = []
	if kg_res:
		evidence.append({
			"type": "kg",
			"confidence": kg_res.get("confidence", 0.0),
			"reasoning_path": kg_res.get("reasoning_path", []),
			"knowledge_nodes": kg_res.get("knowledge_nodes", [])
		})
	if rag_res:
		evidence.append({
			"type": "rag",
			"confidence": rag_res.get("confidence", 0.0),
			"retrieval_success": rag_res.get("retrieval_success", False),
			"retrieval_count": rag_res.get("retrieval_count", 0),
			"retrieved_documents": rag_res.get("retrieved_documents", [])
		})

	joined = "\n\n".join(parts) if parts else "未获取到有效答案，请换个问法重试。"

	if summarize:
		prompt = f"""你是矿物学领域的专家。请基于不同数据源给出的回答，给出最终汇总结论，确保准确、简洁、可追溯。

问题：
{query}

多源回答（请综合）：
{joined}

要求：
- 优先使用知识图谱的结构化事实；用 RAG 文档补充背景与细节
- 如存在冲突，以知识图谱为准，并指出不确定处
- 给出2-4行简洁结论
"""
		final_answer = summarize_with_llm(prompt)
	else:
		final_answer = joined  # 关汇总时，直接返回拼接的子答案

	conf = max(kg_res.get("confidence", 0.0), rag_res.get("confidence", 0.0))

	return {
		"final_answer": final_answer,
		"answers": {
			"kg": kg_res,
			"rag": rag_res
		},
		"evidence": evidence,
		"confidence": conf
	}
@app.route('/api/unified-qa', methods=['POST'])
def unified_qa():
	data = request.get_json() or {}
	query = (data.get("query") or "").strip()
	if not query:
		return jsonify({"code": 400, "message": "query 不能为空", "data": None})

	# 可选参数
	focus = data.get("focus", "")
	route_mode = (data.get("route_mode") or "auto").lower()  # auto|kg|rag|both
	top_k = int(data.get("top_k", 3))
	similarity_threshold = float(data.get("similarity_threshold", 0.7))
	no_summarize = bool(data.get("no_summarize", False))  # 新增

	# 1) 意图分类/路由
	route_plan: Dict[str, Any] = {}
	if route_mode == "auto":
		try:
			route_plan = call_intent(query, use_llm=True)
		except Exception:
			route_plan = {
				"intent": "RAG_QUERY",
				"confidence": 0.6,
				"route": {"kg": False, "rag": True},
				"rag_plan": {
					"indices": ["wiki","baidu"],
					"aggregation": {"top_k": top_k}
				},
				"kg_plan": {}
			}
		do_run_kg = bool((route_plan.get("route") or {}).get("kg"))
		do_run_rag = bool((route_plan.get("route") or {}).get("rag"))
	else:
		do_run_kg = route_mode in ("kg","both")
		do_run_rag = route_mode in ("rag","both")

	# 2) 调用子系统
	kg_res, rag_res = {}, {}
	try:
		if do_run_kg:
			kg_res = call_kg(query, focus=focus, max_iterations=3)
	except Exception as e:
		kg_res = {"answer": f"KG调用失败: {e}", "confidence": 0.0}

	try:
		if do_run_rag:
			plan = route_plan.get("rag_plan") or {}
			# 新增：从请求体读取 indices
			req_indices = data.get("indices") or []
			if isinstance(req_indices, str):
				req_indices = [s.strip() for s in req_indices.split(",") if s.strip()]
			allow = {"wiki","baidu","nimrf"}
			req_indices = [i for i in req_indices if i in allow]

			# 优先：请求体 > 路由计划；非 auto 模式默认 wiki+baidu
			indices = req_indices or [i for i in (plan.get("indices") or []) if i in allow]
			if not indices and route_mode in ("rag","both"):
				indices = ["wiki","baidu","nimrf"]

			indices_csv = ",".join(indices) if indices else os.getenv("DENSE_INDEX", "wiki,baidu,nimrf")
			topk = int(((plan.get("aggregation") or {}).get("top_k")) or top_k)
			payload = {
				"query": query,
				"top_k": topk,
				"retriever_type": "dense",
				"dense_index": indices_csv
			}
			url = f"{RAG_URL}/api/rag"
			r = requests.post(url, json=payload, timeout=RAG_TIMEOUT)
			r.raise_for_status()
			body = r.json()
			rag_res = body.get("data") or {}
	except Exception as e:
		rag_res = {"answer": f"RAG调用失败: {e}", "confidence": 0.0}

	# 3) 结果整合 + 汇总（可关闭 summarize）
	final = integrate(query, kg_res, rag_res, summarize=not no_summarize)

	return jsonify({
		"code": 200,
		"message": "success",
		"data": {
			"route": {
				"mode": route_mode if route_mode != "auto" else route_plan.get("intent","auto"),
				"confidence": route_plan.get("confidence", 0.0) if route_mode == "auto" else 1.0,
				"plan": route_plan if route_mode == "auto" else {}
			},
			**final
		}
	})

@app.route('/api/health', methods=['GET'])
def health():
	return jsonify({
		"code": 200,
		"message": "unified qa ok",
		"data": {
			"service": "unified_qa",
			"port": 5001,
			"deps": {
				"kg": f"{KG_URL}/api/health",
				"rag": f"{RAG_URL}/api/health"
			}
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
			{"path": "/api/unified-qa", "method": "POST", "description": "统一问答接口（意图分类+路由+整合+汇总）"}
		]
	})

@app.route('/', methods=['GET'])
def index():
	return redirect(url_for('routes'), code=302)

if __name__ == '__main__':
	app.run(host='0.0.0.0', port=5001, debug=True)