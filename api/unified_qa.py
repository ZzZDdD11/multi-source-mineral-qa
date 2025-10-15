import os
import requests
from flask import Flask, request, jsonify, redirect, url_for
from typing import Dict, Any, List
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

app = Flask(__name__)

# --- 服务地址配置 ---
KG_URL = os.getenv("KG_API_URL", "http://127.0.0.1:5002")
RAG_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:5003")
INTENT_URL = os.getenv("INTENT_API_URL", "http://127.0.0.1:5004") 
RAG_TIMEOUT = int(os.getenv("RAG_HTTP_TIMEOUT", "600"))
KG_TIMEOUT = int(os.getenv("KG_HTTP_TIMEOUT", "600"))

# --- API 调用函数 (保持不变) ---
def call_kg(query: str, **kwargs) -> Dict[str, Any]:
    url = f"{KG_URL}/api/knowledge-graph"
    payload = {"query": query, **kwargs}
    r = requests.post(url, json=payload, timeout=KG_TIMEOUT)
    r.raise_for_status()
    return r.json().get("data") or {}

def call_rag(query: str, **kwargs) -> Dict[str, Any]:
    url = f"{RAG_URL}/api/rag"
    payload = {"query": query, **kwargs}
    r = requests.post(url, json=payload, timeout=RAG_TIMEOUT)
    r.raise_for_status()
    return r.json().get("data") or {}
    
def call_intent(query: str, **kwargs) -> Dict[str, Any]:
    url = f"{INTENT_URL}/api/intent-classify"
    payload = {"query": query, **kwargs}
    r = requests.post(url, json=payload, timeout=60)
    r.raise_for_status()
    return r.json() or {}

def summarize_with_llm(prompt: str) -> str:
    # 自动识别：优先 DeepSeek，其次 OpenAI
    key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    if not key:
        return prompt[:1200]

    base_url = os.getenv("ROUTER_API_BASE")
    if not base_url and os.getenv("DEEPSEEK_API_KEY"):
        base_url = "https://api.deepseek.com"

    model = os.getenv("ROUTER_MODEL") or ("deepseek-chat" if (base_url or "").startswith("https://api.deepseek.com") else "gpt-3.5-turbo")

    try:
        from openai import OpenAI
        client_kwargs = {"api_key": key}
        if base_url:
            client_kwargs["base_url"] = base_url
        client = OpenAI(**client_kwargs)
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
            max_tokens=800,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        print(f"summarize failed: {e}")
        return prompt[:1200]


def verify_consistency(kg_res: dict, rag_res: dict) -> dict:
    """
    使用“量化指标优先，LLM补充”的逻辑来校验KG和RAG的一致性。
    """
    # 1. 从KG结果中提取核心事实（例如：'矿物-属性-值' 的字符串列表）
    kg_facts = []
    knowledge_nodes = kg_res.get("knowledge_nodes", [])
    for node in knowledge_nodes:
        entity = node.get("entity") or node.get("mineral", "")
        if not entity:
            continue
        for prop, value in node.get("properties", {}).items():
            if prop not in ["entity", "mineral"] and value:
                kg_facts.append(f"{entity}的{prop}是{value}")

    # 2. RAG结果的文本内容
    rag_text = rag_res.get("answer", "")
    if not kg_facts or not rag_text:
        return {"result": "COMPLEMENTARY", "reason": "信息源之一为空，视为互补。"}

    # 3. 自动量化校验
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    # 将所有KG事实连接起来与RAG文本进行比较
    kg_facts_text = "。".join(kg_facts)
    scores = scorer.score(kg_facts_text, rag_text)
    rouge_l_f1 = scores['rougeL'].fmeasure
    
    # 使用BLEU分数来评估KG事实在RAG文本中的体现程度
    bleu_score = 0.0
    if kg_facts and rag_text:
        # 使用字符级分词进行BLEU计算
        rag_tokens = list(rag_text)
        kg_facts_tokens = [list(fact) for fact in kg_facts]
        smoothing = SmoothingFunction().method1
        # sentence_bleu 可能会因为candidate太短而报错，加上try-except
        try:
            bleu_score = sentence_bleu(kg_facts_tokens, rag_tokens, smoothing_function=smoothing)
        except ZeroDivisionError:
            bleu_score = 0.0

    # 4. 根据阈值判断
    # 阈值可以根据实验微调。BLEU分数通常比ROUGE低，所以阈值设置得相对宽松。
    if rouge_l_f1 > 0.7 and bleu_score > 0.5:
        return {"result": "CONSISTENT", "reason": f"量化指标通过 (ROUGE-L: {rouge_l_f1:.2f}, BLEU: {bleu_score:.2f})"}
    elif rouge_l_f1 < 0.4 and bleu_score < 0.2:
        return {"result": "CONFLICT", "reason": f"量化指标显示冲突 (ROUGE-L: {rouge_l_f1:.2f}, BLEU: {bleu_score:.2f})"}
    else:
        # 5. 模糊区间，调用LLM进行深度判定 (此处为示意，实际需调用LLM)
        # return call_llm_for_adjudication(kg_facts_text, rag_text)
        return {"result": "AMBIGUOUS", "reason": f"量化指标位于模糊区间 (ROUGE-L: {rouge_l_f1:.2f}, BLEU: {bleu_score:.2f})，需LLM仲裁。"}


def integrate(query: str, kg_res: Dict[str, Any], rag_res: Dict[str, Any], weights: Dict[str, float], summarize: bool = True) -> Dict[str, Any]:
    parts: List[str] = []
    evidence: List[Dict[str, Any]] = []
    
    kg_w_str = f" (KG 权重: {weights.get('kg', 0.5):.0%})"
    rag_w_str = f" (RAG 权重: {weights.get('rag', 0.5):.0%})"
    
    # 仅当KG返回了有效答案时，才处理它的结果
    # 在 integrate 内，生成 kg_answer 后，追加节点名称清单
    kg_answer = kg_res.get("answer") if isinstance(kg_res, dict) else None
    if kg_answer:
        knodes = kg_res.get("knowledge_nodes", []) if isinstance(kg_res, dict) else []
        names = []
        for n in (knodes or []):
            if not isinstance(n, dict):
                continue
            name = n.get("name") or n.get("中文名") or n.get("mineral") or n.get("title")
            if not name:
                props = n.get("properties") if isinstance(n.get("properties"), dict) else {}
                name = props.get("中文名") or props.get("name") or props.get("矿物")
            if not name and ("crystal_system" in n or "crystal_class" in n):
                cs = n.get("crystal_system") or ""
                cc = n.get("crystal_class") or ""
                pair = "，".join([s for s in [f"晶系:{cs}" if cs else "", f"晶类:{cc}" if cc else ""] if s])
                name = pair or None
            if name:
                names.append(str(name))
        if names:
            nodes_str = "，".join(names[:5])
            kg_answer = f"（KG检索到的实体：[ {nodes_str} ]）\n{kg_answer}"
        else:
            kg_answer = f"KG未检索到实体\n {kg_answer}"
        parts.append(f"[知识图谱{kg_w_str}]\n{kg_answer}")
        evidence.append({
            "type": "kg", "confidence": kg_res.get("confidence", 0.0),
            "reasoning_path": kg_res.get("reasoning_path", []),
            "knowledge_nodes": kg_res.get("knowledge_nodes", [])
        })

    # 仅当RAG返回了有效答案时，才处理它的结果
    rag_answer = rag_res.get("answer") if isinstance(rag_res, dict) else None
    if rag_answer:
        # 追加RAG 检索提示（成功|失败）
        docs = rag_res.get("retrieved_documents", [])
        # --- 修正：优先使用 retrieval_count 字段 ---
        succ = rag_res.get("retrieval_success", False)
        cnt = int(rag_res.get("retrieval_count", 0) or len(docs))

        if succ and cnt > 0:
            rag_answer = f"{rag_answer}\n (RAG检索：成功， {cnt}条)"
        else:
            rag_answer = f"{rag_answer}\n (RAG检索失败：未检索到文档)"

        parts.append(f"[RAG{rag_w_str}]\n{rag_answer}")
        evidence.append({
            "type": "rag", "confidence": rag_res.get("confidence", 0.0),
            "retrieval_success": rag_res.get("retrieval_success", False),
            "retrieved_documents": rag_res.get("retrieved_documents", [])
        })

    if not parts:
        joined = "所有数据源均未能提供有效答案，请尝试更换问法。"
    else:
        joined = "\n\n".join(parts)

    final_answer = joined
    consistency_check = None  # 初始化
    # 只有在 summarize 为 True，并且 KG 和 RAG 都返回了有效答案时，才进行一致性校验和动态融合
    if summarize and kg_res.get("answer") and rag_res.get("answer"):
            # 核心改造点：先进行一致性校验
            consistency_check = verify_consistency(kg_res, rag_res)
            consistency_result = consistency_check["result"]
            consistency_reason = consistency_check["reason"]
            print(f"[一致性校验] 查询: '{query[:30]}...' | 校验结果: {consistency_result} | 判定依据: {consistency_reason}")

            instruction = ""
            # 根据一致性结果动态生成指令
            if consistency_result == "CONSISTENT":
                instruction = "请将知识图谱（KG）的结构化事实与RAG的文本描述进行顺畅融合，它们在核心事实上是一致的，请形成一个全面且连贯的答案。"
            elif consistency_result == "COMPLEMENTARY":
                instruction = "知识图谱（KG）和RAG提供了互补的信息，请将它们整合在一起，为用户提供一个完整视图。"
            elif consistency_result == "CONFLICT":
                instruction = "检测到知识图谱（KG）和RAG的信息存在冲突。请优先采信知识图谱（KG）中的核心属性信息，并使用RAG的内容作为补充性上下文，同时可以在答案中指出可能存在的信息差异。"
            else: # AMBIGUOUS - 模糊情况，也让LLM优先KG
                instruction = "KG和RAG的信息可能存在细微差异。请以知识图谱（KG）的结构化事实为基准，审慎地融合RAG的描述，形成一个客观的答案。"
            
            prompt = f"""你是矿物学领域的专家。请基于以下信息，给出最终汇总结论。
            问题：{query}
            融合指令：{instruction} (内部校验原因: {consistency_reason})
            可用信息：{joined}
            要求：- 严格遵循融合指令进行信息融合。
            - 答案需清晰、准确，并可标注信息来源（如 "(来源: KG)"）。
            """
            final_answer = summarize_with_llm(prompt)
    elif summarize:
        # 如果需要总结，但只有一个源有答案，就使用一个简单的总结指令
        prompt = f"""你是矿物学领域的专家。请基于以下信息，清晰地总结并回答问题。
        问题：{query}
        可用信息：{joined}
        """
        final_answer = summarize_with_llm(prompt)


    conf = max(kg_res.get("confidence", 0.0), rag_res.get("confidence", 0.0))

    return {
        "final_answer": final_answer,
        "answers": {"kg": kg_res, "rag": rag_res},
        "evidence": evidence,
        "confidence": conf,
        "consistency_check": consistency_check
    }

# --- 路由逻辑 (保持不变) ---
@app.route('/api/unified-qa', methods=['POST'])
def unified_qa():
    data = request.get_json() or {}
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"code": 400, "message": "query 不能为空", "data": None})

    # 兼容旧参数名 'mode'，并将 kg_only/rag_only/hybrid 映射为内部路由值
    route_mode_raw = (data.get("route_mode") or data.get("mode") or "auto").lower()
    route_mode = {
        "kg_only": "kg",
        "rag_only": "rag",
        "hybrid": "both",
        "both": "both",
        "kg": "kg",
        "rag": "rag",
        "auto": "auto",
    }.get(route_mode_raw, "auto")
    no_summarize = bool(data.get("no_summarize", False))

    # 读取（可选）RAG 检索参数，便于透传给 RAG 服务
    retriever_type = (data.get("retriever_type") or os.getenv("RETRIEVER_TYPE") or "hybrid").lower()
    dense_index = data.get("dense_index") or os.getenv("DENSE_INDEX") or "wiki,baidu,nimrf"
    top_k = int(data.get("top_k", 3))

    do_run_kg, do_run_rag = False, False
    route_plan = {}
    
# ... 在 unified_qa 函数中 ...
    if route_mode == "auto":
        try:
            intent_response = call_intent(query)
            route_plan = intent_response.get("data") or {}
            
            # --- 修正开始 ---
            # 新的意图服务会把最终计划放在 route_plan 键里
            final_plan = route_plan.get("route_plan", {})
            
            # 从最终计划中获取路由指令
            route_instructions = final_plan.get("route", {})
            do_run_kg = route_instructions.get("kg", False)
            do_run_rag = route_instructions.get("rag", False)
            
            # 从最终计划中获取 RAG 的具体配置
            rag_specific_plan = final_plan.get("rag_plan", {})
            if isinstance(rag_specific_plan, dict):
                retriever_type = rag_specific_plan.get("retriever_type", retriever_type)
                indices = rag_specific_plan.get("indices", [])
                if indices and isinstance(indices, list):
                    dense_index = ",".join(indices)
            # --- 修正结束 ---

        except Exception as e:
            print(f"Intent call failed: {e}, falling back to 'both'")
            do_run_kg, do_run_rag = True, True
    else:
# ... 函数其余部分保持不变 ...
        do_run_kg = route_mode in ("kg", "both")
        do_run_rag = route_mode in ("rag", "both")

   # ... 在 unified_qa 函数中, do_run_rag/kg 判断之后 ...

    kg_res, rag_res = {}, {}
    # 若为混合类并存在子查询拆解，优先使用子查询（kg_query/rag_query）
    try:
        rp = route_plan or {}
        inner = (rp.get("route_plan") or {}) if isinstance(rp, dict) else {}
        if not isinstance(inner, dict): inner = {}
        decomp = inner.get("decomposition") or rp.get("decomposition") or {}
        if not isinstance(decomp, dict): decomp = {}
    except Exception:
        decomp = {}
    kg_query = (decomp.get("kg_query") or query).strip() if isinstance(decomp, dict) else query
    rag_query = (decomp.get("rag_query") or query).strip() if isinstance(decomp, dict) else query

    # --- 并行执行 KG 和 RAG 调用 ---
    from concurrent.futures import ThreadPoolExecutor, as_completed

    if do_run_kg and do_run_rag:
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_to_service = {
                executor.submit(call_kg, kg_query): "kg",
                executor.submit(call_rag, rag_query, retriever_type=retriever_type, dense_index=dense_index, top_k=top_k): "rag"
            }
            for future in as_completed(future_to_service):
                service_name = future_to_service[future]
                try:
                    if service_name == "kg":
                        kg_res = future.result()
                    else:
                        rag_res = future.result()
                except Exception as e:
                    error_message = f"调用失败: {e}"
                    if service_name == "kg":
                        kg_res = {"answer": f"KG{error_message}", "confidence": 0.0}
                    else:
                        rag_res = {"answer": f"RAG{error_message}", "confidence": 0.0}
    elif do_run_kg:
        try:
            kg_res = call_kg(kg_query)
        except Exception as e:
            kg_res = {"answer": f"KG调用失败: {e}", "confidence": 0.0}
    elif do_run_rag:
        try:
            rag_res = call_rag(
                rag_query,
                retriever_type=retriever_type,
                dense_index=dense_index,
                top_k=top_k
            )
        except Exception as e:
            rag_res = {"answer": f"RAG调用失败: {e}", "confidence": 0.0}

    # --- 获取权重 ---
    final_plan = route_plan.get("route_plan", {})
    weights = final_plan.get("weights", {"kg": 0.5, "rag": 0.5})

    final = integrate(query, kg_res, rag_res, weights=weights, summarize=not no_summarize)

    return jsonify({
        "code": 200, "message": "success",
        "data": {
            "route": {
                "mode": route_mode if route_mode != "auto" else route_plan.get("intent", "auto"),
                "plan": route_plan if route_mode == "auto" else {}
            },
            **final
        }
    })

# --- 其他路由 (保持不变) ---
@app.route('/', methods=['GET'])
def index():
    return "Unified QA Service is running."

if __name__ == '__main__':
    # 注意：确保端口与你的环境一致
    app.run(host='0.0.0.0', port=5001, debug=True)

