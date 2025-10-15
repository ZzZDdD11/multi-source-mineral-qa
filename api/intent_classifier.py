import os
import re
import json
from typing import Dict, List, Optional, Any
import logging
from dataclasses import dataclass
from flask import Flask, request, jsonify
from dotenv import load_dotenv

# 在所有常量读取之前，加载 .env 文件
# 这会把 .env 文件中的变量加载到环境变量中
load_dotenv()

app = Flask(__name__)

# -----------------------------
# 日志器
# -----------------------------
LOGGER = logging.getLogger("intent.router")
if not LOGGER.handlers:
    logging.basicConfig(level=logging.INFO)

def _brief(obj: Any, max_len: int = 300) -> str:
    try:
        s = json.dumps(obj, ensure_ascii=False)
        return s if len(s) <= max_len else s[:max_len] + "..."
    except Exception:
        s = str(obj)
        return s if len(s) <= max_len else s[:max_len] + "..."

# -----------------------------
# 配置与常量
# -----------------------------
ROUTER_MODEL = os.getenv("ROUTER_MODEL", "deepseek-chat")
ROUTER_API_BASE = os.getenv("ROUTER_API_BASE")  # 例如: https://api.deepseek.com 或 https://api.openai.com
OPENAI_API_KEY = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
ROUTER_TIMEOUT = int(os.getenv("ROUTER_TIMEOUT", "20"))
ROUTER_MAX_RETRIES = int(os.getenv("ROUTER_MAX_RETRIES", "1"))

# 统一路由提示词（精简版）
ROUTER_PROMPT_TEMPLATE = """
你的角色：地质领域多源检索路由智能体（KG + RAG）。只输出严格 JSON（无多余文本）。
可用知识源：
- KG（结构化事实/关系/多跳）：节点标签 Mineral、晶系晶类、矿物类别；关系 晶系、晶类、分类、共伴生、属于。
- RAG（非结构化文档）：wiki、baidu（百科）、nimrf（岩矿平台/博物馆标本）、baidu_qa（问答）。

路由要点：
- 实体属性/关系/集合枚举/路径 → KG
- 解释/方法/流程/对比/应用/为什么/如何 → RAG
- 同时需要“结构化事实 + 文本解释/背景” → HYBRID
- 产地/保存单位/馆藏/标本 → RAG 中加入 nimrf
- 不确定 → AMBIGUOUS；超出领域 → OUT_OF_SCOPE；闲聊 → CHITCHAT

同义词：共伴生~伴生/共生；晶系~晶体系统；外文名~英文名；分类~矿物类别；鉴别~区分/区别/对比/识别

输出严格 JSON（键名固定，中文值优先）：
{
  "intent": "KG_QUERY | RAG_QUERY | HYBRID_QUERY | CHITCHAT | AMBIGUOUS | OUT_OF_SCOPE",
  "confidence": 0.0-1.0,
  "entities": [
    {"text":"...", "type":"Mineral|晶系晶类|矿物类别|Unknown", "canonical":"可选"}
  ],
  "slots": {
    "attribute": ["晶系","晶类","分类","共伴生","化学式","用途","产地","保存单位","别名","外文名","CAS"],
    "relation": "可选",
    "comparands": ["矿物A","矿物B"],
    "constraints": {"region":"","time":""}
  },
  "route": {"kg": true/false, "rag": true/false},
  "rag_plan": {
    "indices": ["wiki","baidu","nimrf","baidu_qa"],
    "subqueries": [
      {"q":"原始/改写查询1（含同义词/别名/外文名/化学式）", "lang":"zh"},
      {"q":"必要时的英文/外文名/化学式检索", "lang":"en"}
    ],
    "per_index_hints": [
      {"index":"wiki","boost":["化学式","晶系","用途","分类","分布","CAS","别名","外文名"]},
      {"index":"baidu","boost":["定义","来源","应用","学科"]},
      {"index":"nimrf","boost":["产地","保存单位","主要用途","矿物分类","博物馆","标本"]},
      {"index":"baidu_qa","boost":["如何","为什么","区别","对比","方法","注意事项"]}
    ],
    "aggregation": {"strategy":"RRF","per_index_k": 10, "top_k": 5},
    "rerank": {"use": true, "method": "cross-encoder", "note": "对前20-50条重排"}
  },
  "kg_plan": {
    "task": "attribute_query | relation_query | path_query",
    "targets": [{"label":"Mineral","name":"..."}],
    "hints": {"relations":["晶系","晶类","分类","共伴生","属于"]},
    "fallbacks": ["别名/模糊匹配", "一跳扩展", "上/下位层级放宽"]
  },
  "reason": "简述路由依据（关键词/结构化诉求/解释诉求/是否涉及馆藏产地等）"
}

用户问题：{query}
"""

# 针对混合类（HYBRID_QUERY）的拆解提示词：输出属性子查询（路由KG）与语义子查询（路由RAG）
DECOMP_PROMPT_TEMPLATE = """
你的角色：矿物领域查询拆解智能体。仅输出严格 JSON（无多余文本）。

任务：将原始查询拆解为两个子查询：
- kg_query：仅包含适合知识图谱（KG）的结构化属性诉求（如 晶系/晶类/分类/共伴生/属于/化学式 等），保留矿物关键词；禁止包含“硬度/用途/产地/保存单位/描述性短语”。
- rag_query：仅包含适合 RAG 的语义诉求（如 硬度/用途/形成/描述/产地/保存单位 等），保留矿物关键词；禁止包含 KG 结构化关系词。

输出严格 JSON：
{
  "kg_query": "...",
  "rag_query": "..."
}

示例：
原始：“三斜晶系、硬度 3-4 的硫化物矿物是什么？”
{
  "kg_query": "三斜晶系的硫化物矿物有哪些？",
  "rag_query": "硬度3-4的矿物是什么？"
}

原始查询：{query}
"""

# -----------------------------
# 数据结构
# -----------------------------
@dataclass
class IntentResult:
    intent_type: str
    confidence: float
    api_calls: List[Dict]
    reasoning: str
    route_plan: Dict

# -----------------------------
# LLM 调用（新 SDK）
# -----------------------------
def _call_llm_router(prompt: str) -> str:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY/DEEPSEEK_API_KEY 未设置")

    messages = [{"role": "user", "content": prompt}]
    # 若未显式设置 ROUTER_API_BASE，且使用 DeepSeek Key，则默认走 DeepSeek
    base = ROUTER_API_BASE or ("https://api.deepseek.com" if os.getenv("DEEPSEEK_API_KEY") else None)

    from openai import OpenAI  # type: ignore
    # 首选：按 base（DeepSeek/OpenAI 兼容）
    def _try_call(_base: Optional[str], _model: str, use_json_mode: bool) -> str:
        client_kwargs: Dict[str, Any] = {"api_key": OPENAI_API_KEY, "max_retries": ROUTER_MAX_RETRIES}
        if _base:
            client_kwargs["base_url"] = _base
        client = OpenAI(**client_kwargs)
        kwargs: Dict[str, Any] = {
            "model": _model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 800,
            "timeout": ROUTER_TIMEOUT,
        }
        if use_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = client.chat.completions.create(**kwargs)
        return (resp.choices[0].message.content or "").strip()

    # 尝试顺序：base(可能是 DeepSeek)->base(不开 JSON 模式)->OpenAI 官方->OpenAI(不开 JSON 模式)
    last_err: Optional[Exception] = None
    try:
        return _try_call(base, ROUTER_MODEL, True)
    except Exception as e:
        last_err = e
        try:
            return _try_call(base, ROUTER_MODEL, False)
        except Exception as e2:
            last_err = e2
            # 若已有 OPENAI_API_KEY 且 base 不是 OpenAI，尝试官方 OpenAI
            try:
                return _try_call("https://api.openai.com", os.getenv("ROUTER_MODEL_FALLBACK", "gpt-3.5-turbo"), True)
            except Exception as e3:
                last_err = e3
                try:
                    return _try_call("https://api.openai.com", os.getenv("ROUTER_MODEL_FALLBACK", "gpt-3.5-turbo"), False)
                except Exception as e4:
                    last_err = e4
    raise RuntimeError(f"LLM 路由调用失败：{last_err}")

def _extract_json(text: str) -> Dict:
    """
    从 LLM 输出中安全提取 JSON（容错：包含多余文本、换行、代码块等）。
    """
    if not text:
        return {}
    # 处理代码块包裹与噪声，提取最大花括号 JSON
    fence = re.search(r"```[\s\S]*?```", text)
    if fence:
        text = fence.group(0).strip('`')
    m = re.search(r"\{[\s\S]*\}", text, re.DOTALL)
    if not m:
        # 若缺少起始花括号但包含键名，尝试补齐
        if '"intent"' in text or '"route"' in text:
            text = "{" + text + "}"
            m = re.search(r"\{[\s\S]*\}", text, re.DOTALL)
            if not m:
                return {}
        else:
            return {}
    raw = m.group(0)
    # 去除可能的尾逗号等常见问题
    try:
        return json.loads(raw)
    except Exception:
        # 简单修复：去除控制字符、替换单行注释（若有）
        cleaned = re.sub(r"//.*", "", raw)
        cleaned = cleaned.replace("\t", " ").replace("\r", "").strip()
        try:
            return json.loads(cleaned)
        except Exception:
            return {}

# -----------------------------
# 规则兜底（无 LLM 或 LLM 失败）
# -----------------------------
# 精确对齐我们的 KG 关系类型与实体类型
KG_RELATIONS = ["晶系","晶类","分类","共伴生","属于"]
KG_LABELS = ["Mineral","晶系晶类","矿物类别"]
# 对比/方法/意图词（供 classify_intent() 与 _rule_route() 共用）
CMP_KEYS = ["区别","比较","不同","差异","相同","相似","鉴别","对比","如何","为什么","怎么","怎样"]

# 馆藏/产地类（供 _rule_route() 提示 RAG 索引）
NIMRF_KEYS = ["产地","保存单位","博物馆","馆藏","标本"]
# 用于意图判定的 KG 关键词（含常见同义/别名）
KG_KEYS = [
    "晶系","晶体系统",
    "晶类",
    "分类","矿物类别","门","纲","目","科","属","种",
    "共伴生","伴生","共生",
    "属于","从属","上位","is_a"
]

# RAG 负责非结构化语义与数值类（不在我们 KG 关系中的信息）
RAG_KEYS = [
    "硬度","比重","密度","颜色","光泽","解理","折射率",
    "产地","保存单位","博物馆","馆藏","用途","应用","形成","描述","介绍","概述","分布","历史"
]
def _rule_route(query: str) -> Dict:
    q = query.strip()

    kg_score = sum(1 for k in KG_KEYS if k in q)
    rag_score = sum(1 for k in RAG_KEYS if k in q)
    # 对比/方法/问句类
    # 使用全局 CMP_KEYS
    cmp_score = sum(1 for k in CMP_KEYS if k in q)
    # 馆藏/产地类（用于 RAG 索引提示）
    nimrf_hit = any(k in q for k in NIMRF_KEYS)

    if kg_score > 0 and rag_score > 0:
        intent = "HYBRID_QUERY"
    elif kg_score > 0:
        intent = "KG_QUERY"
    else:
        intent = "RAG_QUERY"

    if len(q) <= 2:
        intent = "AMBIGUOUS"
    elif cmp_score > 0 and intent != "HYBRID_QUERY":
        intent = "RAG_QUERY"
    # 后续 route / rag_plan 构造保持不变（或将 RAG indices 调为 fused_summary）
    # 路由
    route = {"kg": intent in ["KG_QUERY", "HYBRID_QUERY"], "rag": intent in ["RAG_QUERY", "HYBRID_QUERY"]}
    if intent == "KG_QUERY":
        route = {"kg": True, "rag": False}
    if intent == "RAG_QUERY":
        route = {"kg": False, "rag": True}

    # --- 动态权重分配 ---
    if intent == "KG_QUERY":
        weights = {"kg": 0.6, "rag": 0.4}
    elif intent == "RAG_QUERY":
        weights = {"kg": 0.4, "rag": 0.6}
    else: # HYBRID_QUERY or others
        weights = {"kg": 0.5, "rag": 0.5}

    # RAG indices
    indices = ["fused_summary"]  

    rag_plan = {
        "indices": indices,
        "subqueries": [{"q": q, "lang": "zh"}],
        "per_index_hints": [],
        "aggregation": {"strategy": "RRF", "per_index_k": 10, "top_k": 5},
        "rerank": {"use": True, "method": "cross-encoder", "note": "对前20-50条重排"}
    } if indices else {
        "indices": [],
        "subqueries": [],
        "per_index_hints": [],
        "aggregation": {"strategy": "RRF", "per_index_k": 0, "top_k": 0},
        "rerank": {"use": False, "method": "cross-encoder"}
    }

    kg_plan = {
        "task": "attribute_query",
        "targets": [],
        "hints": {"relations": ["晶系", "晶类", "分类", "共伴生", "属于"]},
        "fallbacks": ["别名/模糊匹配", "一跳扩展", "上/下位层级放宽"]
    } if intent == "KG_QUERY" else {"task": "", "targets": [], "hints": {}, "fallbacks": []}

    reason = []
    if cmp_score > 0: reason.append("包含对比/方法关键词")
    if kg_score > 0: reason.append("存在结构化属性诉求")
    if nimrf_hit: reason.append("涉及产地/保存单位/馆藏")
    if not reason: reason.append("默认策略")
    confidence = min(0.9, max(0.5, (kg_score + rag_score + cmp_score) / 3.0))

    return {
        "intent": intent,
        "confidence": round(confidence, 3),
        "entities": [],
        "slots": {"attribute": [], "relation": "", "comparands": [], "constraints": {}},
        "route": route,
        "weights": weights, # <-- 新增权重字段
        "rag_plan": rag_plan,
        "kg_plan": kg_plan,
        "reason": "；".join(reason)
    }

# -----------------------------
# HM-RAG 适配：分解必要性 & 高级拆解 Prompt
# -----------------------------
NECESSITY_PROMPT_TEMPLATE = """
任务：判断矿物查询的意图数量（单意图/混合意图）。\n\n定义：\n1) 单意图查询：仅需一种数据源即可回答：\n   - KG数据源：结构化关系诉求（晶系/晶类/分类/共伴生/属于）\n   - RAG数据源：描述性诉求（颜色/硬度/光泽/解理/断口/形态/产地/用途）\n2) 混合意图查询：同时包含 KG 术语 与 RAG 术语，单一数据源无法完整回答。\n\n输入查询：{query}\n\n只输出严格 JSON：\n{{\n  \"decomposition\": \"单意图\" | \"混合意图\"\n}}
"""

DECOMP_ADV_PROMPT_TEMPLATE = """
任务：将矿物混合意图查询拆解为两个子查询，并标注数据源与权重。\n规则：\n- 输出 2 个子查询：\n  1) 属性子查询：仅含 KG 术语（晶系/晶类/分类/共伴生/属于），data_source=KG\n  2) 语义子查询：仅含 RAG 术语（颜色/硬度/光泽/解理/断口/形态/产地/用途），data_source=RAG\n- 保留原查询核心术语（矿物名、属性关键词）。\n- 权重：混合类 -> KG 50%，RAG 50%。\n\n输入查询：{query}\n\n严格 JSON 输出：\n{{\n  \"intent_type\": \"混合类\",\n  \"sub_queries\": [\n    {{\n      \"query\": \"...\",\n      \"data_source\": \"KG\",\n      \"weight\": \"50%\"\n    }},\n    {{\n      \"query\": \"...\",\n      \"data_source\": \"RAG\",\n      \"weight\": \"50%\"\n    }}\n  ],\n  \"keywords\": \"...\"\n}}
"""

def _validate_subqueries(subqs: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """确保 KG 子查询至少包含 KG_KEYS 中一个；RAG 子查询至少包含 RAG_KEYS 中一个。失败则原样返回，交由规则兜底层处理。"""
    out: List[Dict[str, str]] = []
    try:
        for sq in subqs:
            q = (sq.get("query") or "").strip()
            ds = (sq.get("data_source") or "").upper()
            if not q or ds not in ("KG","RAG"):
                out.append(sq); continue
            if ds == "KG":
                ok = any(k in q for k in KG_KEYS)
            else:
                ok = any(k in q for k in RAG_KEYS)
            out.append(sq if ok else sq)
    except Exception:
        return subqs
    return out

def _rule_decompose(query: str) -> Dict[str, str]:
    """无 LLM 情况的简易拆解：提取 KG/RAG 关键词，保留共同部分，构造子查询。"""
    q = (query or "").strip()
    # 提取所有命中的 KG/RAG 关键词
    kg_hits = sorted(list(set([k for k in KG_KEYS if k in q])), key=len, reverse=True)
    rag_hits = sorted(list(set([k for k in RAG_KEYS if k in q])), key=len, reverse=True)

    # 提取非关键词部分（可能是实体名）
    non_kw_text = q
    for k in kg_hits + rag_hits:
        non_kw_text = non_kw_text.replace(k, "")
    non_kw_text = non_kw_text.strip("、，。的？,.;? ")

    kg_q = f"{non_kw_text} 的 {', '.join(kg_hits)} 是什么？" if kg_hits else ""
    rag_q = f"{non_kw_text} 的 {', '.join(rag_hits)} 是什么？" if rag_hits else ""

    # 如果只有一方有关键词，另一方也带上实体
    if kg_q and not rag_q:
        rag_q = f"介绍一下 {non_kw_text}"
    if rag_q and not kg_q:
        kg_q = f"查询 {non_kw_text} 的基本属性"

    return {"kg_query": kg_q, "rag_query": rag_q}

# -----------------------------
# 分类器
# -----------------------------
class IntentClassifier:
    def __init__(self, openai_api_key: Optional[str] = None):
        self.openai_api_key = openai_api_key or OPENAI_API_KEY

    def classify_intent(self, query: str, context: Optional[str] = None, use_llm: bool = True) -> IntentResult:
        """
        先尝试 LLM（提示词）路由，失败则回退到规则路由。
        返回：
          - intent_type: 为了兼容旧接口，映射为 fact/description/comparison 三类之一
          - confidence/api_calls/reasoning: 兼容旧接口
          - route_plan: 统一 JSON，可直接用于执行器
        """
        route_plan: Dict = {}
        llm_error: Optional[str] = None
        LOGGER.info("[意图分类] 收到查询: %s", query)

        # 先尝试：混合意图必要性判断 + 高级拆解（HM-RAG 适配）
        if use_llm and self.openai_api_key:
            try:
                nec_prompt = NECESSITY_PROMPT_TEMPLATE.format(query=query.strip())
                nec_text = _call_llm_router(nec_prompt)
                nec_obj = _extract_json(nec_text)
                if isinstance(nec_obj, dict) and (nec_obj.get("decomposition") == "混合意图"):
                    # 直接做高级拆解
                    d_prompt = DECOMP_ADV_PROMPT_TEMPLATE.format(query=query.strip())
                    d_text = _call_llm_router(d_prompt)
                    d_obj = _extract_json(d_text)
                    subqs = d_obj.get("sub_queries") if isinstance(d_obj, dict) else []
                    subqs = _validate_subqueries(subqs if isinstance(subqs, list) else [])
                    kg_q, rag_q = "", ""
                    for sq in subqs:
                        ds = (sq.get("data_source") or "").upper()
                        if ds == "KG" and not kg_q:
                            kg_q = (sq.get("query") or "").strip()
                        if ds == "RAG" and not rag_q:
                            rag_q = (sq.get("query") or "").strip()
                    if kg_q or rag_q:
                        route_plan = {
                            "intent": "HYBRID_QUERY",
                            "confidence": 0.75,
                            "route": {"kg": True, "rag": True},
                            "decomposition": {"kg_query": kg_q, "rag_query": rag_q},
                            "rag_plan": {"indices": ["fused_summary"], "retriever_type": "dense"},
                            "kg_plan": {"task": "attribute_query", "hints": {"relations": KG_RELATIONS}}
                        }
                        LOGGER.info("[意图分类] 必要性判断=混合意图，高级拆解: %s", _brief(route_plan.get("decomposition")))
                        # 直接进入意图映射
                        intent = "HYBRID_QUERY"
                        intent_type = "description"  # 兼容旧接口字段
                        api_calls = [{"api":"knowledge_graph","priority":1},{"api":"rag","priority":2}]
                        result = IntentResult(
                            intent_type=intent_type,
                            confidence=float(route_plan.get("confidence", 0.75)),
                            api_calls=api_calls,
                            reasoning="必要性判断与拆解",
                            route_plan=route_plan
                        )
                        try:
                            LOGGER.info("[意图分类] 最终结果(混合): intent=%s, plan=%s", intent, _brief(route_plan))
                        except Exception:
                            pass
                        return result
            except Exception as e:
                LOGGER.warning("[意图分类] 必要性判断/拆解失败，转普通流程: %s", e)

        if use_llm and self.openai_api_key and not route_plan:
            try:
                prompt = ROUTER_PROMPT_TEMPLATE.format(query=query.strip())
                text = _call_llm_router(prompt)
                route_plan = _extract_json(text)
                LOGGER.info("[意图分类] LLM 路由结果: %s", _brief(route_plan))
            except Exception as e:
                llm_error = str(e)
                LOGGER.warning("[意图分类] LLM 路由失败，原因: %s，将回退规则路由", llm_error)

        if not route_plan or "intent" not in route_plan:
            route_plan = _rule_route(query)
            LOGGER.info("[意图分类] 使用规则路由: %s", _brief(route_plan))

        # 兼容旧接口的 intent_type 映射
        intent = route_plan.get("intent", "RAG_QUERY")
        # 简单映射：KG -> fact；RAG -> description；包含对比/方法词时 -> comparison
        q = query
        cmp_hit = any(k in q for k in CMP_KEYS)
        if intent == "KG_QUERY":
            intent_type = "fact"
        elif cmp_hit:
            intent_type = "comparison"
        else:
            intent_type = "description"

        # 若为混合类，尝试做子查询拆解（kg_query/rag_query），以便执行层分别路由
        if route_plan.get("intent") == "HYBRID_QUERY":
            # 优先 LLM 拆解，失败则规则拆解
            if use_llm and self.openai_api_key:
                try:
                    d_prompt = DECOMP_PROMPT_TEMPLATE.format(query=query.strip())
                    d_text = _call_llm_router(d_prompt)
                    decomp = _extract_json(d_text)
                    if isinstance(decomp, dict):
                        route_plan["decomposition"] = {
                            "kg_query": (decomp.get("kg_query") or "").strip(),
                            "rag_query": (decomp.get("rag_query") or "").strip(),
                        }
                        LOGGER.info("[意图分类] 混合类拆解完成(LLM): %s", _brief(route_plan.get("decomposition")))
                except Exception:
                    LOGGER.warning("[意图分类] 拆解子查询失败(LLM)，尝试规则拆解")
            if not route_plan.get("decomposition"):
                route_plan["decomposition"] = _rule_decompose(query)
                LOGGER.info("[意图分类] 混合类拆解完成(规则): %s", _brief(route_plan.get("decomposition")))

        # 旧接口的 api_calls
        api_calls: List[Dict] = []
        if route_plan.get("route", {}).get("kg"):
            api_calls.append({"api": "knowledge_graph", "priority": 1})
        if route_plan.get("route", {}).get("rag"):
            api_calls.append({"api": "rag", "priority": 2 if api_calls else 1})

        reasoning = route_plan.get("reason", "")
        if llm_error:
            reasoning = f"[LLM失败回退规则] {reasoning}"

        result = IntentResult(
            intent_type=intent_type,
            confidence=float(route_plan.get("confidence", 0.7)),
            api_calls=api_calls,
            reasoning=reasoning,
            route_plan=route_plan
        )
        try:
            LOGGER.info(
                "[意图分类] 最终结果: intent=%s, conf=%.3f, 执行计划=%s",
                result.intent_type,
                result.confidence,
                _brief(result.route_plan)
            )
        except Exception:
            pass
        return result

# -----------------------------
# Flask API
# -----------------------------
classifier = IntentClassifier()

@app.route('/api/intent-classify', methods=['POST'])
def classify_intent_api():
    try:
        data = request.get_json() or {}
        query = (data.get('query') or "").strip()
        context = data.get('context') or ""
        use_llm = bool(data.get('use_llm', True))

        LOGGER.info("[HTTP] /api/intent-classify 请求: query=%s, use_llm=%s", query, use_llm)

        if not query:
            return jsonify({"code": 400, "message": "查询问题不能为空", "data": None})

        result = classifier.classify_intent(query, context, use_llm=use_llm)
        resp = {
            "code": 200,
            "message": "success",
            "data": {
                # 兼容旧字段
                "intent_type": result.intent_type,
                "confidence": result.confidence,
                "api_calls": result.api_calls,
                "reasoning": result.reasoning,
                # 新字段：统一计划
                "route_plan": result.route_plan
            }
        }
        try:
            LOGGER.info("[HTTP] /api/intent-classify 响应: %s", _brief(resp))
        except Exception:
            pass
        return jsonify(resp)
    except Exception as e:
        LOGGER.exception("[HTTP] /api/intent-classify 处理异常: %s", e)
        return jsonify({
            "code": 500,
            "message": f"意图分类失败: {str(e)}",
            "data": None
        })

if __name__ == '__main__':
    # 默认端口 5001
    app.run(host='0.0.0.0', port=5004, debug=True)