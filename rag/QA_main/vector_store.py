import os
import json
import hashlib
from typing import List, Dict, Any, Tuple
import requests

try:
    from .embeddings import get_embedding_model
except Exception:
    from embeddings import get_embedding_model
    
ES_HOST = os.getenv("ES_HOST", "http://localhost")
ES_PORT = os.getenv("ES_PORT", "9200")
ES_URL = os.getenv("ES_URL") or f"{ES_HOST}:{ES_PORT}"

BM25_INDICES = ["wiki", "baidu", "nimrf"]
DENSE_INDEX = os.getenv("DENSE_INDEX", "wiki,baidu,nimrf")

SESSION = requests.Session()

def _es_search(index: str, body: Dict[str, Any]) -> Dict[str, Any]:
    r = SESSION.post(f"{ES_URL}/{index}/_search", json=body, timeout=30)
    r.raise_for_status()
    return r.json()

def _norm_hit(hit: Dict[str, Any]) -> Dict[str, Any]:
    # Normalize ES hit into unified doc dict
    src = hit.get("_source", {}) if isinstance(hit, dict) else {}
    idx = hit.get("_index", "") if isinstance(hit, dict) else ""
    score = float(hit.get("_score", 0.0)) if isinstance(hit, dict) else 0.0
    # Title key mapping for known indices
    title_key = {"wiki": "中文名", "nimrf": "name", "baidu": "title"}.get(idx, "title")
    title = src.get(title_key) or src.get("title") or src.get("name") or ""
    content = src.get("content")
    if not content:
        content = json.dumps(src, ensure_ascii=False)
    return {
        "id": hit.get("_id", ""),
        "title": title,
        "content": content,
        "score": score,
        "source": idx or "es",
        "link": "",
        "raw": hit,
    }

class BM25Retriever:
    def __init__(self, indices: List[str] = None):
        self.indices = indices or BM25_INDICES

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for idx in self.indices:
            try:
                body = {
                    "size": max(top_k, 3),
                    "query": {"match": {"content": query}},
                }
                resp = _es_search(idx, body)
                hits = (resp.get("hits", {}) or {}).get("hits", []) or []
                results.extend([_norm_hit(h) for h in hits])
            except Exception:
                continue
        # Keep best by score, then take top_k
        results.sort(key=lambda d: d.get("score", 0.0), reverse=True)
        return results[:top_k]

class DenseRetriever:
    def __init__(self, index: str = None):
        raw = index or DENSE_INDEX
        self.indices = [i.strip() for i in str(raw).split(",") if i.strip()]
        self.model = get_embedding_model()

    def _script_score_query(self, index: str, vec, size: int) -> Dict[str, Any]:
        body = {
            "size": size,
            "query": {
                "script_score": {
                    "query": {"bool": {"filter": {"exists": {"field": "embedding"}}}},
                    "script": {
                        "source": "cosineSimilarity(params.q, 'embedding') + 1.0",
                        "params": {"q": vec}
                    }
                }
            }
        }
        return _es_search(index, body)

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        vec = self.model.encode([query])[0].tolist()
        size = max(top_k, 10)

        # 单索引
        if len(self.indices) == 1:
            idx = self.indices[0]
            resp = self._script_score_query(idx, vec, top_k)
            hits = (resp.get("hits", {}) or {}).get("hits", []) or []
            docs = []
            for h in hits:
                d = _norm_hit(h)
                d["source"] = idx
                docs.append(d)
            return docs[:top_k]

        # 多索引：逐索引 script_score + 合并排序
        merged: List[Dict[str, Any]] = []
        for idx in self.indices:
            try:
                resp = self._script_score_query(idx, vec, size)
            except Exception:
                continue
            hits = (resp.get("hits", {}) or {}).get("hits", []) or []
            for h in hits:
                d = _norm_hit(h)
                d["source"] = idx
                merged.append(d)

        merged.sort(key=lambda d: d.get("score", 0.0), reverse=True)
        return merged[:top_k]

def _rrf(scores: List[Tuple[str, int]], k: int = 60) -> Dict[str, float]:
    # scores: list of (doc_key, rank_index starting from 1)
    out: Dict[str, float] = {}
    for key, rank in scores:
        out[key] = out.get(key, 0.0) + 1.0 / (k + rank)
    return out

def _doc_key(d: Dict[str, Any]) -> str:
    # Prefer stable ES _id; else hash(title+source+prefix of content)
    if d.get("id"):
        return d["id"]
    h = hashlib.sha1((d.get("title", "") + "|" + d.get("source", "") + "|" + (d.get("content", "")[:64])).encode("utf-8")).hexdigest()
    return h

class HybridRetriever:
    def __init__(self, bm25: BM25Retriever = None, dense: DenseRetriever = None):
        self.bm25 = bm25 or BM25Retriever()
        self.dense = dense or DenseRetriever()

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        bm = self.bm25.search(query, max(top_k, 10))
        de = self.dense.search(query, max(top_k, 10))

        # Build RRF ranks
        bm_rank = { _doc_key(d): i+1 for i, d in enumerate(bm) }
        de_rank = { _doc_key(d): i+1 for i, d in enumerate(de) }

        rrf_scores = {}
        rrf_scores.update(_rrf(list(bm_rank.items())))
        # add dense ranks
        d_scores = _rrf(list(de_rank.items()))
        for k, v in d_scores.items():
            rrf_scores[k] = rrf_scores.get(k, 0.0) + v

        # Merge docs by key and sort by RRF score
        merged: Dict[str, Dict[str, Any]] = {}
        for lst in (bm, de):
            for d in lst:
                key = _doc_key(d)
                if key not in merged:
                    merged[key] = d
                else:
                    # keep highest score/source union if needed
                    if d.get("score", 0.0) > merged[key].get("score", 0.0):
                        merged[key]["score"] = d["score"]

        ranked = sorted(merged.items(), key=lambda kv: rrf_scores.get(kv[0], 0.0), reverse=True)
        return [kv[1] for kv in ranked[:top_k]]

_RETRIEVER_CACHE = {}

def get_retriever(kind: str):
    kind = (kind or "").lower()
    key = (kind, os.getenv("DENSE_INDEX", "wiki,baidu,nimrf"))
    r = _RETRIEVER_CACHE.get(key)
    if r:
        return r
    if kind in ("dense","vector"):
        r = DenseRetriever()
    elif kind in ("hybrid","rrf"):
        r = HybridRetriever()
    else:
        r = BM25Retriever()
    _RETRIEVER_CACHE[key] = r
    return r