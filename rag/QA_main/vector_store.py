import os
import json
import hashlib
import logging
import time
from typing import List, Dict, Any, Tuple
import requests

try:
    from .embeddings import get_embedding_model
except Exception:
    from embeddings import get_embedding_model
    
ES_HOST = os.getenv("ES_HOST", "http://localhost")
ES_PORT = os.getenv("ES_PORT", "9200")
ES_URL = os.getenv("ES_URL") or f"{ES_HOST}:{ES_PORT}"

BM25_INDICES = ["wiki", "baidu", "nimrf","fused_clean"]
DENSE_INDEX = os.getenv("DENSE_INDEX", "wiki,baidu,nimrf")

SESSION = requests.Session()

# Logger
LOGGER = logging.getLogger("rag.retrieval")
if not LOGGER.handlers:
    logging.basicConfig(level=logging.INFO)

# Exposed timing snapshot for external modules to read (best-effort)
LAST_RETRIEVAL_TIMING: Dict[str, Any] = {}

def _es_search(index: str, body: Dict[str, Any]) -> Dict[str, Any]:
    r = SESSION.post(f"{ES_URL}/{index}/_search", json=body, timeout=30)
    r.raise_for_status()
    return r.json()

def _norm_hit(hit: Dict[str, Any]) -> Dict[str, Any]:
    src = hit.get("_source", {}) if isinstance(hit, dict) else {}
    idx = hit.get("_index", "") if isinstance(hit, dict) else ""
    score = float(hit.get("_score", 0.0)) if isinstance(hit, dict) else 0.0
    title_key = {"wiki": "中文名", "nimrf": "name", "baidu": "title"}.get(idx, "title")
    title = src.get(title_key) or src.get("title") or src.get("name") or ""
    # 摘要索引优先用 content_summary；其他索引用 content；都没有则 dump _source
    content = src.get("content_summary") if idx == "fused_summary" else src.get("content")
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
        t0 = time.perf_counter()
        results: List[Dict[str, Any]] = []
        per_index = []
        for idx in self.indices:
            try:
                t_idx0 = time.perf_counter()
                body = {
                    "size": max(top_k, 3),
                    "query": {"match": {"content": query}},
                }
                resp = _es_search(idx, body)
                hits = (resp.get("hits", {}) or {}).get("hits", []) or []
                results.extend([_norm_hit(h) for h in hits])
                es_ms = int((time.perf_counter() - t_idx0) * 1000)
                per_index.append({"index": idx, "hits": len(hits), "es_ms": es_ms})
            except Exception:
                per_index.append({"index": idx, "hits": 0, "es_ms": -1, "error": True})
                continue
        # Keep best by score, then take top_k
        results.sort(key=lambda d: d.get("score", 0.0), reverse=True)
        out = results[:top_k]
        total_ms = int((time.perf_counter() - t0) * 1000)
        # Save timing snapshot (in-place update, avoid global)
        timing = {
            "retriever_type": "bm25",
            "query": query,
            "top_k": top_k,
            "indices": list(self.indices),
            "per_index": per_index,
            "result_count": len(out),
            "total_ms": total_ms,
        }
        LAST_RETRIEVAL_TIMING.clear(); LAST_RETRIEVAL_TIMING.update(timing)
        try:
            LOGGER.info(json.dumps({"event": "bm25_search", **timing}, ensure_ascii=False))
        except Exception:
            pass
        return out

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
        t0 = time.perf_counter()
        t_enc0 = time.perf_counter()
        vec = self.model.encode([query])[0].tolist()
        encode_ms = int((time.perf_counter() - t_enc0) * 1000)
        size = max(top_k, 10)

        # 单索引
        if len(self.indices) == 1:
            idx = self.indices[0]
            t_idx0 = time.perf_counter()
            resp = self._script_score_query(idx, vec, top_k)
            hits = (resp.get("hits", {}) or {}).get("hits", []) or []
            es_ms = int((time.perf_counter() - t_idx0) * 1000)
            docs = []
            for h in hits:
                d = _norm_hit(h)
                d["source"] = idx
                docs.append(d)
            out = docs[:top_k]
            total_ms = int((time.perf_counter() - t0) * 1000)
            timing = {
                "retriever_type": "dense",
                "query": query,
                "top_k": top_k,
                "indices": list(self.indices),
                "encode_ms": encode_ms,
                "per_index": [{"index": idx, "hits": len(hits), "es_ms": es_ms}],
                "merge_ms": 0,
                "result_count": len(out),
                "total_ms": total_ms,
            }
            LAST_RETRIEVAL_TIMING.clear(); LAST_RETRIEVAL_TIMING.update(timing)
            try:
                LOGGER.info(json.dumps({"event": "dense_search", **timing}, ensure_ascii=False))
            except Exception:
                pass
            return out

        # 多索引：逐索引 script_score + 合并排序
        per_index = []
        merged: List[Dict[str, Any]] = []
        for idx in self.indices:
            try:
                t_idx0 = time.perf_counter()
                resp = self._script_score_query(idx, vec, size)
                es_ms = int((time.perf_counter() - t_idx0) * 1000)
            except Exception:
                per_index.append({"index": idx, "hits": 0, "es_ms": -1, "error": True})
                continue
            hits = (resp.get("hits", {}) or {}).get("hits", []) or []
            per_index.append({"index": idx, "hits": len(hits), "es_ms": es_ms})
            for h in hits:
                d = _norm_hit(h)
                d["source"] = idx
                merged.append(d)

        t_merge0 = time.perf_counter()
        merged.sort(key=lambda d: d.get("score", 0.0), reverse=True)
        out = merged[:top_k]
        merge_ms = int((time.perf_counter() - t_merge0) * 1000)
        total_ms = int((time.perf_counter() - t0) * 1000)
        timing = {
            "retriever_type": "dense",
            "query": query,
            "top_k": top_k,
            "indices": list(self.indices),
            "encode_ms": encode_ms,
            "per_index": per_index,
            "merge_ms": merge_ms,
            "result_count": len(out),
            "total_ms": total_ms,
        }
        LAST_RETRIEVAL_TIMING.clear(); LAST_RETRIEVAL_TIMING.update(timing)
        try:
            LOGGER.info(json.dumps({"event": "dense_search", **timing}, ensure_ascii=False))
        except Exception:
            pass
        return out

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
        t0 = time.perf_counter()
        t_bm0 = time.perf_counter()
        bm = self.bm25.search(query, max(top_k, 10))
        bm_ms = int((time.perf_counter() - t_bm0) * 1000)
        t_de0 = time.perf_counter()
        de = self.dense.search(query, max(top_k, 10))
        de_ms = int((time.perf_counter() - t_de0) * 1000)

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

        t_merge0 = time.perf_counter()
        ranked = sorted(merged.items(), key=lambda kv: rrf_scores.get(kv[0], 0.0), reverse=True)
        out = [kv[1] for kv in ranked[:top_k]]
        merge_ms = int((time.perf_counter() - t_merge0) * 1000)
        total_ms = int((time.perf_counter() - t0) * 1000)
        timing = {
            "retriever_type": "hybrid",
            "query": query,
            "top_k": top_k,
            "bm25": {"count": len(bm), "ms": bm_ms},
            "dense": {"count": len(de), "ms": de_ms},
            "merge_ms": merge_ms,
            "result_count": len(out),
            "total_ms": total_ms,
        }
        LAST_RETRIEVAL_TIMING.clear(); LAST_RETRIEVAL_TIMING.update(timing)
        try:
            LOGGER.info(json.dumps({"event": "hybrid_search", **timing}, ensure_ascii=False))
        except Exception:
            pass
        return out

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