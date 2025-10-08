# 保存为 rag/QA_main/es_vectorize_existing.py
import os, json, argparse
from typing import List, Dict, Any
from tqdm import tqdm
from elasticsearch import Elasticsearch, helpers
from elasticsearch.helpers import BulkIndexError

# 复用你项目里的模型加载（自动 cuda/cpu，支持 EMBEDDING_MODEL/EMBEDDING_DEVICE/EMBEDDING_MAXLEN）
from rag.QA_main.embeddings import get_embedding_model

def ensure_mapping(es: Elasticsearch, index: str, dim: int, m: int = 16, efc: int = 100, metric: str = "cosine"):
    # 如已存在则跳过；否则新增向量字段映射（ES 8.x HNSW）
    cur = es.indices.get_mapping(index=index, ignore=[404])
    props = (((cur or {}).get(index, {}) or {}).get("mappings", {}) or {}).get("properties", {}) or {}
    if "embedding" in props:
        return
    body = {
        "properties": {
            "embedding": {
                "type": "dense_vector",
                "dims": dim,
                "index": True,
                "similarity": metric,
                "index_options": {"type": "hnsw", "m": m, "ef_construction": efc}
            }
        }
    }
    es.indices.put_mapping(index=index, properties=body["properties"])

def build_text(src: Dict[str, Any], fields: List[str], max_chars: int) -> str:
    parts = []
    for f in fields:
        v = src.get(f)
        if isinstance(v, str) and v.strip():
            parts.append(v.strip())
    if not parts and "content" in src and isinstance(src["content"], str):
        parts.append(src["content"])
    if not parts:
        parts.append(json.dumps(src, ensure_ascii=False))
    text = "\n".join(parts)
    return text[:max_chars]

def vectorize_index(es: Elasticsearch, index: str, fields: List[str], batch: int, max_chars: int):
    model = get_embedding_model()  # 受 EMBEDDING_MODEL/EMBEDDING_DEVICE/EMBEDDING_MAXLEN 控制
    ensure_mapping(es, index, dim=model.dim)

    total = es.count(index=index).get("count", 0)
    print(f"[INFO] index={index} total={total} model={model.model_name} dim={model.dim} batch={batch}")

    # 原 scan = helpers.scan(...) 改为：
    scan = iter_search_after(es, index, fields, page_size=max(batch * 8, 512), keep_alive="2m")

    buf_texts, buf_meta = [], []
    pbar = tqdm(total=total, desc=f"{index} docs", unit="doc")
    updated = 0

    for hit in scan:
        _id = hit["_id"]
        _src = hit.get("_source", {}) or {}
        text = build_text(_src, fields, max_chars)
        buf_texts.append(text)
        buf_meta.append((index, _id))

        if len(buf_texts) >= batch:
            vecs = model.encode(buf_texts, batch_size=batch)
            actions = [{
                "_op_type": "update",
                "_index": idx,
                "_id": _id,
                "doc": {"embedding": v.tolist()},
                "doc_as_upsert": True
            } for (idx, _id), v in zip(buf_meta, vecs)]
            try:
                ok, fail = helpers.bulk(es, actions, chunk_size=batch, request_timeout=120,
                                        refresh=True, stats_only=True)
                print(f"[BULK] ok={ok} fail={fail}")
            except BulkIndexError as e:
                errs = e.errors[:5]
                print("[BULK][ERROR] first_errors=", json.dumps(errs, ensure_ascii=False)[:1000])
                raise
            updated += len(buf_texts)
            buf_texts.clear(); buf_meta.clear()

        pbar.update(1)

    if buf_texts:
        vecs = model.encode(buf_texts, batch_size=len(buf_texts))
        actions = [{
            "_op_type": "update",
            "_index": idx,
            "_id": _id,
            "doc": {"embedding": v.tolist()},
            "doc_as_upsert": True
        } for (idx, _id), v in zip(buf_meta, vecs)]
        try:
            ok, fail = helpers.bulk(es, actions, chunk_size=len(buf_texts), request_timeout=120,
                                    refresh=True, stats_only=True)
            print(f"[BULK] ok={ok} fail={fail}")
        except BulkIndexError as e:
            errs = e.errors[:5]
            print("[BULK][ERROR] first_errors=", json.dumps(errs, ensure_ascii=False)[:1000])
            raise
        updated += len(buf_texts)

    pbar.close()
    print(f"[DONE] updated {updated} docs with embedding -> {index}.embedding")
# 新增：PIT + search_after 分页，避免 _id 限制和 scroll 过期
def iter_search_after(es, index: str, fields, page_size: int = 500, keep_alive: str = "2m"):
    pit_id = es.open_point_in_time(index=index, keep_alive=keep_alive)["id"]
    try:
        last_sort = None
        while True:
            body = {
                "size": page_size,
                "sort": [{"_shard_doc": "asc"}],        # 专供 PIT 的高效排序
                "pit": {"id": pit_id, "keep_alive": keep_alive},
                "_source": list(fields) + ["content"]
            }
            if last_sort is not None:
                body["search_after"] = last_sort
            resp = es.search(body=body, request_timeout=60)
            hits = (resp.get("hits", {}) or {}).get("hits", []) or []
            if not hits:
                break
            for h in hits:
                yield h
            last_sort = hits[-1]["sort"]
    finally:
        try:
            es.close_point_in_time(body={"id": pit_id})
        except Exception:
            pass
        
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--es_url", default=os.getenv("ES_URL", "http://localhost:9200"))
    parser.add_argument("--indices", default="wiki,baidu,nimrf", help="逗号分隔的索引列表")
    parser.add_argument("--fields", default="中文名,title,name,content", help="参与拼接取文本的字段，逗号分隔，优先级从左到右")
    parser.add_argument("--batch", type=int, default=int(os.getenv("VEC_BATCH", "32")))
    parser.add_argument("--max_chars", type=int, default=int(os.getenv("VEC_MAX_CHARS", "800")))
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--efc", type=int, default=100)
    parser.add_argument("--metric", default="cosine")
    args = parser.parse_args()

    es = Elasticsearch(args.es_url, request_timeout=30)
    # 固定 bge-m3（也可通过 EMBEDDING_MODEL 覆盖）
    os.environ.setdefault("EMBEDDING_MODEL", "BAAI/bge-m3")

    for idx in [s.strip() for s in args.indices.split(",") if s.strip()]:
        vectorize_index(es, idx, [f.strip() for f in args.fields.split(",") if f.strip()], args.batch, args.max_chars)

if __name__ == "__main__":
    main()