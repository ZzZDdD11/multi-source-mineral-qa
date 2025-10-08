import os
import json
import time
import argparse
from typing import Dict, Any, List
import hashlib
import requests
import gc
from tqdm import tqdm

from .embeddings import get_embedding_model

ES_HOST = os.getenv("ES_HOST", "http://localhost")
ES_PORT = os.getenv("ES_PORT", "9200")
ES_URL = os.getenv("ES_URL") or f"{ES_HOST}:{ES_PORT}"

SESSION = requests.Session()

def _head(url: str) -> int:
    r = SESSION.head(url, timeout=10)
    return r.status_code

def _put(url: str, body: Dict[str, Any]) -> Dict[str, Any]:
    r = SESSION.put(url, json=body, timeout=30)
    r.raise_for_status()
    return r.json()

def _post(url: str, body: Dict[str, Any], ndjson: bool = False) -> Dict[str, Any]:
    if ndjson:
        r = SESSION.post(url, data=body, headers={"Content-Type": "application/x-ndjson"}, timeout=120)
    else:
        r = SESSION.post(url, json=body, timeout=60)
    r.raise_for_status()
    return r.json()

def ensure_index(index: str, dim: int, m: int = 16, efc: int = 100, metric: str = "cosine"):
    body = {
        "settings": {
            "index": {
                "number_of_replicas": 0
            }
        },
        "mappings": {
            "properties": {
                "doc_id": {"type": "keyword"},
                "title": {"type": "text"},
                "source": {"type": "keyword"},
                "content": {"type": "text"},
                "embedding": {
                    "type": "dense_vector",
                    "dims": dim,
                    "index": True,
                    "similarity": metric,        # "cosine" | "l2_norm" | "dot_product"
                    "index_options": {           # HNSW 配置（ES 8.x）
                        "type": "hnsw",
                        "m": m,
                        "ef_construction": efc
                    }
                }
            }
        }
    }
    if _head(f"{ES_URL}/{index}") == 200:
        return
    _put(f"{ES_URL}/{index}", body)
    
def iter_json_records(path: str):
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read().strip()
    # try array
    try:
        obj = json.loads(txt)
        if isinstance(obj, list):
            for x in obj:
                if isinstance(x, dict):
                    yield x
            return
        if isinstance(obj, dict):
            yield obj
            return
    except Exception:
        pass
    # jsonl fallback
    for line in txt.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if isinstance(rec, dict):
                yield rec
        except Exception:
            continue

def gather_source_dirs(base_dir: str) -> List[Dict[str, Any]]:
    # Known sources with title key
    return [
        {"dir": os.path.join(base_dir, "wiki百科"), "source": "wiki", "title_key": "中文名"},
        {"dir": os.path.join(base_dir, "baidu百科"), "source": "baidu", "title_key": "title"},
        {"dir": os.path.join(base_dir, "岩矿平台矿物数据"), "source": "nimrf", "title_key": "name"},
    ]

def build_doc(rec: Dict[str, Any], source: str, title_key: str) -> Dict[str, Any]:
    title = rec.get(title_key) or rec.get("title") or rec.get("name") or ""
    content = json.dumps(rec, ensure_ascii=False)
    raw_id = f"{source}|{title}|{rec.get('id') or rec.get('_id') or ''}"
    doc_id = hashlib.sha1(raw_id.encode("utf-8")).hexdigest()
    return {
        "doc_id": doc_id,
        "title": title,
        "source": source,
        "content": content,
    }

def bulk_index(index: str, docs: List[Dict[str, Any]]) -> int:
    if not docs:
        return 0
    lines = []
    for d in docs:
        lines.append(json.dumps({"index": {"_index": index}}, ensure_ascii=False))
        lines.append(json.dumps(d, ensure_ascii=False))
    data = "\n".join(lines) + "\n"
    _post(f"{ES_URL}/_bulk", data, ndjson=True)
    return len(docs)

def _pick_text(rec: dict, title: str, title_key: str) -> str:
    # 先尝试简介类字段
    for k in ["简介", "概述", "summary", "desc", "description"]:
        v = rec.get(k)
        if isinstance(v, str) and v.strip():
            return f"{title}\n{v}"
    # 其次拼接若干关键字段
    parts = []
    for k in [title_key, "中文名", "title", "name", "用途", "应用", "性质", "特征", "定义", "content", "正文"]:
        v = rec.get(k)
        if isinstance(v, str) and v.strip():
            parts.append(v)
    if parts:
        return (title + "\n" + "\n".join(parts))[:2000]
    # 最后回退到 JSON 截断
    return (title + "\n" + json.dumps(rec, ensure_ascii=False))[:2000]
def iter_chunks(text: str, max_chars: int = 800, stride: int = 200):
    if not text:
        return
    n = len(text)
    i = 0
    while i < n:
        yield text[i:i+max_chars]
        if i + max_chars >= n:
            break
        i += max(1, max_chars - stride)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Data")))
    parser.add_argument("--index", default=os.getenv("DENSE_INDEX", "mineral_vec"))
    parser.add_argument("--model", default=os.getenv("EMBEDDING_MODEL", "bge-m3"))
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--efc", type=int, default=100)
    parser.add_argument("--metric", default="cosine")
    parser.add_argument("--max_chars", type=int, default=800)
    parser.add_argument("--stride", type=int, default=200)
    args = parser.parse_args()

    model = get_embedding_model()
    ensure_index(args.index, dim=model.dim, m=args.m, efc=args.efc, metric=args.metric)

    print(f"[CONFIG] index={args.index} model={model.model_name} "
          f"batch={args.batch} max_chars={args.max_chars} stride={args.stride}")

    sources = gather_source_dirs(args.base_dir)
    buf, texts = [], []
    total = 0

    for src in sources:
        d = src["dir"]
        if not os.path.isdir(d):
            continue

        # 先收集待处理文件，便于显示总数
        file_paths = []
        for root, _, files in os.walk(d):
            for fn in files:
                if fn.lower().endswith((".json", ".txt")):
                    file_paths.append(os.path.join(root, fn))

        files_bar = tqdm(file_paths, desc=f"{src['source']} files", unit="f")
        chunks_bar = tqdm(desc=f"{src['source']} chunks", unit="chunk", leave=False)

        for full in files_bar:
            for rec in iter_json_records(full):
                title = rec.get(src["title_key"]) or rec.get("title") or rec.get("name") or ""
                base_id = hashlib.sha1(f"{src['source']}|{title}|{rec.get('id') or rec.get('_id') or ''}".encode("utf-8")).hexdigest()
                text = _pick_text(rec, title, src["title_key"])
                for ci, chunk in enumerate(iter_chunks(text, args.max_chars, args.stride)):
                    doc_id = f"{base_id}#{ci}"
                    doc = {"doc_id": doc_id, "title": title, "source": src["source"], "content": chunk}
                    buf.append(doc); texts.append(chunk)
                    chunks_bar.update(1)

                    if len(texts) >= args.batch:
                        vecs = model.encode(texts, batch_size=args.batch)
                        for i, v in enumerate(vecs):
                            buf[i]["embedding"] = v.tolist()
                        total += bulk_index(args.index, buf)
                        buf.clear(); texts.clear()
                        del vecs
        files_bar.close(); chunks_bar.close()

    # 收尾剩余
    if texts:
        vecs = model.encode(texts, batch_size=args.batch)
        for i, v in enumerate(vecs):
            buf[i]["embedding"] = v.tolist()
        total += bulk_index(args.index, buf)

    print(f"[DONE] Vector ingest: {total} docs -> {args.index} (dim={model.dim})")

if __name__ == "__main__":
    main()