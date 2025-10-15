#!/usr/bin/env python
# scripts/preprocess/07_index_to_es.py
import os, json
from rag.QA_main.es_ingest import bulk_index

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SUMMARY_IN = os.path.join(BASE, "scripts", "preprocess", "artifacts", "fused_texts_summary.jsonl")
CLEAN_IN = os.path.join(BASE, "scripts", "preprocess", "artifacts", "fused_texts_cleaned.jsonl")

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: 
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue

def main():
    # 1) 摘要索引（用于稠密检索）
    docs_sum = list(load_jsonl(SUMMARY_IN))
    # 原样写入，向量化时指定 fields=title,content_summary
    n1 = bulk_index("fused_summary", docs_sum)
    print("indexed_summary:", n1)

    # 2) 清洗全文索引（用于 BM25）
    docs_clean_ready = []
    for d in load_jsonl(CLEAN_IN):
        docs_clean_ready.append({
            "title": d.get("title",""),
            "content": d.get("content",""),
            "source": d.get("source","fused"),
        })
    n2 = bulk_index("fused_clean", docs_clean_ready)
    print("indexed_clean:", n2)

if __name__ == "__main__":
    # 依赖 ES_URL 环境变量，默认为 http://localhost:9200
    print("ES_URL =", os.getenv("ES_URL", "http://localhost:9200"))
    main()