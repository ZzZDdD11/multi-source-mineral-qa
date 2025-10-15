#!/usr/bin/env python
"""
阶段3（RAG+KG融合→对齐文本库）：将 KG 文本片段与 RAG 归一化文本按标准名对齐并合并

功能概述：
- 读取 02_normalize_rag_texts.py 产出的 rag_normalized.jsonl 与 03_extract_kg_core.py 产出的 kg_snippets.jsonl。
- 以矿物标准名为键进行对齐：先用 KG 片段作为“硬知识”前缀，再拼接该矿物在 RAG 中的归一化内容。
- 可选：通过 mineral_list.txt 过滤，仅保留矿物实体，避免将“晶类/属性名”混入。

输入：
- rag/Data/fused/rag_normalized.jsonl（字段：normalized_name, content_norm 等）
- scripts/preprocess/artifacts/kg_snippets.jsonl（字段：name, snippets）
- rag/XgBoost/mineral_list.txt（可选过滤）

输出：
- scripts/preprocess/artifacts/fused_texts.jsonl（每行：title, content, source, kg_snippets）

使用方法（Windows PowerShell）：
  python scripts/preprocess/04_fuse_rag_kg.py

下游建议：
- 用 rag/QA_main/es_ingest.py 写入 ES 新索引（如 fused），字段至少包含 title、content。
- 用 rag/QA_main/es_vectorize_existing.py 为 fused 索引生成向量字段，便于 dense/hybrid 检索。
"""
import os, json

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAG_NORM = os.path.join(BASE, "rag", "Data", "fused", "rag_normalized.jsonl")
KG_SNIPS = os.path.join(os.path.dirname(__file__), "artifacts", "kg_snippets.jsonl")
VOCAB = os.path.join(BASE, "rag", "XgBoost", "mineral_list.txt")
OUT = os.path.join(os.path.dirname(__file__), "artifacts", "fused_texts.jsonl")

MAX_CHARS = 2000  # 可按需调大/调小

def load_vocab(path):
    s = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            t = line.strip()
            if t: s.add(t)
    return s

def load_kg(path, vocab):
    m = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            o = json.loads(line)
            name = o.get("name","").strip()
            if not name: continue
            if vocab and name not in vocab:  # 过滤非矿物（如晶类）
                continue
            snips = o.get("snippets") or []
            m[name] = {"snippets": snips}
    return m

def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    vocab = load_vocab(VOCAB)
    kg = load_kg(KG_SNIPS, vocab)

    fused = {}
    # 先以 KG 覆盖面为主
    for name, kv in kg.items():
        content = " ".join(kv.get("snippets", []))[:MAX_CHARS]
        fused[name] = {
            "title": name,
            "content": content,
            "source": "fused_kg",
            "kg_snippets": kv.get("snippets", [])
        }

    # 追加 RAG 规范化文本
    if os.path.exists(RAG_NORM):
        with open(RAG_NORM, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                o = json.loads(line)
                name = (o.get("normalized_name") or "").strip()
                if not name: continue
                if vocab and name not in vocab:  # 同样过滤
                    continue
                content_norm = (o.get("content_norm") or "").strip()
                if not content_norm:
                    continue
                doc = fused.get(name)
                if not doc:
                    doc = fused[name] = {
                        "title": name,
                        "content": "",
                        "source": "fused_rag",
                        "kg_snippets": []
                    }
                # 合并内容（KG在前，RAG在后）
                merged = (doc.get("content", "") + "\n" + content_norm).strip()
                doc["content"] = merged[:MAX_CHARS]
                doc["source"] = "fused_kg_rag" if doc.get("kg_snippets") else "fused_rag"

    # 写出
    with open(OUT, "w", encoding="utf-8") as w:
        for _, rec in fused.items():
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"saved: {OUT} | docs={len(fused)}")

if __name__ == "__main__":
    main()