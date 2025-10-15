# scripts/preprocess/02_normalize_rag_texts.py
"""
阶段1：术语归一化（应用映射到文本）

功能概述：
- 读取 term_map.json，把 RAG 原始文档中的同义词/俗称分词级替换为标准名，生成归一化语料。
- 对 content 若为 JSON 文本则先解析并对 value 递归词级替换，再序列化，避免破坏结构；
  对普通字符串则直接分词替换；标题同理。

输入：
- scripts/preprocess/artifacts/term_map.json（由 01_build_term_map.py 生成）
- rag/Data/wiki百科/*.json、rag/Data/baidu百科/*.json、rag/Data/岩矿平台矿物数据/*.json

输出：
- rag/Data/fused/rag_normalized.jsonl（每行：id, title, content, title_norm, content_norm, normalized_name, source_hint）

使用方法：
- Windows PowerShell：
  python scripts/preprocess/02_normalize_rag_texts.py

注意：
- 仅替换 2~15 长度的中文词项；保留 ASCII/HTML 原样。
- normalized_name = title_norm，可用于后续索引与 KG 对齐。
"""
import os, json, re, glob
import jieba

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
IN_DIRS = [
    os.path.join(BASE, "rag", "Data", "wiki百科"),
    os.path.join(BASE, "rag", "Data", "baidu百科"),
    os.path.join(BASE, "rag", "Data", "岩矿平台矿物数据"),
]
TERM_PATH = os.path.join(os.path.dirname(__file__), "artifacts", "term_map.json")
VOCAB_PATH = os.path.join(BASE, "rag", "XgBoost", "mineral_list.txt")
OUT_DIR = os.path.join(BASE, "rag", "Data", "fused")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUT_DIR, "rag_normalized.jsonl")

PURE_CN = re.compile(r"^[\u4e00-\u9fa5·]{2,15}$")

def load_vocab():
    vocab = set()
    if os.path.exists(VOCAB_PATH):
        for line in open(VOCAB_PATH, encoding="utf-8"):
            t = line.strip()
            if t:
                vocab.add(t)
                jieba.add_word(t)  # 提升分词命中率
    return vocab

def load_alias2std():
    m = json.load(open(TERM_PATH, "r", encoding="utf-8"))
    a2s = {}
    for std, meta in m.items():
        alis = meta.get("aliases") or []
        for a in alis:
            if a == std: continue
            if not PURE_CN.match(a): continue
            a2s[a] = std
        # 自身也可规范化到自身（无影响）
    return a2s

def normalize_text_tokenwise(text, a2s):
    if not isinstance(text, str): return text
    # 对中文文本进行分词级替换；ASCII/HTML不被替换为其他词
    tokens = jieba.lcut(text, cut_all=False)
    out = []
    for tk in tokens:
        if PURE_CN.match(tk) and tk in a2s:
            out.append(a2s[tk])
        else:
            out.append(tk)
    return "".join(out)

def normalize_any(x, a2s):
    # 若是 JSON 结构，递归处理 value 字符串；否则按字符串处理
    if isinstance(x, dict):
        return {k: normalize_any(v, a2s) for k, v in x.items()}
    if isinstance(x, list):
        return [normalize_any(v, a2s) for v in x]
    if isinstance(x, str):
        return normalize_text_tokenwise(x, a2s)
    return x

def iter_json_records(path):
    txt = open(path, "r", encoding="utf-8").read()
    try:
        obj = json.loads(txt)
        if isinstance(obj, list):
            for rec in obj:
                if isinstance(rec, dict): yield rec
            return
        if isinstance(obj, dict):
            yield obj; return
    except Exception:
        pass
    for line in txt.splitlines():
        line=line.strip()
        if not line: continue
        try:
            rec = json.loads(line)
            if isinstance(rec, dict): yield rec
        except Exception:
            continue

def main():
    load_vocab()
    a2s = load_alias2std()
    out = open(OUT_PATH, "w", encoding="utf-8")
    files = []
    for d in IN_DIRS:
        if os.path.isdir(d):
            files.extend(glob.glob(os.path.join(d, "*.json")))
    total = 0
    for fp in files:
        for rec in iter_json_records(fp):
            title = rec.get("title") or rec.get("中文名") or rec.get("name") or ""
            content = rec.get("content")

            # 规范化标题（字符串）
            title_norm = normalize_text_tokenwise(title, a2s)

            # 内容：若是 JSON 可解析，递归规范化后再 dump；否则当作普通字符串处理
            content_norm = None
            if isinstance(content, str):
                parsed = None
                try:
                    parsed = json.loads(content)
                except Exception:
                    pass
                if isinstance(parsed, (dict, list)):
                    normed = normalize_any(parsed, a2s)
                    content_norm = json.dumps(normed, ensure_ascii=False)
                else:
                    content_norm = normalize_text_tokenwise(content, a2s)
            else:
                # 一些源的数据本身不是统一的 content 字段，退化为对整条 rec 做递归
                normed = normalize_any(rec, a2s)
                # 仅把规范化后的对象作为 content_norm，保留原 content 原样
                content_norm = json.dumps(normed, ensure_ascii=False)

            out_rec = {
                "id": rec.get("id") or rec.get("_id") or "",
                "title": title,
                "content": content if isinstance(content, (str, type(None))) else json.dumps(content, ensure_ascii=False),
                "title_norm": title_norm,
                "content_norm": content_norm,
                "normalized_name": title_norm,
                "source_hint": fp.split(os.sep)[-2],
            }
            out.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            total += 1
    out.close()
    print(f"normalized saved: {OUT_PATH} | docs={total}")

if __name__ == "__main__":
    main()