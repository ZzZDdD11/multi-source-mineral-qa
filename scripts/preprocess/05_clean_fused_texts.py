#!/usr/bin/env python
# scripts/preprocess/05_clean_fused_texts.py
"""
阶段4（清洗）：对融合后的文本库 fused_texts.jsonl 进行噪声清理

目标：
- 清理 HTML 标签、转义残留、URL、过长空白、多余的“包含信息”等冗余字段内容
- 去重（按行级与按句级片段归一去重）
- 控制正文长度，便于向量化与检索（默认 1200 字符）

输入：
- scripts/preprocess/artifacts/fused_texts.jsonl（字段：title, content, source, kg_snippets）

输出：
- scripts/preprocess/artifacts/fused_texts_cleaned.jsonl（同结构，但 content 经过清理与截断）

使用方法（Windows PowerShell）：
  python scripts/preprocess/05_clean_fused_texts.py --in scripts/preprocess/artifacts/fused_texts.jsonl --out scripts/preprocess/artifacts/fused_texts_cleaned.jsonl --max-chars 1200
"""

import os, re, json, argparse
from html import unescape

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_IN = os.path.join(os.path.dirname(__file__), "artifacts", "fused_texts.jsonl")
DEFAULT_OUT = os.path.join(os.path.dirname(__file__), "artifacts", "fused_texts_cleaned.jsonl")

# 正则准备
RE_TAG = re.compile(r"<[^>]+>")
RE_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
RE_MULTI_WS = re.compile(r"[ \t\u3000\xa0]{2,}")
RE_JSON_FIELD = re.compile(r"\"包含信息\"\s*:\s*\"[^\"]*\"\s*,?")
RE_HTML_ENTITY = re.compile(r"&[#a-zA-Z0-9]+;")

def strip_tags(text: str) -> str:
    if not isinstance(text, str):
        return text
    # 去 HTML 标签
    t = RE_TAG.sub(" ", text)
    # 去 URL
    t = RE_URL.sub(" ", t)
    # 反转义 HTML 实体
    try:
        t = unescape(t)
    except Exception:
        pass
    # 去“包含信息”一类的 JSON 字段残留
    t = RE_JSON_FIELD.sub("", t)
    # 清理多空白
    t = RE_MULTI_WS.sub(" ", t)
    return t.strip()

def normalize_sentence(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip()
    s = RE_MULTI_WS.sub(" ", s)
    return s

def clean_content(raw: str, max_chars: int = 1200) -> str:
    if not isinstance(raw, str):
        return ""
    # 分行处理，去噪 -> 去重 -> 合并
    lines = [l for l in (raw.splitlines() or []) if l.strip()]
    cleaned_lines = []
    seen = set()
    for ln in lines:
        t = strip_tags(ln)
        t = normalize_sentence(t)
        if not t:
            continue
        # 行级去重（前 80 字符作为 key）
        key = t[:80]
        if key in seen:
            continue
        seen.add(key)
        cleaned_lines.append(t)
    text = "\n".join(cleaned_lines).strip()
    return text[:max_chars]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=DEFAULT_IN)
    ap.add_argument("--out", dest="out", default=DEFAULT_OUT)
    ap.add_argument("--max-chars", type=int, default=1200)
    args = ap.parse_args()

    if not os.path.exists(args.inp):
        raise SystemExit(f"input not found: {args.inp}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    total_in, total_out = 0, 0
    with open(args.inp, "r", encoding="utf-8") as f, open(args.out, "w", encoding="utf-8") as w:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total_in += 1
            try:
                obj = json.loads(line)
            except Exception:
                continue
            title = (obj.get("title") or "").strip()
            content = obj.get("content") or ""
            source = obj.get("source") or ""
            kg_snips = obj.get("kg_snippets") or []

            content_clean = clean_content(str(content), max_chars=args.max_chars)
            if not content_clean:
                continue

            out_obj = {
                "title": title,
                "content": content_clean,
                "source": source,
                "kg_snippets": kg_snips,
            }
            w.write(json.dumps(out_obj, ensure_ascii=False) + "\n")
            total_out += 1

    print(f"cleaned: {args.inp} -> {args.out} | in={total_in} out={total_out}")

if __name__ == "__main__":
    main()


