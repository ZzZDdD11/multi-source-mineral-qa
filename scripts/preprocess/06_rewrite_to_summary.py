#!/usr/bin/env python
# scripts/preprocess/06_rewrite_to_summary.py
"""
阶段5（文本化重构）：将清洗后的融合文本重写为单段中文摘要

目标：
- 从 fused_texts_cleaned.jsonl 中提取关键信息（KG 三元组 + RAG 关键字段），重写为 1 段可读中文
- 控制摘要长度（默认 600 字符），保留重要数值/化学式/单位
- 可作为稠密向量索引的主文本（保留原字段以便溯源）

输入：
- scripts/preprocess/artifacts/fused_texts_cleaned.jsonl（title, content, source, kg_snippets）

输出：
- scripts/preprocess/artifacts/fused_texts_summary.jsonl（title, content_summary, source, kg_snippets）

使用（Windows PowerShell）：
  python scripts/preprocess/06_rewrite_to_summary.py \
    --in scripts/preprocess/artifacts/fused_texts_cleaned.jsonl \
    --out scripts/preprocess/artifacts/fused_texts_summary.jsonl \
    --max-chars 600
"""

import os, re, json, argparse
from html import unescape

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_IN = os.path.join(os.path.dirname(__file__), "artifacts", "fused_texts_cleaned.jsonl")
DEFAULT_OUT = os.path.join(os.path.dirname(__file__), "artifacts", "fused_texts_summary.jsonl")

RE_TAG = re.compile(r"<[^>]+>")
RE_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
RE_PUNC = re.compile(r"[\u200b\uFEFF]\s*")
RE_WS = re.compile(r"\s+")
RE_FIELD = re.compile(r"\"(?:中文名|外文名|name|english_name|产地|保存单位|颜色|硬度|密度|比重|化学成分|化学式|晶体化学式|解理|折射率|用途|主要用途|简介|brief_characterization|specific_purpose|place_of_country|place_of_province|place_of_origin)\"\s*:\s*\"([^\"]+)\"")

def compact_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = unescape(s)
    s = RE_TAG.sub(" ", s)
    s = RE_URL.sub(" ", s)
    s = RE_PUNC.sub("", s)
    s = RE_WS.sub(" ", s)
    return s.strip()

def extract_kv_from_embedded_json_block(block: str) -> dict:
    """Best-effort从残留的JSON字符串中提取若干常用字段，用于摘要拼装。"""
    out = {}
    for m in RE_FIELD.finditer(block or ""):
        val = (m.group(1) or "").strip()
        if not val:
            continue
        key = m.group(0)
        # 简化：通过包含的中文关键词判断类别
        if "颜色" in key:
            out.setdefault("颜色", val)
        elif "硬度" in key:
            out.setdefault("硬度", val)
        elif "密度" in key or "比重" in key:
            out.setdefault("比重", val)
        elif "化学成分" in key or "化学式" in key or "晶体化学式" in key:
            out.setdefault("化学式", val)
        elif "解理" in key:
            out.setdefault("解理", val)
        elif "折射率" in key:
            out.setdefault("折射率", val)
        elif "用途" in key:
            out.setdefault("用途", val)
        elif "产地" in key or "place_of_country" in key:
            out.setdefault("产地", val)
    return out

def build_summary(title: str, kg_snips: list, content: str, max_chars: int) -> str:
    name = (title or "").strip()
    # 1) KG 要点：晶系/晶类/分类等
    kg_line = "".join([s.strip().replace(" 。", "。") for s in (kg_snips or [])])
    kg_line = compact_text(kg_line)

    # 2) 从正文中尽力抽取关键属性
    text = compact_text(content)
    # 从多行中选择若干代表行参与匹配
    lines = [ln for ln in (text.split("\n") if text else []) if ln.strip()]
    blocks = " ".join(lines[:6]) if lines else text
    attrs = extract_kv_from_embedded_json_block(blocks)

    parts = []
    if name:
        base = f"{name}"
        if kg_line:
            base += f"：{kg_line}（信息来自KG）。"
        parts.append(base)
    # 化学式/理化性质/外观
    if attrs.get("化学式"):
        parts.append(f"其化学成分为{attrs['化学式']}。")
    if attrs.get("颜色"):
        parts.append(f"颜色常见为{attrs['颜色']}。")
    if attrs.get("硬度"):
        parts.append(f"硬度{attrs['硬度']}。")
    if attrs.get("比重"):
        parts.append(f"比重{attrs['比重']}。")
    if attrs.get("解理"):
        parts.append(f"解理{attrs['解理']}。")
    if attrs.get("折射率"):
        parts.append(f"折射率{attrs['折射率']}。")
    if attrs.get("产地"):
        parts.append(f"典型产地包括{attrs['产地']}。")
    if attrs.get("用途"):
        parts.append(f"用途包括{attrs['用途']}。")

    # 3) 兜底：若属性太少，拼接少量正文首句
    if len("".join(parts)) < 60 and lines:
        parts.append(lines[0])

    summary = " ".join([p for p in parts if p]).strip()
    return summary[:max_chars]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=DEFAULT_IN)
    ap.add_argument("--out", dest="out", default=DEFAULT_OUT)
    ap.add_argument("--max-chars", type=int, default=600)
    args = ap.parse_args()

    if not os.path.exists(args.inp):
        raise SystemExit(f"input not found: {args.inp}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    n_in, n_out = 0, 0
    with open(args.inp, "r", encoding="utf-8") as f, open(args.out, "w", encoding="utf-8") as w:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n_in += 1
            try:
                obj = json.loads(line)
            except Exception:
                continue
            title = (obj.get("title") or "").strip()
            content = obj.get("content") or ""
            source = obj.get("source") or ""
            kg = obj.get("kg_snippets") or []

            summary = build_summary(title, kg, content, args.max_chars)
            if not summary:
                continue
            out = {
                "title": title,
                "content_summary": summary,
                "source": source,
                "kg_snippets": kg,
            }
            w.write(json.dumps(out, ensure_ascii=False) + "\n")
            n_out += 1
    print(f"rewritten: {args.inp} -> {args.out} | in={n_in} out={n_out}")

if __name__ == "__main__":
    main()
