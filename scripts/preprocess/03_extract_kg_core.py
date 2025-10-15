#!/usr/bin/env python
# scripts/preprocess/03_extract_kg_core.py
"""
阶段2（KG→文本化）：抽取知识图谱核心关系，生成可与RAG对齐的片段库

功能概述：
- 从 Neo4j 或离线三元组（JSONL）读取矿物相关关系，只保留核心关系：晶系/晶类/分类/共伴生/属于（含常见别名）。
- 使用 01_build_term_map.py 生成的 term_map.json 做标准名归一化，合并别名到标准中文名。
- 为每个矿物生成 1~3 条简洁中文片段（snippets），并写出到 kg_snippets.jsonl，便于后续与 RAG 融合。

输入：
- 默认 Neo4j（--mode neo4j）：需提供 NEO4J_URI/NEO4J_USER/NEO4J_PASSWORD 环境变量或通过参数传入。
- 离线模式（--mode jsonl）：传入 --triples 指向三元组 JSONL 文件；每行形如
  {"src":"方解石","rel":"晶系","dst":"三方晶系"} 或使用别名字段 h/r/t, head/relation/tail。

输出：
- scripts/preprocess/artifacts/kg_snippets.jsonl（每行：name, snippets[list[str]], triples_used[list]）。

使用方法（Windows PowerShell）：
- 在线（Neo4j）：
  $env:NEO4J_URI="bolt://localhost:7687"; $env:NEO4J_USER="neo4j"; $env:NEO4J_PASSWORD="你的密码"
  python scripts/preprocess/03_extract_kg_core.py --mode neo4j --out scripts/preprocess/artifacts/kg_snippets.jsonl
- 离线（JSONL）：
  python scripts/preprocess/03_extract_kg_core.py --mode jsonl --triples path/to/triples.jsonl --out scripts/preprocess/artifacts/kg_snippets.jsonl

注意：
- 仅保留 REL_ALIASES 中定义的关系及其别名；其它关系会被忽略。
- 标准名归一化仅对“2~32 长度的纯中文及中点”有效。
"""
import os, json, argparse, collections, re
from typing import Dict, List

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TERM_MAP_PATH = os.path.join(os.path.dirname(__file__), "artifacts", "term_map.json")
OUT_DEFAULT = os.path.join(os.path.dirname(__file__), "artifacts", "kg_snippets.jsonl")

PURE_CN = re.compile(r"^[\u4e00-\u9fa5·]{2,32}$")

REL_ALIASES = {
    "晶系": {"晶系"},
    "晶类": {"晶类"},
    "分类": {"分类","类别","门","纲","目","科","属","种"},
    "共伴生": {"共伴生","共生","伴生"},
    "属于": {"属于","从属","上位","is_a"},
}

PRIORITY = ["晶系","晶类","分类","共伴生","属于"]

def load_alias2std(term_map_path: str) -> Dict[str,str]:
    m = json.load(open(term_map_path, "r", encoding="utf-8"))
    a2s = {}
    for std, meta in m.items():
        for a in meta.get("aliases") or []:
            if a and PURE_CN.match(a):
                a2s[a] = std
        if PURE_CN.match(std):
            a2s.setdefault(std, std)
    return a2s

def norm_name(name: str, a2s: Dict[str,str]) -> str:
    if not isinstance(name, str): return ""
    if not PURE_CN.match(name): return name.strip()
    return a2s.get(name.strip(), name.strip())

def canonical_rel(r: str) -> str:
    for k, vs in REL_ALIASES.items():
        if r in vs: return k
    return r

def fetch_triples_from_neo4j(uri, user, password, max_nodes: int = 20000):
    from neo4j import GraphDatabase
    driver = GraphDatabase.driver(uri, auth=(user, password))
    # 取核心关系（按别名集合）
    rel_types = set().union(*REL_ALIASES.values())
    rel_list = ",".join(f"`{x}`" for x in rel_types)
    cypher = f"""
    MATCH (m)-[r]->(n)
    WHERE type(r) IN [{','.join([f'\"{x}\"' for x in rel_types])}]
    RETURN m.name AS src, type(r) AS rel, n.name AS dst
    LIMIT {max_nodes}
    """
    rows = []
    with driver.session() as sess:
        for rec in sess.run(cypher):
            rows.append({"src": rec["src"], "rel": rec["rel"], "dst": rec["dst"]})
    driver.close()
    return rows

def fetch_triples_from_jsonl(path: str):
    # 期望每行形如：{"src":"方解石","rel":"晶系","dst":"三方晶系"} 或 {"h":..,"r":..,"t":..}
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            src = obj.get("src") or obj.get("h") or obj.get("head") or ""
            rel = obj.get("rel") or obj.get("r") or obj.get("relation") or ""
            dst = obj.get("dst") or obj.get("t") or obj.get("tail") or ""
            if src and rel and dst:
                rows.append({"src": src, "rel": rel, "dst": dst})
    return rows

def make_snippets(group: Dict[str, List[str]], name: str, per_rel_max: int = 3, max_snippets: int = 3):
    snips = []
    used = []
    # 晶系/晶类
    for rel in ["晶系","晶类"]:
        vals = list(collections.OrderedDict.fromkeys(group.get(rel, [])[:per_rel_max]))
        if vals:
            snips.append(f"{name} 的{rel}为{('、').join(vals)}。")
            used.append((rel, vals))
    # 分类/属于（层级）
    vals = list(collections.OrderedDict.fromkeys(group.get("分类", [])[:per_rel_max]))
    if vals:
        snips.append(f"{name} 属于{('、').join(vals)}。")
        used.append(("分类", vals))
    vals = list(collections.OrderedDict.fromkeys(group.get("属于", [])[:per_rel_max]))
    if vals and len(snips) < max_snippets:
        snips.append(f"{name} 归属于{('、').join(vals)}。")
        used.append(("属于", vals))
    # 共伴生
    vals = list(collections.OrderedDict.fromkeys(group.get("共伴生", [])[:per_rel_max]))
    if vals and len(snips) < max_snippets:
        snips.append(f"{name} 常与{('、').join(vals)}共伴生。")
        used.append(("共伴生", vals))
    return snips[:max_snippets], used

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["neo4j","jsonl"], default="neo4j")
    ap.add_argument("--neo4j-uri", default=os.getenv("NEO4J_URI","bolt://localhost:7687"))
    ap.add_argument("--neo4j-user", default=os.getenv("NEO4J_USER","neo4j"))
    ap.add_argument("--neo4j-password", default=os.getenv("NEO4J_PASSWORD","neo4j"))
    ap.add_argument("--triples", help="离线三元组 JSONL 文件路径（mode=jsonl 时必填）")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--per-rel-max", type=int, default=3)
    ap.add_argument("--max-snippets", type=int, default=3)
    args = ap.parse_args()

    a2s = load_alias2std(TERM_MAP_PATH)

    if args.mode == "neo4j":
        rows = fetch_triples_from_neo4j(args.neo4j_uri, args.neo4j_user, args.neo4j_password)
    else:
        if not args.triples:
            raise SystemExit("--triples is required when mode=jsonl")
        rows = fetch_triples_from_jsonl(args.triples)

    bucket = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        s = norm_name(r["src"], a2s)
        d = norm_name(r["dst"], a2s)
        rel = canonical_rel(str(r["rel"]).strip())
        if not s or not d: continue
        if rel not in set().union(*REL_ALIASES.values()):  # 只保留关注关系
            continue
        bucket[s][rel].append(d)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out = open(args.out, "w", encoding="utf-8")
    cnt = 0
    for name, group in bucket.items():
        # 排序关系优先级
        group_sorted = {k: group.get(k, []) for k in PRIORITY}
        snips, used = make_snippets(group_sorted, name, args.per_rel_max, args.max_snippets)
        if not snips: continue
        out.write(json.dumps({
            "name": name,
            "snippets": snips,
            "triples_used": [{"rel": r, "values": v} for r, v in used]
        }, ensure_ascii=False) + "\n")
        cnt += 1
    out.close()
    print(f"saved: {args.out} | minerals={cnt}")

if __name__ == "__main__":
    main()