# scripts/preprocess/01_build_term_map.py
"""
阶段1：术语归一化（构建术语映射表）

功能概述：
- 从本地 RAG 原始数据源（wiki百科、baidu百科、岩矿平台）抽取“标准名→别名”映射，
  生成 term_map.json，用于后续文本归一化、查询归一化、KG 对齐。
- 采用“中文白名单（矿物词表）+ 仅从干净字段采别名 + 冲突消解”的策略，尽量避免把共生/列表/HTML 当作别名。
- 通过 CURATED 强制指定一批规范映射，通过 FORCE_STD 把错误的“俗称标准名”合并回规范名（如：雨花石→文石、凹凸棒土→坡缕石）。

输入：
- rag/XgBoost/mineral_list.txt（矿物名词表，白名单）
- rag/Data/wiki百科/*.json、rag/Data/baidu百科/*.json、rag/Data/岩矿平台矿物数据/*.json

输出：
- scripts/preprocess/artifacts/term_map.json（格式：{标准名: {type, aliases[...]}}）

使用方法：
- Windows PowerShell：
  python scripts/preprocess/01_build_term_map.py

注意：
- 标准名与别名仅限 2~15 长度的中文（含中点“·”）。
- 当记录无“别名/又称”可用时，只有标题在词表中才会被收录为标准名。
- 如发现个别方向仍不正确，可把“俗称→规范名”加入 CURATED/FOSE_STD 后重跑。
"""
import os, json, re, glob

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIRS = [
    os.path.join(BASE, "rag", "Data", "wiki百科"),
    os.path.join(BASE, "rag", "Data", "baidu百科"),
    os.path.join(BASE, "rag", "Data", "岩矿平台矿物数据"),
]
VOCAB_PATH = os.path.join(BASE, "rag", "XgBoost", "mineral_list.txt")
OUT_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUT_DIR, "term_map.json")

PURE_CN = re.compile(r"^[\u4e00-\u9fa5·]{2,15}$")

# 替换原 CURATED 并按此方式注入
CURATED = {
    "石英": ["水晶"],
    "电气石": ["碧玺"],
    "金刚石": ["钻石"],
    "方解石": ["冰洲石"],
    "石榴石": ["石榴子石"],
    "文石": ["霰石", "雨花石"],          # 强制以“文石”为标准
    "坡缕石": ["凹凸棒土", "凹凸棒石"],  # 强制以“坡缕石”为标准
}



def load_vocab():
    vocab = set()
    if os.path.exists(VOCAB_PATH):
        for line in open(VOCAB_PATH, encoding="utf-8"):
            t = line.strip()
            if PURE_CN.match(t):
                vocab.add(t)
    return vocab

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

def norm(s):
    if not isinstance(s, str): return ""
    return re.sub(r"\s+", "", s)

def split_aliases(s):
    # 仅在字符串内用常见分隔符切分，剔除空项
    parts = re.split(r"[、，,;/｜|/（）()\[\]【】«»<>《》]", s)
    return [p.strip() for p in parts if p.strip()]

def main():
    vocab = load_vocab()
    term_map = {}  # std -> {"type":"mineral","aliases":set()}
    alias_to_stds = {}  # 用于冲突消解

    def add(std, a):
        if not PURE_CN.match(std): return
        if not PURE_CN.match(a): return
        std_in = (std in vocab) if vocab else True
        ali_in = (a in vocab) if vocab else True
        # 词表优先：std 不在、alias 在 -> 对调；若都不在 -> 跳过
        if vocab:
            if not std_in and ali_in:
                std, a = a, std
                std_in, ali_in = True, False
            if not std_in and not ali_in:
                return
        ent = term_map.setdefault(std, {"type":"mineral","aliases":set([std])})
        ent["aliases"].add(a)
        alias_to_stds.setdefault(a, set()).add(std)

    files = []
    for d in DATA_DIRS:
        if os.path.isdir(d):
            files.extend(glob.glob(os.path.join(d, "*.json")))

    for fp in files:
        for rec in iter_json_records(fp):
            std = rec.get("中文名") or rec.get("title") or rec.get("name")
            std = norm(std)
            if not PURE_CN.match(std):  # 标准名必须合规
                continue
            # 收集别名
            alis = []
            for k in ["别名","又称"]:
                v = rec.get(k)
                if isinstance(v, str):
                    alis += split_aliases(v)

            if alis:
                for a in alis:
                    a = norm(a)
                    if a and a != std:
                        add(std, a)
            else:
                # 没有别名时，仅当标题在词表中才注册为标准名
                if vocab and (std in vocab):
                    term_map.setdefault(std, {"type":"mineral","aliases":set([std])})

    # 加入人工小表
    for std, alis in CURATED.items():
        term_map.setdefault(std, {"type":"mineral","aliases":set([std])})
        for a in alis:
            add(std, a)

    # 冲突消解：若同一别名指向多个标准，保留“最短标准名”
    for a, stds in list(alias_to_stds.items()):
        if len(stds) <= 1: continue
        best = sorted(stds, key=lambda x:(len(x), x))[0]
        for s in list(stds):
            if s == best: continue
            if s in term_map:
                term_map[s]["aliases"].discard(a)

    # 添加“强制降级映射”，把错误的“俗称标准名”合并回规范名
    FORCE_STD = {
        "雨花石": "文石",
        "凹凸棒土": "坡缕石",
        "凹凸棒石": "坡缕石",
    }

    for bad, good in list(FORCE_STD.items()):
        if bad in term_map:
            ent_bad = term_map.pop(bad)
            ent_good = term_map.setdefault(good, {"type":"mineral","aliases": set([good])})
            ent_good["aliases"].update(ent_bad["aliases"])
            ent_good["aliases"].add(bad)

    # 输出
    out = {}
    for k, v in term_map.items():
        out[k] = {"type": v["type"], "aliases": sorted(v["aliases"])}
    json.dump(out, open(OUT_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"term_map saved: {OUT_PATH} | entries={len(out)}")

if __name__ == "__main__":
    main()