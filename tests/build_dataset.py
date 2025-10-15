import csv
import json
import os
from typing import List, Dict


SOURCE_RAG = r'E:\multi-source-mineral-qa\rag\QA_main\final.csv'
SOURCE_KG_JSON = r'E:\multi-source-mineral-qa\knowledge_graph\dataset\mineral_qa_dataset_v2_with_natural.json'
REL_RAG = os.path.join('rag', 'QA_main', 'final.csv')
REL_KG_JSON = os.path.join('knowledge_graph', 'dataset', 'mineral_qa_dataset_v2_with_natural.json')
OUTPUT = os.path.join('tests', 'evaluation_dataset.csv')


def normalize_text(s: str) -> str:
    if not isinstance(s, str):
        return ''
    return s.strip()


def decide_golden_path(question: str) -> str:
    q = question or ''
    # Heuristic routing aligned with our router prompt
    kg_keys = [
        '晶系', '晶类', '分类', '共伴生', '属于', '化学式', '硬度', '颜色', '比重', '密度', '解理', '折射率',
        '英文名', '外文名', '别名', 'CAS'
    ]
    rag_keys = [
        '用途', '应用', '简介', '是什么', '为什么', '方法', '步骤', '区别', '对比', '注意事项',
        '产地', '保存单位', '馆藏', '标本'
    ]

    if any(k in q for k in kg_keys):
        return 'KG'
    if any(k in q for k in rag_keys):
        return 'RAG'
    # default conservative: treat as RAG (open-ended)
    return 'RAG'


def read_csv_rows(path: str, expected_fields: List[str]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    if not os.path.exists(path):
        return rows
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            # Only keep expected fields if present
            rows.append({k: r.get(k, '') for k in expected_fields})
    return rows


def read_jsonl_kg_questions(path: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    if not os.path.exists(path):
        return rows
    kg_type_keys = [
        '晶系', '晶类', '分类', '共伴生', '属于', '化学式', '硬度', '颜色', '比重', '密度', '解理', '折射率',
        '矿物', '属性', '关系', '路径'
    ]
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            q = (obj.get('question') or '').strip()
            a = (obj.get('answer') or '').strip()
            qa_type = (obj.get('qa_type') or '').strip()
            if not q or not a:
                continue
            # 判定为KG类：qa_type或问题中出现结构化关键词
            is_kg = any(k in qa_type for k in kg_type_keys) or decide_golden_path(q) == 'KG'
            if is_kg:
                rows.append({'query': q, 'answer': a})
    return rows


def build_dataset() -> None:
    # 路径回退（相对路径）
    global SOURCE_RAG, SOURCE_KG_JSON
    if not os.path.exists(SOURCE_RAG):
        SOURCE_RAG = REL_RAG
    if not os.path.exists(SOURCE_KG_JSON):
        SOURCE_KG_JSON = REL_KG_JSON

    # Read RAG (non-vector) source
    rag_rows = read_csv_rows(SOURCE_RAG, ['query', 'answer'])
    # Read KG questions from mineral_qa jsonl
    kg_rows = read_jsonl_kg_questions(SOURCE_KG_JSON)

    merged: List[Dict[str, str]] = []
    seen_q = set()

    def add_item(question: str, answer: str, default_path: str, src: str):
        q = normalize_text(question)
        a = normalize_text(answer)
        if not q or q in seen_q:
            return
        seen_q.add(q)
        golden_path = decide_golden_path(q) if default_path == 'AUTO' else default_path
        merged.append({
            'question': q,
            'golden_answer': a,
            'golden_path': golden_path,
            'source': src,
        })

    # From final.csv → default RAG, but still allow heuristic to adjust via AUTO if desired
    for r in rag_rows:
        add_item(r.get('query', ''), r.get('answer', ''), 'RAG', 'final.csv')

    # From mineral_qa jsonl → 强制标注为 KG
    for r in kg_rows:
        add_item(r.get('query', ''), r.get('answer', ''), 'KG', 'mineral_qa_jsonl')

    # Assign IDs and write output
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, 'w', encoding='utf-8', newline='') as f:
        fieldnames = ['id', 'question', 'golden_path', 'source']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, item in enumerate(merged, start=1):
            writer.writerow({
                'id': i,
                'question': item['question'],
                'golden_path': item['golden_path'],
                'source': item['source'],
                # 'reference_evidence': item.get('reference_evidence','')
            })

    print(f"Wrote {len(merged)} rows to {OUTPUT}")


if __name__ == '__main__':
    build_dataset()


