import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

import requests
from tqdm import tqdm

# --- Configuration for this specific task ---
API_URL = "http://127.0.0.1:5001/api/unified-qa"
DATASET_PATH = "tests/evaluation_dataset.csv"
RESULTS_PATH = "tests/reference_answers_raw.csv"
MAX_WORKERS = 4 # Increased workers for faster processing
MODES_TO_GENERATE = ["kg_only", "rag_only"]


def read_dataset(path: str) -> List[Dict]:
    """Reads the evaluation dataset from a CSV file."""
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [row for row in reader]


def run_query(session: requests.Session, api_url: str, query_data: Dict, mode: str) -> Dict:
    """Sends a single query to the API and returns the result."""
    query = query_data.get("query")
    payload = {
        "query": query,
        "route_mode": mode
    }
    start_time = time.perf_counter()
    try:
        response = session.post(api_url, json=payload, timeout=600)
        response.raise_for_status()
        response_data = response.json()
        end_time = time.perf_counter()

        return {
            "query": query,
            "mode": mode,
            "full_response": json.dumps(response_data, ensure_ascii=False),
        }
    except requests.exceptions.RequestException as e:
        end_time = time.perf_counter()
        return {
            "query": query,
            "mode": mode,
            "full_response": json.dumps({"error": str(e)}, ensure_ascii=False),
        }


def write_results(path: str, results: List[Dict]):
    """Writes the results to a CSV file."""
    if not results:
        return
    
    fieldnames = results[0].keys()
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    dataset = read_dataset(DATASET_PATH)

    print(f"为生成标准答案参考，已加载 {len(dataset)} 条查询，源文件: {DATASET_PATH}")
    print(f"API 端点: {API_URL}")
    print(f"将要执行的模式: {MODES_TO_GENERATE}")
    print(f"原始结果将保存至: {RESULTS_PATH}")

    results = []
    with requests.Session() as session:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_to_query = {}
            for row in dataset:
                for mode in MODES_TO_GENERATE:
                    future = executor.submit(run_query, session, API_URL, row, mode)
                    future_to_query[future] = row
            
            for future in tqdm(as_completed(future_to_query), total=len(future_to_query), desc="生成KG和RAG参考答案"):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as exc:
                    query_data = future_to_query[future]
                    print(f'查询 "{query_data["query"]}" 发生异常: {exc}')

    write_results(RESULTS_PATH, results)
    print(f"\n参考答案原始数据已生成完毕，并保存至 {RESULTS_PATH}")
