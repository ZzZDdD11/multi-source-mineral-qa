import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

import requests
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Batch test script for Unified QA API.")
    parser.add_argument("--api_url", type=str, default="http://127.0.0.1:5001/api/unified-qa", help="URL of the Unified QA API.")
    parser.add_argument("--dataset_path", type=str, default="tests/evaluation_dataset.csv", help="Path to the evaluation dataset CSV file.")
    parser.add_argument("--results_path", type=str, default="tests/evaluation_results.csv", help="Path to save the evaluation results.")
    parser.add_argument("--max_workers", type=int, default=1, help="Number of concurrent workers for sending requests.")
    return parser.parse_args()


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
        response.raise_for_status()  # Raise HTTPError for bad responses (4xx or 5xx)
        response_data = response.json()
        end_time = time.perf_counter()

        return {
            "query": query,
            "mode": mode,
            "intent_type": query_data.get("intent_type"),
            "standard_answer": query_data.get("standard_answer"),
            "system_answer": response_data.get("data", {}).get("answer", ""),
            "response_time_ms": (end_time - start_time) * 1000,
            "status": "success",
            "error_message": "",
            "full_response": json.dumps(response_data, ensure_ascii=False),
        }
    except requests.exceptions.RequestException as e:
        end_time = time.perf_counter()
        return {
            "query": query,
            "mode": mode,
            "intent_type": query_data.get("intent_type"),
            "standard_answer": query_data.get("standard_answer"),
            "system_answer": "",
            "response_time_ms": (end_time - start_time) * 1000,
            "status": "error",
            "error_message": str(e),
            "full_response": "",
        }


def write_results(path: str, results: List[Dict]):
    """Writes the evaluation results to a CSV file."""
    if not results:
        return
    
    fieldnames = results[0].keys()
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    args = parse_args()
    dataset = read_dataset(args.dataset_path)

    print(f"Loaded {len(dataset)} queries from {args.dataset_path}")
    print(f"API endpoint: {args.api_url}")
    print(f"Saving results to: {args.results_path}")
    print(f"Using {args.max_workers} concurrent workers.")

    MODES_TO_TEST = ["kg_only", "rag_only", "hybrid", "auto"]
    print(f"Modes to test: {MODES_TO_TEST}")

    results = []
    with requests.Session() as session:
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            
            future_to_query = {}
            for row in dataset:
                for mode in MODES_TO_TEST:
                    future = executor.submit(run_query, session, args.api_url, row, mode)
                    future_to_query[future] = row

            
            # Use tqdm to show progress
            for future in tqdm(as_completed(future_to_query), total=len(future_to_query), desc="Running queries"):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as exc:
                    query_data = future_to_query[future]
                    print(f'{query_data["query"]} generated an exception: {exc}')


    # Sort results by the original order in the dataset if necessary (optional)
    # For simplicity, we are just appending as they complete.

    write_results(args.results_path, results)
    print(f"\nBatch test finished. Results saved to {args.results_path}")