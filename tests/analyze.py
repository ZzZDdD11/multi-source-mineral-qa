import argparse
import json
import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser(description="Analyze and structure evaluation results.")
    parser.add_argument("--results_path", type=str, default="tests/evaluation_results.csv", help="Path to the raw evaluation results CSV file.")
    parser.add_argument("--output_path", type=str, default="tests/evaluation_analysis.csv", help="Path to save the structured analysis file.")
    return parser.parse_args()

def parse_system_output(full_response_str: str):
    """Parses the full JSON response to extract structured and semantic details."""
    structured = []
    semantic = []

    if not full_response_str or pd.isna(full_response_str):
        return "无", "无"

    try:
        response_data = json.loads(full_response_str)
        answers = response_data.get("data", {}).get("answers", {})
        
        # Extract KG answer as structured data
        kg_answer = answers.get("kg", {}).get("answer")
        if kg_answer and "调用失败" not in str(kg_answer):
            structured.append(str(kg_answer))
            
        # Extract RAG answer as semantic data
        rag_answer = answers.get("rag", {}).get("answer")
        if rag_answer and "调用失败" not in str(rag_answer):
            semantic.append(str(rag_answer))

        structured_text = " | ".join(structured).strip() or "无"
        semantic_text = " | ".join(semantic).strip() or "无"

        return structured_text, semantic_text

    except (json.JSONDecodeError, AttributeError):
        # If parsing fails, return the raw final answer for manual inspection
        final_answer = "解析 full_response 失败"
        try:
            response_data = json.loads(full_response_str)
            final_answer = response_data.get("data", {}).get("final_answer", "无法提取 final_answer")
        except:
            pass
        return "解析失败", final_answer

def main():
    args = parse_args()
    
    try:
        results_df = pd.read_csv(args.results_path)
    except FileNotFoundError:
        print(f"Error: Results file not found at {args.results_path}")
        return

    analysis_data = []
    
    # Sort by query to group results together
    results_df = results_df.sort_values(by=['query', 'mode']).reset_index()

    for idx, row in results_df.iterrows():
        structured_out, semantic_out = parse_system_output(row['full_response'])
        
        is_timeout_or_empty = "error" in str(row.get('status')) or not row.get('system_answer')
        
        # Map internal mode names to user-facing names
        mode_map = {
            "kg_only": "only KG",
            "rag_only": "only RAG",
            "hybrid": "both",
            "auto": "auto"
        }
        
        analysis_data.append({
            "查询 ID": f"Q{row['index']//4 + 1:03d}", # Group by 4 modes
            "查询文本": row['query'],
            "组别": mode_map.get(row['mode'], row['mode']),
            "系统输出结果（结构化属性）": structured_out,
            "系统输出结果（语义细节）": semantic_out,
            "专家标注标准答案（结构化属性）": "",
            "专家标注标准答案（语义细节）": "",
            "超时 / 空结果标记": "是" if is_timeout_or_empty else "无"
        })
        
    output_df = pd.DataFrame(analysis_data)
    output_df.to_csv(args.output_path, index=False, encoding='utf-8-sig')
    print(f"Analysis file created at {args.output_path}")

if __name__ == "__main__":
    main()
