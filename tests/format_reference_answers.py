import pandas as pd
import json

# --- Configuration ---
RAW_RESULTS_FILE = 'tests/reference_answers_raw.csv'
DATASET_FILE = 'tests/evaluation_dataset.csv'
OUTPUT_SUGGESTION_FILE = 'tests/standard_answers_suggestion.csv'

def parse_response(response_str):
    """
    Parses the 'full_response' JSON string to extract structured attributes from KG
    and semantic details from RAG.
    """
    try:
        # 核心修正：数据嵌套在 'data' -> 'answers' -> 'kg'/'rag' 路径下
        data = json.loads(response_str).get('data', {})
        answers = data.get('answers', {})
        
        # Extract structured attributes from kg_answer
        structured_attributes = []
        # 修正路径：从 answers 中获取 kg_answer
        kg_answer_data = answers.get('kg', {})
        kg_answer = kg_answer_data.get('knowledge_nodes')
        if isinstance(kg_answer, list):
            for item in kg_answer:
                if isinstance(item, dict):
                    # 兼容两种可能的实体键 'entity' 或 'mineral'
                    entity = item.get('entity') or item.get('mineral')
                    # 兼容两种可能的属性键 'properties' 或直接的键值对
                    properties = item.get('properties')
                    if not properties: # 如果没有 properties 字典，则 item 本身就是属性字典
                        properties = item

                    if entity and properties:
                        for key, value in properties.items():
                             # 排除实体键自身，避免 "辉锑矿-entity-辉锑矿" 这样的重复信息
                            if value and key not in ['entity', 'mineral']:
                                structured_attributes.append(f"{entity}-{key}-{value}")
                    elif properties: # 处理没有顶层entity的场景, e.g., [{'mineral': '磷氢镁石'}]
                        for key, value in properties.items():
                            if value and key in ['entity', 'mineral']:
                                # 直接使用value作为实体，并标记其类型
                                structured_attributes.append(f"{value}-{key}")


        # Extract semantic details from rag_answer
        semantic_details = []
        # 修正路径：从 answers 中获取 rag_answer
        rag_answer_data = answers.get('rag', {})
        rag_answer = rag_answer_data.get('answer')
        if isinstance(rag_answer, str) and rag_answer.strip():
             # Simple extraction: take the whole answer.
             # For more complex scenarios, sentence splitting or summarization might be needed.
            semantic_details.append(rag_answer.strip().replace('\n', ' '))

        return sorted(list(set(structured_attributes))), sorted(list(set(semantic_details)))

    except (json.JSONDecodeError, AttributeError, TypeError):
        return [], []

def main():
    """
    Reads raw reference results, processes them, and generates a formatted suggestion file
    for creating standard answers.
    """
    print(f"正在读取原始参考数据: {RAW_RESULTS_FILE}")
    df_raw = pd.read_csv(RAW_RESULTS_FILE)
    
    # Pivot the table to have one row per query with kg and rag results in columns
    df_pivot = df_raw.pivot(index='query', columns='mode', values='full_response').reset_index()
    df_pivot.rename(columns={'kg_only': 'kg_response', 'rag_only': 'rag_response'}, inplace=True)

    print("正在解析 KG 和 RAG 的输出...")
    # Parse KG results
    kg_parsed = df_pivot['kg_response'].apply(parse_response)
    df_pivot['kg_structured_attributes'] = kg_parsed.apply(lambda x: x[0])
    
    # Parse RAG results
    rag_parsed = df_pivot['rag_response'].apply(parse_response)
    df_pivot['rag_semantic_details'] = rag_parsed.apply(lambda x: x[1])

    print("正在生成建议的标准答案格式...")
    # Generate a suggested standard answer string
    def create_suggestion(row):
        kg_attrs = row['kg_structured_attributes']
        rag_details = row['rag_semantic_details']
        
        suggestion_parts = []
        if kg_attrs:
            # Format lists for direct use in Python/Pandas eval()
            kg_str = str(kg_attrs).replace("'", "\\'") # Escape single quotes if necessary
            suggestion_parts.append(f"结构化：{kg_str}")
        
        if rag_details:
            rag_str = str(rag_details).replace("'", "\\'")
            suggestion_parts.append(f"语义：{rag_str}")
            
        return "; ".join(suggestion_parts)

    df_pivot['suggested_standard_answer'] = df_pivot.apply(create_suggestion, axis=1)

    # Merge with original intent_type from the dataset
    df_dataset = pd.read_csv(DATASET_FILE)[['query', 'intent_type']]
    df_final = pd.merge(df_dataset, df_pivot, on='query', how='left')
    
    # Select and reorder columns for the final output
    output_columns = [
        'query', 
        'intent_type', 
        'kg_structured_attributes', 
        'rag_semantic_details', 
        'suggested_standard_answer'
    ]
    df_output = df_final[output_columns]
    
    # Convert list columns to a more readable string format for the CSV
    df_output['kg_structured_attributes'] = df_output['kg_structured_attributes'].apply(lambda x: json.dumps(x, ensure_ascii=False, indent=2))
    df_output['rag_semantic_details'] = df_output['rag_semantic_details'].apply(lambda x: json.dumps(x, ensure_ascii=False, indent=2))


    df_output.to_csv(OUTPUT_SUGGESTION_FILE, index=False, encoding='utf-8-sig')
    
    print("-" * 50)
    print(f"成功！标准答案建议文件已生成: {OUTPUT_SUGGESTION_FILE}")
    print("下一步操作:")
    print("1. 打开 " + OUTPUT_SUGGESTION_FILE)
    print("2. 审阅 'suggested_standard_answer' 列的内容。")
    print("3. 将您确认后的最终版本，复制并粘贴到 'evaluation_dataset.csv' 文件的 'standard_answer' 列中。")
    print("-" * 50)


if __name__ == "__main__":
    main()
