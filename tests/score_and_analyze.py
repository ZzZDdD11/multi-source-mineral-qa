import pandas as pd
import json
import numpy as np
import os
from datetime import datetime

# --- 配置 ---
# 输入文件：由 batch_test.py 生成的原始结果
INPUT_RAW_RESULTS_FILE = 'tests/evaluation_results_small.csv'
# 输入文件：包含标准答案的数据集
INPUT_DATASET_FILE = 'tests/evaluation_dataset_small.csv'
# 中间文件/最终输入文件：需要人工评分的文件
MANUAL_SCORED_FILE = 'tests/evaluation_results_small_scored.csv'
# 输出文件：最终的分析报告
OUTPUT_REPORT_FILE = 'tests/evaluation_analysis_report.txt'

TIMEOUT_THRESHOLD_MS = 15000  # 超时阈值，例如15秒

def parse_response(response_str):
    """解析 full_response 字符串，提取关键信息"""
    try:
        data = json.loads(response_str)
        
        # 提取结构化属性
        structured_attributes = []
        if data.get('kg_answer') and isinstance(data['kg_answer'], list):
            for item in data['kg_answer']:
                if isinstance(item, dict):
                    # 格式：{'entity': '辉锑矿', 'properties': {'晶系': '斜方晶系', ...}}
                    entity = item.get('entity', '')
                    properties = item.get('properties', {})
                    if entity and properties:
                        for key, value in properties.items():
                            structured_attributes.append(f"{entity}-{key}-{value}")
        
        # 提取语义细节
        semantic_details = []
        if data.get('rag_answer') and data['rag_answer'].get('answer'):
            # 简化处理，将RAG答案视为一个整体语义细节
            # 更精细的解析可能需要NLP技术
            rag_answer_text = data['rag_answer']['answer'].strip()
            if rag_answer_text:
                semantic_details.append(rag_answer_text)

        # 提取最终答案
        final_answer = data.get('final_answer', 'N/A').strip()

        return final_answer, sorted(list(set(structured_attributes))), sorted(list(set(semantic_details)))
    
    except (json.JSONDecodeError, AttributeError, TypeError):
        return 'Response Parse Error', [], []


def generate_scorable_file():
    """
    第一阶段：生成待评分文件 (evaluation_results_small_scored.csv)
    合并原始测试结果和标准答案，并添加 manual_score 列。
    """
    print(f"正在生成待评分文件: {MANUAL_SCORED_FILE}")
    if not os.path.exists(INPUT_RAW_RESULTS_FILE):
        print(f"错误：找不到原始结果文件 {INPUT_RAW_RESULTS_FILE}。请先运行 batch_test.py。")
        return
    if not os.path.exists(INPUT_DATASET_FILE):
        print(f"错误：找不到数据集文件 {INPUT_DATASET_FILE}。")
        return

    df_results = pd.read_csv(INPUT_RAW_RESULTS_FILE)
    df_dataset = pd.read_csv(INPUT_DATASET_FILE)

    # 解析 full_response
    parsed_data = df_results['full_response'].apply(parse_response)
    df_results[['final_answer', 'structured_attributes', 'semantic_details']] = pd.DataFrame(parsed_data.tolist(), index=df_results.index)
    
    # 将列表转换为字符串以便在CSV中存储
    df_results['structured_attributes'] = df_results['structured_attributes'].apply(lambda x: json.dumps(x, ensure_ascii=False))
    df_results['semantic_details'] = df_results['semantic_details'].apply(lambda x: json.dumps(x, ensure_ascii=False))


    # 合并标准答案
    df_merged = pd.merge(df_results, df_dataset[['query', 'standard_answer']], on='query', how='left')

    # 添加 manual_score 列并设置默认值为空
    df_merged['manual_score'] = ''
    
    # 重新排序列
    output_columns = [
        'query_id', 'query', 'mode', 'final_answer', 
        'structured_attributes', 'semantic_details', 'standard_answer', 'manual_score',
        'response_time_ms', 'is_timeout', 'is_empty', 'full_response'
    ]
    df_final = df_merged[output_columns]

    df_final.to_csv(MANUAL_SCORED_FILE, index=False, encoding='utf-8-sig')
    print("-" * 50)
    print(f"文件 '{MANUAL_SCORED_FILE}' 已生成。")
    print("请打开此文件，手动完成以下操作：")
    print("1. 在 'manual_score' 列中，为每个查询结果评分（1 表示正确，0 表示不正确）。")
    print("2. 检查 'standard_answer' 列是否已正确填充。")
    print("3. 完成后，请重新运行此脚本以生成最终的分析报告。")
    print("-" * 50)


def calculate_metrics():
    """
    第二阶段：读取评分后的文件，计算所有指标并生成报告。
    """
    print(f"正在读取已评分文件: {MANUAL_SCORED_FILE}")
    if not os.path.exists(MANUAL_SCORED_FILE):
        print(f"错误：找不到已评分文件 {MANUAL_SCORED_FILE}。")
        print("请先运行此脚本一次以生成该文件，然后手动评分。")
        return

    df = pd.read_csv(MANUAL_SCORED_FILE)

    # 检查 manual_score 是否已填写
    if df['manual_score'].isnull().all() or df['manual_score'].astype(str).str.strip().eq('').all():
        print("警告：'manual_score' 列为空。所有准确率相关指标将为 0。")
        print("请先手动为 " + MANUAL_SCORED_FILE + " 文件评分。")
        df['manual_score'].fillna(0, inplace=True) # 填充为0以避免计算错误
    
    # 将 manual_score 转换为数值类型
    df['manual_score'] = pd.to_numeric(df['manual_score'], errors='coerce').fillna(0)

    # --- 辅助函数：用于解析和比较条目 ---
    def safe_json_loads(s):
        try:
            return json.loads(s) if isinstance(s, str) else (s if isinstance(s, list) else [])
        except (json.JSONDecodeError, TypeError):
            return []

    def parse_standard_answer(sa_str):
        # 这是一个简化的解析器，需要根据 standard_answer 的实际格式进行调整
        # 假设格式： "结构化：[条目1, 条目2]; 语义：[描述1, 描述2]"
        # 示例："结构化：['粒铁矾-晶系-三方晶系']; 语义：['颜色为黄色']"
        if not isinstance(sa_str, str):
            return [], []
        
        structured = []
        semantic = []
        
        try:
            if '结构化：' in sa_str:
                struct_part = sa_str.split('结构化：')[1].split(';')[0]
                # 使用正则表达式或更稳健的方法来提取列表内容
                structured = eval(struct_part) if '[' in struct_part else [struct_part.strip()]
            
            if '语义：' in sa_str:
                semantic_part = sa_str.split('语义：')[1]
                semantic = eval(semantic_part) if '[' in semantic_part else [semantic_part.strip()]

        except Exception:
             # 如果解析失败，返回空列表
            return [], []

        return structured, semantic

    # --- 逐行计算 F1 值所需的基础数据 ---
    tp_list, fp_list, fn_list = [], [], []
    tp_structured_list, fp_structured_list, fn_structured_list = [], [], []
    tp_semantic_list, fp_semantic_list, fn_semantic_list = [], [], []

    for _, row in df.iterrows():
        # 获取系统输出条目
        system_structured = set(safe_json_loads(row['structured_attributes']))
        system_semantic = set(safe_json_loads(row['semantic_details']))
        
        # 获取标准答案条目
        standard_structured, standard_semantic = parse_standard_answer(row['standard_answer'])
        standard_structured = set(standard_structured)
        standard_semantic = set(standard_semantic)

        # 计算结构化指标
        tp_s = len(system_structured.intersection(standard_structured))
        fp_s = len(system_structured.difference(standard_structured))
        fn_s = len(standard_structured.difference(system_structured))
        tp_structured_list.append(tp_s)
        fp_structured_list.append(fp_s)
        fn_structured_list.append(fn_s)

        # 计算语义指标
        tp_m = len(system_semantic.intersection(standard_semantic))
        fp_m = len(system_semantic.difference(standard_semantic))
        fn_m = len(standard_semantic.difference(system_semantic))
        tp_semantic_list.append(tp_m)
        fp_semantic_list.append(fp_m)
        fn_semantic_list.append(fn_m)

        # 计算总体指标
        tp_list.append(tp_s + tp_m)
        fp_list.append(fp_s + fp_m)
        fn_list.append(fn_s + fn_m)

    df['tp'] = tp_list
    df['fp'] = fp_list
    df['fn'] = fn_list
    df['tp_structured'] = tp_structured_list
    df['fp_structured'] = fp_structured_list
    df['fn_structured'] = fn_structured_list
    df['tp_semantic'] = tp_semantic_list
    df['fp_semantic'] = fp_semantic_list
    df['fn_semantic'] = fn_semantic_list

    # --- 按 'mode' 分组计算最终指标 ---
    results = {}
    grouped = df.groupby('mode')

    for mode, group in grouped:
        total_queries = len(group)
        
        # 1. 准确率 (Accuracy)
        correct_queries = group['manual_score'].sum()
        accuracy = (correct_queries / total_queries) * 100 if total_queries > 0 else 0

        # 2. F1 值
        total_tp = group['tp'].sum()
        total_fp = group['fp'].sum()
        total_fn = group['fn'].sum()
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) * 100 if (precision + recall) > 0 else 0
        
        # 3. 关系推理准确率
        total_tp_s = group['tp_structured'].sum()
        total_fp_s = group['fp_structured'].sum()
        # 仅在模式应该输出结构化数据时计算
        rel_accuracy = (total_tp_s / (total_tp_s + total_fp_s)) * 100 if (total_tp_s + total_fp_s) > 0 else (100 if mode in ['auto', 'both', 'kg_only'] and total_queries > 0 and (group['tp_structured'].sum() + group['fp_structured'].sum() + group['fn_structured'].sum()) == 0 else 0)
        
        # 4. 语义匹配准确率
        total_tp_m = group['tp_semantic'].sum()
        total_fp_m = group['fp_semantic'].sum()
         # 仅在模式应该输出语义数据时计算
        sem_accuracy = (total_tp_m / (total_tp_m + total_fp_m)) * 100 if (total_tp_m + total_fp_m) > 0 else (100 if mode in ['rag_only', 'auto', 'both'] and total_queries > 0 and (group['tp_semantic'].sum() + group['fp_semantic'].sum() + group['fn_semantic'].sum()) == 0 else 0)

        # 5. 平均响应时间
        avg_response_time = group['response_time_ms'].mean()

        # 6. 检索成功率
        # 重新计算 is_timeout
        group['is_timeout_calc'] = group['response_time_ms'] > TIMEOUT_THRESHOLD_MS
        successful_queries = total_queries - group['is_timeout_calc'].sum() - group['is_empty'].sum()
        success_rate = (successful_queries / total_queries) * 100 if total_queries > 0 else 0

        results[mode] = {
            "准确率 (%)": f"{accuracy:.2f}",
            "F1值 (%)": f"{f1_score:.2f}",
            "关系推理准确率 (%)": f"{rel_accuracy:.2f}" if mode in ['kg_only', 'auto', 'both'] else "-",
            "语义匹配准确率 (%)": f"{sem_accuracy:.2f}" if mode in ['rag_only', 'auto', 'both'] else "-",
            "平均响应时间 (ms)": f"{avg_response_time:.2f}",
            "检索成功率 (%)": f"{success_rate:.2f}"
        }

    # --- 生成并保存报告 ---
    report_df = pd.DataFrame(results).T
    report_content = f"""
# HM-RAG 系统评估分析报告
生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
数据源: {MANUAL_SCORED_FILE}
超时阈值: {TIMEOUT_THRESHOLD_MS} ms

## 核心性能指标汇总
{report_df.to_markdown()}

## 关键发现
- **(请在此处手动填写您的分析)**
- 例如：'both' 模式在准确率和F1值上显著优于其他模式，证明了双源融合的有效性。
- 例如：'only_kg' 模式在关系推理上表现完美，但无法回答语义问题，导致其在混合查询上的准确率为0。
- 例如：'auto' 模式的性能与 'both' 存在差距，可能原因在于意图识别模块在某些复杂查询上未能准确路由到双源检索。

## 下一步建议
- **(请在此处手动填写您的建议)**
- 例如：优化意图分类模型，提高对混合类查询的识别准确率。
- 例如：针对 'rag_only' 模式的F1值进行分析，探究语义信息提取不完整的原因。
- 例如：扩充评估数据集，覆盖更多边缘和复杂的查询场景。
"""
    
    with open(OUTPUT_REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write(report_content)

    print("\n" + "="*80)
    print(f"评估报告已生成: {OUTPUT_REPORT_FILE}")
    print("="*80)
    print(report_content)


if __name__ == "__main__":
    if not os.path.exists(MANUAL_SCORED_FILE):
        # 如果不存在待评分文件，则执行第一阶段
        generate_scorable_file()
    else:
        # 如果存在待评分文件，则执行第二阶段
        # 再次检查 'manual_score' 列是否已填写
        temp_df = pd.read_csv(MANUAL_SCORED_FILE)
        if temp_df['manual_score'].isnull().all() or temp_df['manual_score'].astype(str).str.strip().eq('').all():
             print("-" * 50)
             print(f"文件 '{MANUAL_SCORED_FILE}' 已存在但 'manual_score' 列为空。")
             print("请先手动为该文件评分，然后重新运行此脚本。")
             print("-" * 50)
        else:
            calculate_metrics()