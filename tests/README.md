# 矿物问答系统评估框架

该框架用于对多源矿物问答（Unified QA）系统进行批量测试和性能评估。

## 1. 准备评估数据集

- **文件**: `evaluation_dataset.csv`
- **目的**: 提供用于测试的查询语料。
- **操作**:
    1. 该文件已由 `KG-FOCUSED.txt`, `RAG-Focused.txt`, `Hybrid.txt` 三个文件自动生成。
    2. **【需要人工操作】**: 请矿物学专家或领域知识工程师手动填写 `standard_answer` 列。这一列是评估答案准确率的黄金标准。

## 2. 执行批量测试

- **脚本**: `batch_test.py`
- **目的**: 自动化地向 `unified_qa` API 发送所有测试查询，并记录返回结果。
- **启动命令**:
  ```bash
  python tests/batch_test.py --api_url http://127.0.0.1:5003/unified_qa --max_workers 4
  ```
- **参数说明**:
    - `--api_url`: 指定 `unified_qa` 服务的 URL。默认为 `http://127.0.0.1:5003/unified_qa`。
    - `--dataset_path`: 评估数据集的路径。默认为 `tests/evaluation_dataset.csv`。
    - `--results_path`: 保存原始测试结果的路径。默认为 `tests/evaluation_results.csv`。
    - `--max_workers`: 并发请求数，可根据机器性能调整。默认为 1。
- **输出**:
    - `evaluation_results.csv`: 包含每个查询的系统答案、响应时间、状态等详细信息的原始结果文件。

## 3. 分析效率指标并准备评分

- **脚本**: `score_and_analyze.py`
- **目的**:
    1. 计算效率指标（如成功率、平均响应时间）。
    2. 生成一份中间文件，用于人工或自动评分。
- **启动命令**:
  ```bash
  python tests/score_and_analyze.py
  ```
- **参数说明**:
    - `--results_path`: `batch_test.py` 生成的原始结果文件路径。默认为 `tests/evaluation_results.csv`。
    - `--analysis_report_path`: 保存分析报告的路径。默认为 `tests/evaluation_analysis_report.txt`。
- **输出**:
    - `evaluation_analysis_report.txt`: 包含成功率、平均响应时间等总体和分类指标的文本报告。
    - `evaluation_results_scored.csv`: 在原始结果基础上增加了 `manual_score` 列。

## 4. 人工评分与最终分析

- **文件**: `evaluation_results_scored.csv`
- **目的**: 对系统答案的准确性进行评分。
- **操作**:
    1. **【需要人工操作】**: 打开 `evaluation_results_scored.csv` 文件。
    2. 对比 `system_answer` 和 `standard_answer` 列。
    3. 在 `manual_score` 列中填入分数。评分标准建议：
        - `1`: 完全正确。结构化属性全对，语义细节无关键错误。
        - `0.5`: 部分正确。核心实体正确，但部分属性或细节有误或缺失。
        - `0`: 完全错误。
- **最终分析**:
    - 在完成人工评分后，可以进一步使用 `final_analyzer.py` 脚本来计算准确率、F1值等核心性能指标。

## 评估流程总结

1.  **准备**: 人工填写 `evaluation_dataset.csv` 中的 `standard_answer`。
2.  **测试**: 运行 `batch_test.py` 获取系统原始输出。
3.  **初部分析**: 运行 `score_and_analyze.py` 得到效率报告和待评分文件。
4.  **评分**: 人工完成 `evaluation_results_scored.csv` 中的 `manual_score` 填写。
5.  **最终分析**: （待定）运行 `final_analyzer.py` 计算最终的核心性能指标。
