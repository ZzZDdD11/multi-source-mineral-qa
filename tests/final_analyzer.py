import argparse
import csv
from typing import Dict, List
import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser(description="Final analysis of scored evaluation results.")
    parser.add_argument("--scored_results_path", type=str, default="tests/evaluation_results_scored.csv", help="Path to the manually scored evaluation results CSV file.")
    parser.add_argument("--final_report_path", type=str, default="tests/final_analysis_report.txt", help="Path to save the final analysis report.")
    return parser.parse_args()

def main():
    args = parse_args()
    
    try:
        df = pd.read_csv(args.scored_results_path)
    except FileNotFoundError:
        print(f"Error: Scored results file not found at {args.scored_results_path}")
        print("Please run the scoring step first and ensure the file exists.")
        return

    # Basic validation
    if "manual_score" not in df.columns:
        print(f"Error: 'manual_score' column not found in {args.scored_results_path}")
        return
        
    # Drop rows where manual_score is not filled
    df.dropna(subset=['manual_score'], inplace=True)
    df = df[df['manual_score'] != '']
    
    if df.empty:
        print("No scored results to analyze. Please fill in the 'manual_score' column.")
        return

    # Convert score to numeric, coercing errors
    df['manual_score'] = pd.to_numeric(df['manual_score'], errors='coerce')
    df.dropna(subset=['manual_score'], inplace=True)

    # Define 'correct' based on the score (e.g., score >= 1 is correct)
    df['is_correct'] = (df['manual_score'] >= 1).astype(int)
    
    # --- Calculate Metrics ---
    accuracy = df['is_correct'].mean()
    
    # For F1 score, we need precision and recall.
    # Precision: TP / (TP + FP). In our case, TP = correct, FP = incorrect.
    # Recall: TP / (TP + FN). TP = correct, FN = 0 (we assume all questions should have an answer).
    # So, Precision = Accuracy, Recall = 1 (if we got an answer).
    # This simplification might not be perfect. A better F1 requires more granular TP/FP/FN.
    # Let's define TP as getting a score of 1.
    true_positives = df[df['is_correct'] == 1].shape[0]
    # All returned answers are considered 'positive' predictions
    predicted_positives = len(df) 
    
    precision = true_positives / predicted_positives if predicted_positives > 0 else 0
    # Assume all relevant items were retrieved and answered
    recall = 1.0 
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0


    with open(args.final_report_path, "w", encoding="utf-8") as f:
        f.write("--- Final Performance Analysis Report ---\n\n")
        f.write("### Core Performance Metrics\n")
        f.write("-------------------------------------\n")
        f.write(f"Total Scored Queries:   {len(df)}\n")
        f.write(f"Overall Accuracy:       {accuracy:.2%}\n")
        f.write(f"Precision (Score >= 1): {precision:.2%}\n")
        f.write(f"F1 Score (Assumed R=1): {f1:.2%}\n")
        f.write("-------------------------------------\n\n")

        f.write("### Performance by Intent Type\n")
        
        accuracy_by_intent = df.groupby('intent_type')['is_correct'].mean()
        
        for intent, acc in accuracy_by_intent.items():
            f.write(f"  - Intent '{intent}':\n")
            f.write(f"    - Accuracy: {acc:.2%}\n")
        f.write("-------------------------------------\n\n")

    print(f"Final analysis report saved to {args.final_report_path}")


if __name__ == "__main__":
    main()


