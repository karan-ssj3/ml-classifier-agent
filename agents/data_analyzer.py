import sys
import os
import json
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from typing import Dict, Any, List
from workflows.state import WorkflowState
from workflows.llm_config import get_llm
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

def data_analyzer(state: WorkflowState) -> WorkflowState:
    """
    Analyze the dataset and generate a detailed summary for ML pipeline planning.
    
    Args:
        state: WorkflowState object with dataset path and user inputs.
    
    Returns:
        WorkflowState with data summary and logs.
    """
    file_path = state.dataset_path
    
    try:
        df = pd.read_csv(file_path)
        
        # Get target column
        target_col = state.user_input.get("target_col", None)
        
        # Basic stats
        rows = len(df)
        columns = df.columns.tolist()
        missing = (df.isna().sum() / rows * 100).round(2).to_dict()

        # Column type classification
        column_types = {}
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        bool_cols = df.select_dtypes(include=['bool']).columns.tolist()
        for col in columns:
            if col in numeric_cols:
                column_types[col] = "numeric"
            elif col in categorical_cols:
                column_types[col] = "categorical"
            elif col in bool_cols:
                column_types[col] = "boolean"
            else:
                column_types[col] = "other"

        # Numeric column profiling
        numeric_details = {}
        for col in numeric_cols:
            numeric_details[col] = {
                "missing_percent": missing.get(col, 0.0),
                "mean": float(df[col].mean()) if not df[col].isna().all() else None,
                "median": float(df[col].median()) if not df[col].isna().all() else None,
                "unique_values": df[col].nunique(),
                "is_likely_ordinal": df[col].nunique() < 10 and df[col].dtype in ['int64']
            }

        # Categorical column profiling
        categorical_details = {}
        for col in categorical_cols + bool_cols:
            unique_vals = df[col].nunique()
            categorical_details[col] = {
                "missing_percent": missing.get(col, 0.0),
                "unique_count": unique_vals,
                "unique_values": df[col].dropna().unique().tolist()[:10],
                "distribution": df[col].value_counts(normalize=True).round(3).to_dict(),
                "high_cardinality": unique_vals >= 10,
                "is_likely_ordinal": False
            }
            if col in ['education', 'month', 'day_of_week']:
                categorical_details[col]["is_likely_ordinal"] = True

        # Target column analysis
        target_analysis = {}
        if target_col and target_col in df.columns:
            target_analysis = {
                "distribution": df[target_col].value_counts(normalize=True).round(3).to_dict(),
                "unique_values": df[target_col].nunique(),
                "data_type": str(df[target_col].dtype),
                "missing_percent": missing.get(target_col, 0.0),
                "is_categorical": target_col in categorical_cols + bool_cols or (target_col in numeric_cols and df[target_col].nunique() < 10)
            }
        elif target_col:
            target_analysis = {"error": f"Target column '{target_col}' not found in dataset"}

        # Issue detection
        issues = []
        if any(v > 0 for v in missing.values()):
            issues.append("Missing values detected")
        if any(details.get("high_cardinality", False) for details in categorical_details.values()):
            issues.append("High-cardinality categorical columns detected")
        if target_col and target_col in df.columns:
            if target_analysis["unique_values"] < 2:
                issues.append(f"Target column '{target_col}' has only one unique value")
            if target_analysis["unique_values"] > 2:
                issues.append(f"Target column '{target_col}' suggests multiclass classification")
            if max(target_analysis["distribution"].values()) > 0.6:  # Lowered threshold
                issues.append(f"Class imbalance in target column '{target_col}'")

        # Structured summary for LLM
        structured_summary = {
            "rows": rows,
            "columns": columns,
            "missing_percent": missing,
            "column_types": column_types,
            "numeric_details": numeric_details,
            "categorical_details": categorical_details,
            "target_analysis": target_analysis,
            "issues": issues
        }

        # LLM-powered narrative
        prompt = PromptTemplate.from_template(
            """
You are a data scientist tasked with analyzing a dataset for a machine learning classification task.
Given the dataset profile below, generate detailed insights to guide preprocessing and modeling:
- Identify preprocessing needs for numeric columns (e.g., imputation with median, scaling).
- Identify preprocessing needs for categorical columns (e.g., imputation with mode, one-hot or label encoding based on cardinality, mapping for ordinal columns).
- Suggest handling for missing values and high-cardinality columns.
- Highlight potential issues (e.g., class imbalance, multiclass classification).
- Recommend preprocessing strategies (e.g., dropping columns with >90% missing values, encoding methods).

Dataset Profile (JSON):
{profile}

Output a detailed narrative summary in plain text, focusing on actionable insights for building a robust ML pipeline.
"""
        )
        llm_chain = prompt | get_llm()
        narrative_summary = llm_chain.invoke({"profile": json.dumps(structured_summary, indent=2)})

        # Update state
        state.data_summary = {
            "structured": structured_summary,
            "narrative": narrative_summary,
            "issues": issues,
            "target_column": target_col
        }
        state.logs.append({"agent": "DataAnalyzer", "output": "Data analysis completed successfully"})
        
    except Exception as e:
        state.status = "error"
        state.error_message = f"Error in data analysis: {str(e)}"
        state.logs.append({"agent": "DataAnalyzer", "error": state.error_message})
    
    return state

if __name__ == "__main__":
    import os
    import sys
    import json
    from dotenv import load_dotenv
    from workflows.state import WorkflowState

    load_dotenv()

    dataset_path = (
        sys.argv[1] if len(sys.argv) > 1
        else os.getenv("DEFAULT_DATASET", os.path.abspath("data/WineQT.csv"))
    )
    target_col = os.getenv("DEFAULT_TARGET", "quality")

    print(f"[INFO] Using dataset: {dataset_path}")
    print(f"[INFO] Using target column: {target_col}")

    state = WorkflowState(
        user_input={"target_col": target_col},
        dataset_path=dataset_path
    )

    try:
        state = data_analyzer(state)
        print("\n=== DATA SUMMARY ===")
        print(json.dumps(state.data_summary["structured"], indent=2))
        print("\n=== NARRATIVE SUMMARY ===")
        print(state.data_summary["narrative"])
        print("\n=== ISSUES ===")
        print(state.data_summary["issues"])
    except Exception as e:
        print(f"💥 Error during data analysis: {e}")
        import traceback
        traceback.print_exc()