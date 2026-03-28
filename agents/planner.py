import json
from typing import Dict, Any
from workflows.state import WorkflowState
from workflows.llm_config import get_llm
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable

def planner(state: WorkflowState) -> WorkflowState:
    """
    Generate a detailed machine learning strategy plan based on data analysis, focusing on preprocessing, feature transformation, and edge cases.
    
    Args:
        state: WorkflowState object containing data summary and user inputs.
    
    Returns:
        WorkflowState with the generated plan stored in state.plan.
    """
    # Extract data summary and user inputs
    data_summary = state.data_summary or {"structured": "No summary available", "narrative": "No analysis provided"}
    target_col = state.user_input.get("target_col", "Target")
    test_size = state.user_input.get("test_size", 0.2)
    cv_folds = state.user_input.get("cv_folds", 5)

    # Extract dataset name from path
    dataset_name = state.dataset_path.split('/')[-1]

    # Prepare data summary for prompt
    structured_summary = data_summary.get("structured", {})
    summary_text = f"Structured Analysis:\n{json.dumps(structured_summary, indent=2)}\n\nNarrative Analysis:\n{data_summary.get('narrative', 'No narrative analysis')}"

    # Construct the prompt
    prompt_text = f"""
You are an expert ML engineer tasked with creating a detailed machine learning strategy plan for a classification task. Your goal is to generate a preprocessing and feature engineering plan based on the dataset profile, with a particular emphasis on handling non-target categorical variables to avoid model confusion. The plan must anticipate all edge cases to ensure the downstream code generator produces executable code without errors. Focus on actionable preprocessing and transformation steps, leaving model selection and parameter tuning to the plan finalizer.

## Inputs:
- Dataset name: '{dataset_name}'
- Target column: '{target_col}'
- Test split size: {test_size}
- Cross-validation folds: {cv_folds}
- Data Summary (JSON): {json.dumps(structured_summary, indent=2)}
- Issues from Data Analyzer: {json.dumps(data_summary.get("issues", []))}

## Instructions:
### Step 1: Parse the Data Summary
- Parse the `data_summary` JSON to extract the following:
  - `rows`: Number of rows in the dataset.
  - `columns`: List of all column names.
  - `missing_percent`: Dictionary of missing percentages for each column (e.g., `"column_name": 0.0`).
  - `column_types`: Dictionary of column types (e.g., `"column_name": "numeric"`).
  - `numeric_details`: Dictionary of numeric features with stats (e.g., `"column_name": {{"mean": 8.311, "median": 7.9, "unique_values": 91, "is_likely_ordinal": false}}`).
  - `categorical_details`: Dictionary of categorical features with stats (e.g., `"column_name": {{"unique_count": 3, "distribution": {{"value1": 0.5, "value2": 0.3, ...}}}}`). If empty, there are no categorical features.
  - `target_analysis`: Details about the target variable (e.g., `"distribution": {{"5": 0.423, ...}}, "unique_values": 6, "is_categorical": false`).
  - `issues`: List of flagged issues (e.g., `["Target column 'quality' suggests multiclass classification"]`).
- Identify numeric features as all columns listed in `numeric_details`.
- Identify categorical features as all columns listed in `categorical_details`.
- Identify the target variable type (binary, multiclass) and its distribution using `target_analysis`.

### Step 2: Identify Issues
- Set the `issues` list to include **all** entries from `data_summary['issues']` exactly as provided (e.g., if `data_summary['issues']` includes "Target column 'quality' suggests multiclass classification", this must appear in the `issues` list).
- Infer additional issues based on the following criteria:
  - **Skewness**: For each feature in `numeric_details`, calculate the relative difference as |mean - median| / mean. If >0.2, flag as skewed. For example, if mean is 45.9 and median is 37.0, calculate |45.9 - 37.0| / 45.9 = 0.24 > 0.2, indicating skewness, so add "Skewness in numeric features" to `issues`.
  - **High-cardinality identifiers**: If `unique_values` equals `rows` in `numeric_details` or `categorical_details`, flag as an identifier (e.g., `unique_values: 1143` equals `rows: 1143`), so add "High cardinality in numeric identifier 'column_name'" or "High cardinality in categorical identifier 'column_name'" to `issues`.
  - **Class imbalance**: If max class >60% in `target_analysis['distribution']`, flag as imbalanced (e.g., max class 42.3%), so add "Class imbalance in target 'target_column'" to `issues`.
- If no issues are detected (including from `data_summary['issues']`), set `issues` to an empty list `[]` and include a rationale entry stating "No issues detected".

### Step 3: Plan Data Cleaning
- **Missing Values** (only if `missing_percent` > 0 for any column in `data_summary`):
  - Numeric: Impute with median (from `numeric_details`) if missing <30%, otherwise suggest dropping the column. Specify affected columns.
  - Categorical: Impute with mode (from `categorical_details['distribution']`) if missing <30%, otherwise suggest dropping. Specify affected columns.
  - Edge Case: If missing >90%, suggest dropping the column with rationale.
- **Outliers** (only if inferred from `numeric_details`, e.g., mean vs. median difference >20% suggests potential extreme values):
  - Numeric: Use robust scaling (e.g., RobustScaler) to mitigate the impact of outliers. Specify affected columns.
- **Inconsistencies** (only if `categorical_details` is non-empty):
  - Categorical: Correct typos or standardize levels (e.g., 'yes'/'Yes' → 'yes'). Group rare levels (<1% frequency from `distribution`) into an 'other' category. Specify affected columns.

### Step 4: Feature Transformation
- **Numeric Features** (only if `numeric_details` is non-empty):
  - Imputation: Use median (already specified in cleaning, if applicable).
  - Scaling: Apply StandardScaler to all numeric features to normalize scales. List the features being scaled.
  - Transformation: For skewed features (mean vs. median difference >20%), apply log transformation. Specify affected features and show the calculation (e.g., |mean - median| / mean).
  - Edge Case: If multicollinearity is inferred (e.g., similar distributions across features, approximated by mean/median patterns), suggest PCA or dropping one feature. Specify features.
- **Categorical Features (Non-Target)** (only if `categorical_details` is non-empty):
  - Imputation: Use mode (already specified in cleaning, if applicable).
  - Encoding:
    - Low-cardinality (<10 unique values from `unique_count`): Use one-hot encoding (e.g., `pd.get_dummies`). Specify features.
    - High-cardinality (≥10 unique values): Use LabelEncoder. Specify features.
    - Edge Case: If high-cardinality and low predictive power (e.g., unique IDs with `unique_count` equal to `rows`), suggest dropping. Specify features.
  - Ordinal Mapping: For ordinal categorical columns (flagged as `is_likely_ordinal`), suggest mapping (e.g., `feature_1: {{'low': 1, 'medium': 2, 'high': 3}}`). Specify features and mappings.
  - Rare Levels: Group rare categories (<1% frequency from `distribution`) into 'other'. Specify features.
  - Edge Case: If a categorical column is continuous-like (e.g., timestamps misclassified as `object`), suggest converting to numeric or extracting features (e.g., year, month).
- **Target Variable** (only if encoding is required):
  - Only suggest encoding if the target is categorical (`is_categorical: true`) and the model requires it (e.g., one-hot for some algorithms). If numeric and multiclass (e.g., `unique_values < 10`), retain as-is unless specified otherwise.
  - Edge Case: If target is numeric but acts as multiclass, note it in the rationale but do not encode unless necessary.

### Step 5: Handle Additional Edge Cases (only if applicable)
- **Empty Data**: If features or target are empty after preprocessing, raise an error (e.g., "No features available after preprocessing").
- **Single-Value Columns**: Drop columns with only one unique value (e.g., `unique_values: 1` in `numeric_details` or `categorical_details`). Specify columns.
- **Identifiers**: If `numeric_details` or `categorical_details` identify columns with unique values equal to `rows` (e.g., identifiers), suggest dropping them (e.g., "Drop 'column_1' due to high cardinality and no predictive power"). Specify columns.
- **Class Imbalance**: If target distribution is imbalanced (e.g., max class >60% from `target_analysis['distribution']`), suggest SMOTE or class weighting. Specify method.
- **Inconsistent Dtypes**: If a numeric column contains non-numeric data (inferred from errors in `numeric_details`), suggest converting to numeric or dropping invalid rows. Specify columns.
- **Datetime Features**: If `column_types` includes 'other' types that may be datetime, suggest extracting features (e.g., year, month, day) and dropping the original column. Specify columns.

### Step 6: Output a JSON Plan
- **goal**: A string describing the objective, specific to the dataset and target (e.g., "Predict {target_col} in {dataset_name} with high accuracy").
- **issues**: A list of issues based on `data_summary['issues']` and inferred issues. If no issues are detected, set to `[]`.
- **steps**: A list of step objects, each with:
  - `step`: A short name (e.g., "Handle Skewed Features").
  - `description`: A detailed description of the action, specifying affected features and metrics (e.g., "Apply log transformation to 'numeric_feature_1' due to skewness, |mean - median| / mean = 0.24 > 0.2").
  - `implementation`: Specific code or method (e.g., "X['numeric_feature_1'] = np.log1p(X['numeric_feature_1'])").
- **rationale**: A list of rationale objects, each with:
  - `topic`: The topic (e.g., "Feature Transformation").
  - `reasoning`: Explanation referencing specific features and metrics (e.g., "Log transform 'numeric_feature_1' due to skewness indicated by mean vs. median difference >20%").
- Omit steps and rationales entirely if they are not applicable (e.g., do not include ‘Handle Missing Values’ if `missing_percent` is 0 for all columns, do not include ‘Transform Categorical Features’ if `categorical_details` is empty, do not include ‘Handle Target Variable’ if no encoding is required).

Example Output:
{{ # Double the outer braces
  "goal": "Predict target_column in dataset.csv with high accuracy",
  "issues": ["Class imbalance in target 'target_column'", "Skewness in numeric features"],
  "steps": [
    {{ # Double braces for each step
      "step": "Drop Identifiers",
      "description": "Drop 'column_1' due to high cardinality (unique values equal to row count) and no predictive power",
      "implementation": "X = X.drop('column_1', axis=1)"
    }},
    {{
      "step": "Transform Numeric Features",
      "description": "Apply log transformation to 'numeric_feature_1' due to skewness, |mean - median| / mean = 0.24 > 0.2, and apply StandardScaler to all numeric features to normalize scales (e.g., 'numeric_feature_1', 'numeric_feature_2')",
      "implementation": "X['numeric_feature_1'] = np.log1p(X['numeric_feature_1']); scaler = StandardScaler(); X = scaler.fit_transform(X)"
    }},
    {{
      "step": "Address Class Imbalance",
      "description": "Use SMOTE to oversample minority classes in 'target_column' due to imbalance (max class 62%)",
      "implementation": "smote = SMOTE(); X, y = smote.fit_resample(X, y)"
    }}
  ],
  "rationale": [
    {{
      "topic": "Feature Dropping",
      "reasoning": "'column_1' is a unique identifier with no predictive value (unique values equal to row count)"
    }},
    {{
      "topic": "Feature Transformation",
      "reasoning": "Log transform 'numeric_feature_1' due to skewness indicated by |mean - median| / mean = 0.24 > 0.2, and scaling ensures features are on a similar scale"
    }},
    {{
      "topic": "Class Imbalance",
      "reasoning": "SMOTE ensures better representation of minority classes in 'target_column' (max class 62%)"
    }}
  ]
}}

Output **only** a valid JSON object with no additional text, markdown, headings, or explanations. If you fail to identify features or issues from `data_summary`, include a step with `description`: ‘Failed to identify features or issues from data_summary, please check prompt instructions’. Ensure the plan is comprehensive, addressing all preprocessing steps, and anticipates edge cases to prevent downstream errors in the code generator.
"""

    prompt = PromptTemplate.from_template("{context}")
    chain: Runnable = prompt | get_llm() | StrOutputParser()

    try:
        response = chain.invoke({"context": prompt_text})
        print("LLM Response:", response)  # Debug
        parsed = json.loads(response)
        
        # Validate steps
        if not isinstance(parsed.get("steps", []), list):
            raise ValueError("Steps must be a list")
        validated_steps = []
        for i, step in enumerate(parsed.get("steps", []), 1):
            if not isinstance(step, dict):
                step = {"step": f"Step {i}", "description": str(step)}
            if "description" not in step:
                step["description"] = "No description provided"
            if "step" not in step:
                step["step"] = f"Step {i}"
            if "implementation" not in step:
                step["implementation"] = "Not specified"
            validated_steps.append(step)
        parsed["steps"] = validated_steps
        
        state.plan = parsed
        state.status = "planned"
        state.logs.append({"agent": "Planner", "output": parsed})
    except (json.JSONDecodeError, ValueError) as e:
        state.plan = {
            "goal": "Failed to generate plan",
            "issues": [],
            "steps": [{"step": "Error", "description": f"Plan generation failed: {str(e)}", "implementation": "N/A"}],
            "rationale": []
        }
        state.error_message = f"Planner error: {str(e)}"
        state.status = "planning_failed"
        state.logs.append({"agent": "Planner", "error": state.error_message})

    return state

if __name__ == "__main__":
    import os
    import sys
    from dotenv import load_dotenv
    from agents.data_analyzer import data_analyzer

    load_dotenv()

    dataset_path = (
        sys.argv[1] if len(sys.argv) > 1
        else os.getenv("DEFAULT_DATASET", os.path.abspath("data/WineQT.csv"))
    )
    target_col = os.getenv("DEFAULT_TARGET", "quality")

    state = WorkflowState(
        user_input={
            "target_col": target_col,
            "model_preference": "Auto-select",
            "test_size": 0.2,
            "cv_folds": 5
        },
        dataset_path=dataset_path
    )

    try:
        print("▶️ Running DataAnalyzer...")
        state = data_analyzer(state)

        print("\n▶️ Running Planner...")
        state = planner(state)

        print("\n=== GENERATED PLAN ===")
        print(json.dumps(state.plan, indent=2))

    except Exception as e:
        print(f"💥 Error during planning: {e}")
        import traceback
        traceback.print_exc()