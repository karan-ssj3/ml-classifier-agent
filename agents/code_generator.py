import re
from workflows.state import WorkflowState
from workflows.llm_config import get_llm
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable

def clean_code(raw_code: str) -> str:
    """Remove markdown code fences and extra whitespace."""
    return re.sub(r"```(?:python)?", "", raw_code).replace("```", "").strip()

def code_generator(state: WorkflowState) -> WorkflowState:
    """
    Generate Python code based on the finalized plan.
    
    Args:
        state: WorkflowState object containing the final plan and user inputs.
    
    Returns:
        WorkflowState with generated code stored in state.model_code.
    """
    steps = state.final_plan or []
    target_col = state.user_input.get("target_col", "Target")
    model_preference = state.user_input.get("model_preference", "Auto-select")
    test_size = state.user_input.get("test_size", 0.2)
    cv_folds = state.user_input.get("cv_folds", 5)

    # Format steps for the prompt
    steps_text = "\n".join([
        f"{i}. {step['name']}\n"
        f"  Description: {step['description']}\n"
        f"  Implementation: {step['implementation']}"
        for i, step in enumerate(steps, 1)
    ]) if steps else "No steps provided."

    prompt_text = f"""
You are an expert ML engineer. Write a complete Python script for a machine learning classification pipeline based on the plan below.
It should:
- Use only standard ML libraries: pandas, sklearn, imblearn, numpy, matplotlib, seaborn.
- For joblib, use `import joblib` (do NOT use `from sklearn.externals import joblib`).
- Include necessary imports (e.g., pandas, numpy, sklearn, joblib, matplotlib, seaborn).
- Load data from the file path '{state.dataset_path}'.
- Use '{target_col}' as the target column.
- Follow the model preference: '{model_preference}'.
- Use a test split size of {test_size}.
- Use {cv_folds} cross-validation folds.
- Handle multiclass classification appropriately (e.g., use accuracy, weighted F1 score; avoid binary-only metrics like roc_curve unless using OneVsRestClassifier).
- Validate the dataset:
  - Check that '{state.dataset_path}' exists and is readable.
  - Ensure '{target_col}' exists in the dataset.
  - Verify the dataset is not empty and features remain after dropping '{target_col}'.
- Include error handling for data loading and preprocessing (e.g., raise exceptions with clear messages).
- Follow each step in the plan.
- Include comments for clarity.
- Output evaluation metrics in a dictionary named 'metrics' (e.g., metrics = {{'accuracy': 0.85, 'f1_score': 0.80}}).
- Generate plots (e.g., confusion matrix, feature importance if applicable) and save them to files (e.g., 'confusion_matrix.png', 'feature_importance.png') instead of using plt.show().
- Follow best practices for imbalanced classification if applicable.
- Be compatible with scikit-learn version 1.0 or later.

## Plan Steps:
{steps_text}

Return ONLY the executable Python code as a single string, with no markdown, no triple backticks, and no explanations.
Example imports and structure:
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Validate file
if not os.path.exists('{state.dataset_path}'):
    raise FileNotFoundError("Dataset file not found: {state.dataset_path}")

# Load data
df = pd.read_csv('{state.dataset_path}')

# Validate target column
if '{target_col}' not in df.columns:
    raise ValueError("Target column '{target_col}' not found in dataset")

# Prepare features and target

# Validate data


# Handle missing values (example)


# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size={test_size}, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
metrics = {{
    'accuracy': accuracy_score(y_test, y_pred),
    'f1_score': f1_score(y_test, y_pred, average='weighted')
}}

# Save confusion matrix plot
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d')
plt.savefig('confusion_matrix.png')
plt.close()

# Save feature importance plot (example)
if hasattr(model, 'feature_importances_'):
    plt.figure(figsize=(10, 6))
    sns.barplot(x=model.feature_importances_, y=X.columns)
    plt.savefig('feature_importance.png')
    plt.close()
"""

    prompt = PromptTemplate.from_template("{context}")
    chain: Runnable = prompt | get_llm() | StrOutputParser()

    try:
        response = chain.invoke({"context": prompt_text})
        state.model_code = clean_code(response)
        state.status = "code_generated"
        state.logs.append({"agent": "CodeGenerator", "output": "Code generated successfully"})
    except Exception as e:
        state.model_code = None
        state.error_message = f"Code generation failed: {str(e)}"
        state.status = "code_generation_failed"
        state.logs.append({"agent": "CodeGenerator", "error": state.error_message})

    return state

if __name__ == "__main__":
    import os
    import sys
    from dotenv import load_dotenv
    from agents.data_analyzer import data_analyzer
    from agents.planner import planner
    from agents.plan_finalizer import plan_finalizer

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

        print("\n▶️ Running PlanFinalizer...")
        state = plan_finalizer(state)

        print("\n▶️ Running CodeGenerator...")
        state = code_generator(state)

        print("\n=== GENERATED CODE ===")
        print(state.model_code)

    except Exception as e:
        print(f"💥 Error during code generation: {e}")
        import traceback
        traceback.print_exc()