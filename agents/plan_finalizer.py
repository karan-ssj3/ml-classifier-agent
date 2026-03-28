import json
from typing import List, Dict, Any
from workflows.state import WorkflowState
from workflows.llm_config import get_llm
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.runnables import Runnable
import traceback

def plan_finalizer(state: WorkflowState) -> WorkflowState:
    """
    Finalize a detailed machine learning plan based on the initial plan and rationale.
    This function takes the high-level plan from the planner and converts it into
    specific, executable steps with implementation details and evaluation metrics.
    
    Args:
        state: WorkflowState object containing the initial plan and data summary.
    
    Returns:
        WorkflowState with the finalized plan stored in state.final_plan.
    """
    plan_steps = state.plan.get("steps", [])
    rationale = state.plan.get("rationale", [])
    target_col = state.data_summary.get("target_column") or state.user_input.get("target_col", "Target")
    data_summary = state.data_summary or {}
    structured_summary = data_summary.get("structured", {})
    
    # Extract dataset characteristics for more tailored plan finalization
    target_analysis = structured_summary.get("target_analysis", {})
    is_classification = target_analysis.get("is_categorical", False)
    class_imbalance = False
    if target_analysis.get("distribution"):
        max_class_percentage = max(target_analysis.get("distribution", {}).values())
        if max_class_percentage > 0.6:
            class_imbalance = True
    
    # Format context for the prompt
    context = "\n".join([f"{item['topic']}:\n{item['reasoning']}" for item in rationale])
    steps_text = "\n".join([f"- {step['step']}: {step['description']}" for step in plan_steps])
    
    # Create a more detailed prompt with dataset-specific information
    prompt_text = f"""
The following steps and rationale have been proposed for modeling the dataset with target column '{target_col}':

## Dataset Characteristics:
- Target Type: {'Classification' if is_classification else 'Regression'}
- Class Imbalance: {'Present' if class_imbalance else 'Not detected'}
- Target Distribution: {json.dumps(target_analysis.get('distribution', {}), indent=2)}

## Steps:
{steps_text}

## Rationale:
{context}

You are to finalize a **specific, executable** ML modeling plan based on this information.
- Do **not** propose multiple paths.
- This plan **will be implemented by a code generator**, so it must be precise and detailed.
- Use best practices for {'imbalanced classification' if class_imbalance else 'classification' if is_classification else 'regression'}.
- Include specific evaluation metrics with rationale for each metric, explaining why they are appropriate for this dataset and business case.

Output a JSON array of steps, where each step is an object with the following keys:
- name: A concise name for the step (e.g., "Data Preprocessing")
- description: A brief description of what the step does
- implementation: Specific details on how to implement the step (e.g., libraries, methods, or techniques to use)
- evaluation_metrics: An array of metrics to track for this step, each with:
  - name: The metric name (e.g., "Accuracy", "F1-Score")
  - description: Why this metric is important for this step
  - threshold: Expected performance threshold (if applicable)

Example output:
[
  {{
    "name": "Data Preprocessing",
    "description": "Clean and preprocess the dataset.",
    "implementation": "Handle missing values using median imputation and encode categorical variables with one-hot encoding.",
    "evaluation_metrics": [
      {{
        "name": "Missing Value Percentage",
        "description": "Track the percentage of missing values before and after preprocessing to ensure proper handling",
        "threshold": "< 1%"
      }}
    ]
  }},
  {{
    "name": "Model Training",
    "description": "Train a classification model.",
    "implementation": "Use scikit-learn's RandomForestClassifier with 100 trees and 5-fold cross-validation.",
    "evaluation_metrics": [
      {{
        "name": "Accuracy",
        "description": "Overall correct prediction rate, important for balanced datasets",
        "threshold": "> 0.85"
      }},
      {{
        "name": "F1-Score",
        "description": "Harmonic mean of precision and recall, crucial for imbalanced datasets",
        "threshold": "> 0.80"
      }}
    ]
  }}
]

Ensure the output is a valid JSON array of objects with exactly the keys 'name', 'description', 'implementation', and 'evaluation_metrics'.
"""

    # Try with JsonOutputParser first for stricter enforcement
    try:
        prompt = PromptTemplate.from_template("{context}")
        json_parser = JsonOutputParser()
        json_chain = prompt | get_llm() | json_parser
        
        parsed = json_chain.invoke({"context": prompt_text})
        print("JSON direct parse successful")
        
    except Exception as json_parse_error:
        # If direct JSON parsing fails, fall back to string parsing with regex extraction
        print(f"JSON direct parse failed: {str(json_parse_error)}")
        
        try:
            # Fall back to string parser
            string_chain = prompt | get_llm() | StrOutputParser()
            response = string_chain.invoke({"context": prompt_text})
            
            # Debug: Log the raw LLM response
            print("LLM Response:", response)
            
            # Try to extract JSON from the response
            import re
            # Look for text that looks like JSON (starts with [ and ends with ])
            json_match = re.search(r'(\[[\s\S]*\])', response)
            
            if json_match:
                response = json_match.group(1)
                print(f"Extracted JSON using regex")
            else:
                print(f"No JSON pattern found in response")
            
            # Try to parse the response as JSON
            parsed = json.loads(response)
            
        except Exception as string_parse_error:
            # Both approaches failed, create an error plan
            error_message = f"JSON parse error: {str(json_parse_error)}, String parse error: {str(string_parse_error)}"
            print(f"Both parsing methods failed: {error_message}")
            
            state.final_plan = [
                {
                    "name": "Error",
                    "description": "Failed to produce valid plan",
                    "implementation": f"Error: {str(error_message)}. Raw output: {response}",
                    "evaluation_metrics": []
                }
            ]
            state.error_message = f"PlanFinalizer error: {str(error_message)}"
            state.status = "plan_finalization_failed"
            state.logs.append({"agent": "PlanFinalizer", "error": state.error_message})
            return state
    
    # If we get here, we have a successfully parsed JSON object
    try:
        # Ensure parsed is a list
        if not isinstance(parsed, list):
            raise ValueError("Expected a list of steps")
        
        # Validate and normalize steps
        validated_steps: List[Dict[str, Any]] = []
        for i, step in enumerate(parsed, 1):
            if isinstance(step, str):
                # Handle case where step is a string
                validated_steps.append({
                    "name": f"Step {i}",
                    "description": step,
                    "implementation": "Implement as described in the step.",
                    "evaluation_metrics": []
                })
            elif isinstance(step, dict):
                # Ensure required keys
                required_keys = ["name", "description", "implementation", "evaluation_metrics"]
                missing_keys = [key for key in required_keys if key not in step]
                
                if missing_keys:
                    # Add missing keys with default values
                    for key in missing_keys:
                        if key == "evaluation_metrics":
                            step[key] = []
                        else:
                            step[key] = f"Missing {key}"
                
                # Ensure evaluation_metrics is a list
                if not isinstance(step["evaluation_metrics"], list):
                    step["evaluation_metrics"] = []
                
                validated_steps.append(step)
            else:
                raise ValueError(f"Invalid step format at index {i}: {step}")
        
        # Add metadata for traceability
        metadata = {
            "target_column": target_col,
            "target_type": "Classification" if is_classification else "Regression",
            "class_imbalance": class_imbalance,
            "steps_count": len(validated_steps)
        }
        
        state.final_plan = validated_steps
        state.plan_metadata = metadata
        state.status = "plan_finalized"
        
        # Add detailed logging
        state.logs.append({
            "agent": "PlanFinalizer", 
            "output": "Plan finalized successfully",
            "steps_count": len(validated_steps)
        })
        
    except Exception as validation_error:
        # Handle validation errors with diagnostic information
        error_details = f"Plan validation failed: {str(validation_error)}"
        print(f"▶️ ERROR: {error_details}")
        print(traceback.format_exc())
        
        state.final_plan = [
            {
                "name": "Error",
                "description": "Failed to validate plan",
                "implementation": f"Error: {str(validation_error)}",
                "evaluation_metrics": []
            }
        ]
        state.error_message = f"PlanFinalizer validation error: {str(validation_error)}"
        state.status = "plan_finalization_failed"
        state.logs.append({
            "agent": "PlanFinalizer",
            "error": state.error_message,
            "traceback": traceback.format_exc()
        })

    return state

# CLI Runner
if __name__ == "__main__":
    import os
    import sys
    from dotenv import load_dotenv
    from agents.data_analyzer import data_analyzer
    from agents.planner import planner

    load_dotenv()

    dataset_path = (
        sys.argv[1] if len(sys.argv) > 1
        else os.getenv("DEFAULT_DATASET", os.path.abspath("data/WineQT.csv"))
    )
    target_col = os.getenv("DEFAULT_TARGET", "quality")

    state = WorkflowState(
        user_input={"target_col": target_col},
        dataset_path=dataset_path
    )

    try:
        print("▶️ Running DataAnalyzer...")
        state = data_analyzer(state)

        print("\n▶️ Running Planner...")
        state = planner(state)

        print("\n▶️ Running PlanFinalizer...")
        state = plan_finalizer(state)

        print("\n=== FINALIZED PLAN ===")
        print(json.dumps(state.final_plan, indent=2))
        
        if state.plan_metadata:
            print("\n=== PLAN METADATA ===")
            print(json.dumps(state.plan_metadata, indent=2))

    except Exception as e:
        print(f"💥 Error during plan finalization: {e}")
        import traceback
        traceback.print_exc()