import sys
import os
import io
import contextlib
import traceback
import re
import glob
from workflows.state import WorkflowState
import matplotlib.pyplot as plt
import seaborn as sns

def clean_code(raw_code: str) -> str:
    """Remove markdown code fences and extra whitespace."""
    return re.sub(r"```(?:python)?", "", raw_code).replace("```", "").strip()

def implementer(state: WorkflowState) -> WorkflowState:
    """
    Execute the generated code and store the output, metrics, and plot paths.
    
    Args:
        state: WorkflowState object containing the generated code.
    
    Returns:
        WorkflowState with execution results, metrics, plot paths, or error messages.
    """
    if not state.model_code:
        state.status = "error"
        state.error_message = "No model code found to execute"
        state.logs.append({"agent": "Implementer", "error": state.error_message})
        return state

    code = clean_code(state.model_code)

    # Replace placeholders for dataset path and target column
    code = code.replace("'your_file_path_here.csv'", f"'{state.dataset_path}'")
    code = code.replace("'file_path'", f"'{state.dataset_path}'")
    code = code.replace("'your_file_path.csv'", f"'{state.dataset_path}'")

    target_col = state.user_input.get("target_col", "Target")
    code = code.replace("'Target'", f"'{target_col}'")
    code = code.replace("'quality'", f"'{target_col}'")

    namespace = {
        "plt": plt,
        "sns": sns,
        "os": os  # Add os for file validation
    }
    output_buffer = io.StringIO()
    error_buffer = io.StringIO()

    # Clear existing plot files
    plot_files = glob.glob("*.png")
    for pf in plot_files:
        try:
            os.remove(pf)
        except OSError:
            pass

    with contextlib.redirect_stdout(output_buffer), contextlib.redirect_stderr(error_buffer):
        try:
            # Debug: Log dataset path and target column
            print(f"Executing code with dataset: {state.dataset_path}, target: {target_col}", file=output_buffer)
            exec(code, namespace)
            state.status = "executed"
            state.model_output = output_buffer.getvalue() or "Model executed successfully."
            
            # Capture metrics
            metrics = namespace.get("metrics", None)
            if metrics and isinstance(metrics, dict):
                state.metrics = metrics
            
            # Capture plot files
            plot_files = glob.glob("*.png")
            state.plot_paths = plot_files if plot_files else None
            
            state.logs.append({"agent": "Implementer", "output": state.model_output})
            state.error_message = None
        except Exception as e:
            traceback.print_exc(file=error_buffer)
            error_message = (
                f"Error executing code with dataset '{state.dataset_path}' and target '{target_col}':\n"
                f"Error: {str(e)}\n\nTraceback:\n{error_buffer.getvalue()}"
            )
            state.status = "error"
            state.error_message = error_message
            state.model_output = output_buffer.getvalue()
            state.logs.append({"agent": "Implementer", "error": error_message})

    return state

if __name__ == "__main__":
    from dotenv import load_dotenv
    from agents.data_analyzer import data_analyzer
    from agents.planner import planner
    from agents.plan_finalizer import plan_finalizer
    from agents.code_generator import code_generator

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
        print("▶️ Running Analyzer → Planner → Finalizer → CodeGenerator → Implementer")
        state = data_analyzer(state)
        state = planner(state)
        state = plan_finalizer(state)
        state = code_generator(state)
        state = implementer(state)

        print("\n=== EXECUTION OUTPUT ===")
        if state.model_output:
            print(state.model_output)
        
        if hasattr(state, "metrics") and state.metrics:
            print("\n=== METRICS ===")
            print(state.metrics)
        
        if hasattr(state, "plot_paths") and state.plot_paths:
            print("\n=== PLOTS ===")
            print(state.plot_paths)

        if state.error_message:
            print("\n❌ ERROR:")
            print(state.error_message)

    except Exception as e:
        print(f"💥 Error during workflow execution: {e}")
        import traceback
        traceback.print_exc()