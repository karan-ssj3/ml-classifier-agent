from dotenv import load_dotenv
load_dotenv()

from workflows.classifier_graph import graph
from workflows.state import WorkflowState

# Build initial state
state = WorkflowState(
    dataset_path="/Users/karanbhutani/projects/classifier_agent/data/WineQT.csv",
    user_input={"target_col": "quality"}
)

# Run full LangGraph
try:
    result = graph.invoke(state)
    
    # Show generated code
    print("\n=== GENERATED PYTHON CODE ===")
    print("=" * 50)
    print(result.model_code)

    # Show execution output
    print("\n=== EXECUTION OUTPUT (stdout) ===")
    print("=" * 50)
    print(result.model_output)

    # Show error message if there is one
    if result.error_message:
        print("\n=== ERROR MESSAGE ===")
        print("=" * 50)
        print(result.error_message)

    # Show status
    print("\n=== FINAL STATUS ===")
    print(result.status)
    
    # Show logs
    print("\n=== WORKFLOW LOGS ===")
    print("=" * 50)
    for log in result.logs:
        agent = log.get("agent", "Unknown")
        if "error" in log:
            print(f"[{agent}] ERROR: {log['error']}")
        elif "warning" in log:
            print(f"[{agent}] WARNING: {log['warning']}")
        elif "output" in log:
            print(f"[{agent}] OUTPUT: {log['output']}")
except Exception as e:
    print(f"Error running workflow: {e}")
    import traceback
    traceback.print_exc()
