from langgraph.graph import StateGraph
from workflows.state import WorkflowState
from agents.data_analyzer import data_analyzer
from agents.planner import planner
from agents.plan_finalizer import plan_finalizer
from agents.code_generator import code_generator
from agents.implementer import implementer

# Create the graph builder
builder = StateGraph(WorkflowState)

# Add all LangGraph nodes
builder.add_node("DataAnalyzer", data_analyzer)
builder.add_node("Planner", planner)
builder.add_node("PlanFinalizer", plan_finalizer)
builder.add_node("CodeGenerator", code_generator)
builder.add_node("Implementer", implementer)

# Define the flow between nodes
builder.set_entry_point("DataAnalyzer")
builder.add_edge("DataAnalyzer", "Planner")
builder.add_edge("Planner", "PlanFinalizer")
builder.add_edge("PlanFinalizer", "CodeGenerator")
builder.add_edge("CodeGenerator", "Implementer")

# Compile the graph
graph = builder.compile()




