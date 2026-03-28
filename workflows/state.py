# from typing import Dict, Any, List, Optional


# class WorkflowState:
#     """
#     A class to manage the state of a workflow, including dataset information,
#     user inputs, analysis results, and logs.
#     """
    
#     def __init__(self, dataset_path: str, user_input: Dict[str, Any]):
#         """
#         Initialize the workflow state.
        
#         Args:
#             dataset_path: Path to the dataset file
#             user_input: Dictionary containing user inputs, including 'target_col'
#         """
#         self.dataset_path = dataset_path
#         self.user_input = user_input
#         self.data_summary: Optional[Dict[str, Any]] = None
#         self.plan: Optional[Dict[str, Any]] = None
#         self.final_plan: Optional[Dict[str, Any]] = None
#         self.model_code: Optional[str] = None
#         self.model_output: Optional[str] = None
#         self.status: str = "initialized"
#         self.error_message: Optional[str] = None
#         self.logs: List[Dict[str, Any]] = []
    
#     def __repr__(self) -> str:
#         """Return a string representation of the workflow state."""
#         return f"WorkflowState(dataset_path={self.dataset_path}, user_input={self.user_input})" 


from typing import Dict, Any, List, Optional

class WorkflowState:
    """
    A class to manage the state of a workflow, including dataset information,
    user inputs, analysis results, and logs.
    """
    
    def __init__(self, user_input: Dict[str, Any], dataset_path: Optional[str] = None):
        """
        Initialize the workflow state.
        
        Args:
            user_input: Dictionary containing user inputs, including 'target_col'
            dataset_path: Path to the dataset file (optional, defaults to None)
        """
        self.dataset_path = dataset_path
        self.user_input = user_input
        self.data_summary: Optional[Dict[str, Any]] = None
        self.plan: Optional[Dict[str, Any]] = None
        self.final_plan: Optional[Dict[str, Any]] = None
        self.model_code: Optional[str] = None
        self.model_output: Optional[str] = None
        self.status: str = "initialized"
        self.error_message: Optional[str] = None
        self.metrics: Optional[Dict[str, Any]] = None
        self.plot_paths: Optional[List[str]] = None
        self.logs: List[Dict[str, Any]] = []
    
    def __repr__(self) -> str:
        """Return a string representation of the workflow state."""
        return f"WorkflowState(dataset_path={self.dataset_path}, user_input={self.user_input})"
    