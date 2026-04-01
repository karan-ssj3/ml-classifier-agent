import streamlit as st
import os
import pandas as pd
import time
import matplotlib.pyplot as plt
import seaborn as sns
from workflows.state import WorkflowState
from agents.data_analyzer import data_analyzer
from agents.planner import planner
from agents.plan_finalizer import plan_finalizer
from agents.code_generator import code_generator
from agents.implementer import implementer

# Page configuration
st.set_page_config(
    page_title="ML Classifier Builder",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E88E5;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #0D47A1;
        margin-top: 1rem;
    }
    .success-box {
        padding: 1rem;
        background-color: #E8F5E9;
        border-left: 5px solid #4CAF50;
        border-radius: 0.5rem;
    }
    .info-box {
        padding: 1rem;
        background-color: #E3F2FD;
        border-left: 5px solid #2196F3;
        border-radius: 0.5rem;
    }
    .step-container {
        padding: 1.5rem;
        background-color: #FAFAFA;
        border-radius: 0.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.12), 0 1px 2px rgba(0,0,0,0.24);
        margin-bottom: 1rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1E88E5;
        color: white;
        font-weight: 600;
    }
    .stButton>button:hover {
        background-color: #0D47A1;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "workflow_state" not in st.session_state:
    st.session_state.workflow_state = WorkflowState(user_input={})

if "data_preview" not in st.session_state:
    st.session_state.data_preview = None

if "progress" not in st.session_state:
    st.session_state.progress = 0

state = st.session_state.workflow_state

# Header
st.markdown('<div class="main-header">🤖 ML Classifier Builder</div>', unsafe_allow_html=True)
st.markdown("Build machine learning classifiers without writing a single line of code.")

# Create data directory if it doesn't exist
os.makedirs("data", exist_ok=True)

# Sidebar
with st.sidebar:
    st.image("https://via.placeholder.com/150x150.png?text=ML+Classifier", width=150)
    st.markdown("### Data Input")

    # API Key input
    st.markdown('<div class="sub-header">🔑 OpenAI API Key</div>', unsafe_allow_html=True)
    api_key = st.text_input(
        "Enter your OpenAI API key",
        type="password",
        placeholder="sk-...",
        help="Your key is never stored. It is used only for this session."
    )
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
        st.success("API key set for this session.")
    else:
        st.warning("Enter your OpenAI API key to use the app.")

    st.divider()

    # File upload section with better styling
    st.markdown('<div class="sub-header">Step 1: Upload Dataset</div>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"], help="Upload your dataset in CSV format")
    
    if uploaded_file:
        try:
            # Progress bar for visual feedback
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Simulate processing for better UX
            for i in range(100):
                time.sleep(0.01)
                progress_bar.progress(i + 1)
                status_text.text(f"Processing file... {i+1}%")
            
            # Save file
            file_path = os.path.join("data", uploaded_file.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Load data and store preview
            df = pd.read_csv(file_path)
            st.session_state.data_preview = df
            
            # Update state
            state.dataset_path = file_path
            st.session_state.workflow_state = state
            
            # Show success message
            status_text.empty()
            progress_bar.empty()
            st.markdown(f'<div class="success-box">✅ Successfully uploaded {uploaded_file.name}</div>', unsafe_allow_html=True)
            
            # Data configuration
            st.markdown('<div class="sub-header">Step 2: Configure Model</div>', unsafe_allow_html=True)
            
            # Extract columns for target selection
            columns = df.columns.tolist()
            
            # Target column selection
            target_col = st.selectbox("Select target column", columns, help="Choose the column you want to predict")
            state.user_input["target_col"] = target_col
            
            # Model configuration
            st.markdown('<div class="sub-header">Step 3: Advanced Settings</div>', unsafe_allow_html=True)
            
            model_type = st.selectbox(
                "Model Preference",
                ["Auto-select", "Random Forest", "XGBoost", "Logistic Regression", "Neural Network"],
                help="Let the system choose or specify your preferred model"
            )
            state.user_input["model_preference"] = model_type
            
            test_size = st.slider("Test Split Size", 0.1, 0.5, 0.2, 0.05, 
                                 help="Portion of data used for testing (0.2 = 20%)")
            state.user_input["test_size"] = test_size
            
            cv_folds = st.slider("Cross-Validation Folds", 3, 10, 5, 
                                help="Number of cross-validation folds")
            state.user_input["cv_folds"] = cv_folds
            
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")

# Main content area
main_tab, data_tab = st.tabs(["Workflow", "Data Explorer"])

with main_tab:
    # Check if data is loaded
    if st.session_state.data_preview is not None and state.dataset_path is not None:
        # Create tabs for workflow stages
        analyzer_tab, planner_tab, finalizer_tab, codegen_tab, exec_tab = st.tabs([
            "1. Data Analysis", "2. Strategy Planning", "3. Final Plan", "4. Code Generation", "5. Execution"
        ])
        
        # Data Analysis Tab
        with analyzer_tab:
            st.markdown('<div class="sub-header">📊 Data Analysis</div>', unsafe_allow_html=True)

            if not api_key:
                st.error("Please enter your OpenAI API key in the sidebar to continue.")

            col1, col2 = st.columns([1, 3])
            with col1:
                if st.button("Analyze Data", key="analyze_btn", disabled=not api_key):
                    with st.spinner("Analyzing your dataset..."):
                        state = data_analyzer(state)
                        st.session_state.workflow_state = state
                        st.session_state.progress = 20
                    st.success("Analysis completed!")
            
            with col2:
                st.markdown('<div class="info-box">This step examines your dataset to understand its structure, identify potential issues, and provide helpful insights.</div>', unsafe_allow_html=True)
            
            if state.data_summary:
                with st.expander("Dataset Structure", expanded=True):
                    st.code(state.data_summary["structured"])
                
                with st.expander("Detailed Analysis"):
                    st.markdown(state.data_summary["narrative"])
        
        # Planner Tab
        with planner_tab:
            st.markdown('<div class="sub-header">🧠 Strategy Planning</div>', unsafe_allow_html=True)
            
            col1, col2 = st.columns([1, 3])
            with col1:
                if state.data_summary:
                    if st.button("Create Strategy", key="plan_btn"):
                        with st.spinner("Creating a machine learning strategy..."):
                            state = planner(state)
                            st.session_state.workflow_state = state
                            st.session_state.progress = 40
                        st.success("Strategy created!")
                else:
                    st.warning("Please analyze data first.")
                    st.button("Create Strategy", key="plan_btn", disabled=True)
            
            with col2:
                st.markdown('<div class="info-box">This step creates a detailed ML strategy based on your dataset and target.</div>', unsafe_allow_html=True)
            
            if state.plan:
                col1, col2 = st.columns(2)
                
                with col1:
                    with st.expander("Goal", expanded=True):
                        st.markdown(state.plan.get("goal", "No goal provided"))
                    
                    with st.expander("Identified Issues"):
                        for i, issue in enumerate(state.plan.get("issues", []), 1):
                            st.markdown(f"**Issue {i}:** {issue}")
                
                with col2:
                    with st.expander("Implementation Steps", expanded=True):
                        for i, step in enumerate(state.plan.get("steps", []), 1):
                            st.markdown(f"**Step {i}:** {step.get('description', 'No description provided')}")
                
                with st.expander("Technical Rationale"):
                    for item in state.plan.get("rationale", []):
                        st.markdown(f"**{item.get('topic', 'No topic')}**")
                        st.markdown(item.get("reasoning", "No reasoning provided"))
                        st.markdown("---")
                
        # Final Plan Tab
        with finalizer_tab:
            st.markdown('<div class="sub-header">📋 Final Plan</div>', unsafe_allow_html=True)
            
            col1, col2 = st.columns([1, 3])
            with col1:
                if state.plan:
                    if st.button("Finalize Plan", key="finalize_btn"):
                        with st.spinner("Finalizing plan..."):
                            state = plan_finalizer(state)
                            st.session_state.workflow_state = state
                            st.session_state.progress = 60
                        st.success("Plan finalized!")
                else:
                    st.warning("Please create a strategy first.")
                    st.button("Finalize Plan", key="finalize_btn", disabled=True)
            
            with col2:
                st.markdown('<div class="info-box">This step creates the final implementation plan ready for code generation.</div>', unsafe_allow_html=True)
            
            if state.final_plan:
                st.markdown('<div class="step-container">', unsafe_allow_html=True)
                st.subheader("Implementation Plan")
                # Debug output (optional, can be removed later)
                # st.write("Debug: Final Plan Structure", state.final_plan)
                if not isinstance(state.final_plan, list):
                    st.error("Invalid final plan format. Expected a list of steps.")
                else:
                    for i, step in enumerate(state.final_plan, 1):
                        if isinstance(step, dict):
                            step_name = step.get('name', f"Step {i} (Unnamed)")
                            step_description = step.get('description', 'No description available')
                            step_implementation = step.get('implementation', 'No implementation details available')
                        else:
                            # Handle non-dict steps (e.g., strings)
                            step_name = f"Step {i}"
                            step_description = str(step)
                            step_implementation = "No implementation details provided"
                        with st.expander(f"Step {i}: {step_name}", expanded=False):
                            st.markdown(f"**Description:** {step_description}")
                            st.markdown(f"**Implementation:** {step_implementation}")
                st.markdown('</div>', unsafe_allow_html=True)   
        
        # Code Generation Tab
        # Code Generation Tab
        with codegen_tab:
            st.markdown('<div class="sub-header">🧑‍💻 Code Generation</div>', unsafe_allow_html=True)
            
            col1, col2 = st.columns([1, 3])
            with col1:
                if state.final_plan:
                    if st.button("Generate Code", key="gen_code_btn"):
                        with st.spinner("Generating code..."):
                            state = code_generator(state)
                            st.session_state.workflow_state = state
                            st.session_state.progress = 80
                        if state.error_message:
                            st.error(f"Code generation failed: {state.error_message}")
                        else:
                            st.success("Code generated!")
                else:
                    st.warning("Please finalize the plan first.")
                    st.button("Generate Code", key="gen_code_btn", disabled=True)
            
            with col2:
                st.markdown('<div class="info-box">This step generates Python code that implements the machine learning strategy.</div>', unsafe_allow_html=True)
            
            if state.model_code:
                with st.expander("Generated Code", expanded=True):
                    st.code(state.model_code, language="python")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.download_button(
                        "Download Code",
                        state.model_code,
                        file_name="ml_classifier_model.py",
                        mime="text/plain",
                        help="Download the generated code as a Python file"
                    )
        
        # Execution Tab
        with exec_tab:
            st.markdown('<div class="sub-header">⚙️ Model Execution</div>', unsafe_allow_html=True)
            
            col1, col2 = st.columns([1, 3])
            with col1:
                if state.model_code:
                    if st.button("Run Model", key="run_model_btn"):
                        with st.spinner("Running model..."):
                            state = implementer(state)
                            st.session_state.workflow_state = state
                            st.session_state.progress = 100
                        if state.error_message:
                            st.error("Execution encountered errors!")
                        else:
                            st.success("Model executed successfully!")
                else:
                    st.warning("Please generate code first.")
                    st.button("Run Model", key="run_model_btn", disabled=True)
            
            with col2:
                st.markdown('<div class="info-box">This step executes the generated code and displays the results.</div>', unsafe_allow_html=True)
            
            # Debug: Show generated code (optional, remove after testing)
            # if state.model_code:
            #     st.write("Debug: Generated Code:", state.model_code)
            
            if state.model_output:
                st.subheader("Results")
                st.code(state.model_output)
                
            # Display metrics if available
            if hasattr(state, 'metrics') and state.metrics:
                st.subheader("Performance Metrics")
                metrics = state.metrics
                cols = st.columns(len(metrics))
                for i, (metric_name, value) in enumerate(metrics.items()):
                    with cols[i]:
                        st.metric(
                            label=metric_name,
                            value=f"{value:.4f}" if isinstance(value, float) else value
                        )
            
            # Display plots if available
            if hasattr(state, 'plot_paths') and state.plot_paths:
                st.subheader("Plots")
                for plot_path in state.plot_paths:
                    if os.path.exists(plot_path):
                        st.image(plot_path, caption=os.path.basename(plot_path), use_column_width=True)
            
            if state.error_message:
                st.error("Error during execution:")
                st.code(state.error_message)
# Data Explorer Tab
with data_tab:
    st.markdown('<div class="sub-header">🔍 Data Explorer</div>', unsafe_allow_html=True)
    
    if st.session_state.data_preview is not None:
        df = st.session_state.data_preview
        
        # Dataset overview
        st.markdown("### Dataset Overview")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Rows", f"{df.shape[0]:,}")
        col2.metric("Columns", df.shape[1])
        col3.metric("Missing Values", f"{df.isna().sum().sum():,}")
        col4.metric("Duplicated Rows", f"{df.duplicated().sum():,}")
        
        # Data preview
        with st.expander("Data Preview", expanded=True):
            st.dataframe(df.head(10), use_container_width=True)
        
        # Column information
        with st.expander("Column Information"):
            col_info = pd.DataFrame({
                'Data Type': df.dtypes,
                'Unique Values': df.nunique(),
                'Missing Values': df.isna().sum(),
                'Missing (%)': (df.isna().sum() / len(df) * 100).round(2)
            })
            st.dataframe(col_info, use_container_width=True)
        
        # Visualization options
        st.markdown("### Quick Visualizations")
        
        # Select columns for visualization
        viz_type = st.selectbox(
            "Visualization Type",
            ["Distribution (Histogram)", "Correlation Heatmap", "Scatter Plot", "Box Plot"]
        )
        
        if viz_type == "Distribution (Histogram)":
            num_cols = df.select_dtypes(include=['number']).columns.tolist()
            if num_cols:
                col = st.selectbox("Select Column", num_cols)
                
                fig, ax = plt.subplots(figsize=(10, 6))
                sns.histplot(df[col].dropna(), kde=True, ax=ax)
                ax.set_title(f"Distribution of {col}")
                st.pyplot(fig)
            else:
                st.info("No numeric columns available for histogram.")
                
        elif viz_type == "Correlation Heatmap":
            num_df = df.select_dtypes(include=['number'])
            if not num_df.empty and num_df.shape[1] > 1:
                fig, ax = plt.subplots(figsize=(10, 8))
                corr = num_df.corr()
                sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax, fmt=".2f", linewidths=0.5)
                ax.set_title("Correlation Matrix")
                st.pyplot(fig)
            else:
                st.info("Not enough numeric columns for correlation analysis.")
                
        elif viz_type == "Scatter Plot":
            num_cols = df.select_dtypes(include=['number']).columns.tolist()
            if len(num_cols) >= 2:
                col1, col2 = st.columns(2)
                x_col = col1.selectbox("X-axis", num_cols, key="scatter_x")
                y_col = col2.selectbox("Y-axis", num_cols, index=1 if len(num_cols) > 1 else 0, key="scatter_y")
                
                fig, ax = plt.subplots(figsize=(10, 6))
                sns.scatterplot(data=df, x=x_col, y=y_col, ax=ax)
                ax.set_title(f"{x_col} vs {y_col}")
                st.pyplot(fig)
            else:
                st.info("Need at least two numeric columns for scatter plot.")
                
        elif viz_type == "Box Plot":
            num_cols = df.select_dtypes(include=['number']).columns.tolist()
            cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
            
            if num_cols:
                col1, col2 = st.columns(2)
                y_col = col1.selectbox("Numeric Column", num_cols, key="box_y")
                
                if cat_cols:
                    x_col = col2.selectbox("Categorical Column (optional)", ["None"] + cat_cols, key="box_x")
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    if x_col != "None":
                        # Limit to top 10 categories if there are too many
                        if df[x_col].nunique() > 10:
                            top_cats = df[x_col].value_counts().nlargest(10).index.tolist()
                            plot_df = df[df[x_col].isin(top_cats)]
                            sns.boxplot(data=plot_df, x=x_col, y=y_col, ax=ax)
                            ax.set_title(f"Box Plot of {y_col} by {x_col} (Top 10 Categories)")
                        else:
                            sns.boxplot(data=df, x=x_col, y=y_col, ax=ax)
                            ax.set_title(f"Box Plot of {y_col} by {x_col}")
                    else:
                        sns.boxplot(y=df[y_col], ax=ax)
                        ax.set_title(f"Box Plot of {y_col}")
                        
                    plt.xticks(rotation=45)
                    st.pyplot(fig)
                else:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    sns.boxplot(y=df[y_col], ax=ax)
                    ax.set_title(f"Box Plot of {y_col}")
                    st.pyplot(fig)
            else:
                st.info("Need at least one numeric column for box plot.")
    else:
        st.info("Upload a dataset to explore data")