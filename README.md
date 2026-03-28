# ML Classifier Agent

An AI-powered, no-code machine learning pipeline built with **LangGraph**, **LangChain**, and **Streamlit**. Upload a CSV, select a target column, and an orchestrated multi-agent system analyzes your data, plans a strategy, generates Python code, and runs a trained classifier — all in your browser.

## How It Works

The workflow is a directed LangGraph graph where each node is a specialized AI agent:

```
DataAnalyzer → Planner → PlanFinalizer → CodeGenerator → Implementer
```

| Agent | Role |
|---|---|
| **DataAnalyzer** | Profiles the dataset (types, missing values, class imbalance) and generates LLM-powered narrative insights |
| **Planner** | Creates a full ML strategy (preprocessing steps, model choice, rationale) based on the analysis |
| **PlanFinalizer** | Converts the strategy into a structured, step-by-step implementation plan |
| **CodeGenerator** | Generates executable Python code for the entire ML pipeline |
| **Implementer** | Executes the generated code and captures metrics, output, and plots |

## Features

- Upload any CSV dataset and select the target column
- LLM-driven data analysis with preprocessing recommendations
- Supports auto-select or manual model choice: Random Forest, XGBoost, Logistic Regression, Neural Network
- Configurable test split size and cross-validation folds
- In-browser Data Explorer with distribution, correlation, scatter, and box plots
- Download the generated model code as a `.py` file
- Displays performance metrics and generated plots after execution

## Project Structure

```
classifier_agent__/
├── app.py                  # Streamlit UI
├── main.py                 # Entry point for running the full graph programmatically
├── requirements.txt
├── agents/
│   ├── data_analyzer.py    # Dataset profiling + LLM narrative
│   ├── planner.py          # ML strategy generation
│   ├── plan_finalizer.py   # Structured plan output
│   ├── code_generator.py   # Python code generation
│   ├── implementer.py      # Code execution + metrics
│   ├── evaluator.py        # Model evaluation utilities
│   ├── debugger.py         # Error handling agent
│   └── feedback_agent.py   # Feedback loop agent
├── workflows/
│   ├── classifier_graph.py # LangGraph graph definition
│   ├── state.py            # WorkflowState dataclass
│   └── llm_config.py       # LLM provider configuration
└── data/                   # Sample datasets (CSV)
```

## Setup

### Prerequisites

- Python 3.9+
- An OpenAI API key

### Installation

```bash
git clone https://github.com/karan-ssj3/ml-classifier-agent.git
cd ml-classifier-agent

python -m venv mlenv
source mlenv/bin/activate  # Windows: mlenv\Scripts\activate

pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

### Run

```bash
streamlit run app.py
```

Or run the full pipeline programmatically:

```bash
python main.py
```

## Sample Datasets

The `data/` directory includes several datasets for testing:

| Dataset | Task |
|---|---|
| `WineQT.csv` | Wine quality classification |
| `Titanic-Dataset.csv` | Survival prediction |
| `Dry_Bean.csv` | Bean type classification |
| `bank-additional-full.csv` | Bank marketing classification |
| `predictive_maintenance.csv` | Equipment failure prediction |

## Tech Stack

- [LangGraph](https://github.com/langchain-ai/langgraph) — agent orchestration
- [LangChain](https://github.com/langchain-ai/langchain) — LLM chaining and prompts
- [Streamlit](https://streamlit.io) — web UI
- [scikit-learn](https://scikit-learn.org) — ML models
- [XGBoost](https://xgboost.readthedocs.io) — gradient boosting
- [pandas](https://pandas.pydata.org) / [matplotlib](https://matplotlib.org) / [seaborn](https://seaborn.pydata.org) — data and visualization
