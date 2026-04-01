"""
FastAPI wrapper for the ML Classifier Agent (LangGraph pipeline).
Exposes the multi-agent pipeline as a REST API with CSV file upload.
"""
import os
import tempfile
import uuid
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv

load_dotenv()

from workflows.state import WorkflowState
from agents.data_analyzer import data_analyzer
from agents.planner import planner
from agents.plan_finalizer import plan_finalizer
from agents.code_generator import code_generator
from agents.implementer import implementer

app = FastAPI(
    title="ML Classifier Agent",
    description="LangGraph multi-agent pipeline that analyzes a CSV, plans an ML strategy, generates code, and executes a classifier.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "healthy", "service": "ml-classifier-agent"}


@app.get("/")
def root():
    return {
        "service": "ML Classifier Agent",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "run": "POST /run  (multipart: file + target_col + optional params)",
    }


@app.post("/run")
async def run_pipeline(
    file: UploadFile = File(..., description="CSV dataset to classify"),
    target_col: str = Form(..., description="Name of the target column"),
    model_preference: str = Form("Auto-select", description="Auto-select | Random Forest | XGBoost | Logistic Regression | Neural Network"),
    test_size: float = Form(0.2, description="Fraction of data held out for testing (0.1–0.5)"),
    cv_folds: int = Form(5, description="Number of cross-validation folds (3–10)"),
):
    """
    Run the full ML pipeline on an uploaded CSV.

    Steps executed:
    1. DataAnalyzer  — profile the dataset, generate LLM narrative
    2. Planner       — create ML strategy (preprocessing + model choice)
    3. PlanFinalizer — convert strategy to executable step-by-step plan
    4. CodeGenerator — generate Python ML code from the plan
    5. Implementer   — execute the code, capture metrics and plots

    Returns generated code, metrics, execution output, and logs.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    # Save upload to a temp file that persists for the duration of the pipeline
    suffix = f"_{uuid.uuid4().hex[:8]}.csv"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        contents = await file.read()
        tmp.write(contents)
        tmp.flush()
        tmp.close()

        dataset_path = tmp.name

        state = WorkflowState(
            user_input={
                "target_col": target_col,
                "model_preference": model_preference,
                "test_size": test_size,
                "cv_folds": cv_folds,
            },
            dataset_path=dataset_path,
        )

        # Run the pipeline — each step mutates and returns state
        state = data_analyzer(state)
        state = planner(state)
        state = plan_finalizer(state)
        state = code_generator(state)
        state = implementer(state)

        return JSONResponse({
            "status": state.status,
            "metrics": state.metrics,
            "generated_code": state.model_code,
            "model_output": state.model_output,
            "error": state.error_message,
            "logs": state.logs,
            "plan_steps": len(state.final_plan) if state.final_plan else 0,
        })

    finally:
        # Clean up the temp file
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
