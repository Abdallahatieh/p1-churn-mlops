"""Day 6: churn prediction API.

Run locally: uv run uvicorn churn.api:app --reload
"""

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models/champion"))

app = FastAPI(title="churn-api")

YesNo = Literal["Yes", "No"]
NoInternet = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    """One customer. Wrong types, unknown values or missing fields return 422."""

    model_config = ConfigDict(extra="forbid")

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=100)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: NoInternet
    OnlineBackup: NoInternet
    DeviceProtection: NoInternet
    TechSupport: NoInternet
    StreamingTV: NoInternet
    StreamingMovies: NoInternet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(gt=0)
    TotalCharges: float | None = Field(default=None, ge=0)


@lru_cache
def load() -> tuple:
    """Load the model and its threshold once, on the first request."""
    model = mlflow.pyfunc.load_model(str(MODEL_DIR))
    meta = json.loads((MODEL_DIR / "serving.json").read_text())
    return model, round(float(meta["threshold"]), 4), int(meta["version"])


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(c: Customer) -> dict:
    model, threshold, version = load()
    row = pd.DataFrame([c.model_dump()])
    row["TotalCharges"] = row["TotalCharges"].astype(float)  # None -> NaN, like the raw data
    p = float(model.predict(row)[0][1])  # column 1 = probability of churn
    return {
        "churn_probability": round(p, 4),
        "will_churn": p >= threshold,
        "threshold": threshold,
        "model_version": version,
    }
