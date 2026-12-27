"""API tests. CI has no real model (models/ is gitignored), so each test trains a tiny one
on the synthetic data from conftest and points the API at it."""

import json

import mlflow.sklearn
import pytest
from fastapi.testclient import TestClient

from churn import api, data, evaluate
from churn.train import split_xy

TRUSTED_TYPES = [
    "collections.OrderedDict",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
    "numpy.dtype",
    "sklearn.calibration._CalibratedClassifier",
]

CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 171.0,
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    X, y = split_xy(data.load())
    params = {"n_estimators": 20, "num_leaves": 8}
    model = evaluate.calibrated(evaluate.lgbm_pipeline(X, params)).fit(X, y)

    path = tmp_path / "champion"
    mlflow.sklearn.save_model(
        model, str(path), pyfunc_predict_fn="predict_proba", skops_trusted_types=TRUSTED_TYPES
    )
    meta = {"model": "churn", "version": 0, "threshold": 0.06}
    (path / "serving.json").write_text(json.dumps(meta))

    monkeypatch.setattr(api, "MODEL_DIR", path)
    api.load.cache_clear()
    yield TestClient(api.app)
    api.load.cache_clear()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_a_probability(client):
    r = client.post("/predict", json=CUSTOMER)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["will_churn"] == (body["churn_probability"] >= body["threshold"])
    assert body["threshold"] == 0.06


def test_predict_is_deterministic(client):
    first = client.post("/predict", json=CUSTOMER).json()
    second = client.post("/predict", json=CUSTOMER).json()
    assert first == second


def test_blank_total_charges_is_allowed(client):
    r = client.post("/predict", json={**CUSTOMER, "tenure": 0, "TotalCharges": None})
    assert r.status_code == 200


@pytest.mark.parametrize(
    "bad",
    [
        {k: v for k, v in CUSTOMER.items() if k != "tenure"},  # missing field
        {**CUSTOMER, "tenure": -5},  # negative tenure
        {**CUSTOMER, "Contract": "Two years"},  # unknown category
        {**CUSTOMER, "MonthlyCharges": 0},  # must be > 0
        {**CUSTOMER, "customerID": "1234"},  # extra field
    ],
)
def test_bad_input_returns_422(client, bad):
    assert client.post("/predict", json=bad).status_code == 422
