"""Tests for Day 5 evaluation helpers (run on the synthetic data from conftest)."""

import numpy as np

from churn import data, evaluate
from churn.config import COST_FN, COST_FP
from churn.train import split_xy

PARAMS = {"n_estimators": 20, "num_leaves": 8}


def test_total_cost_counts_fn_and_fp():
    y = np.array([1, 1, 0, 0])
    proba = np.array([0.9, 0.1, 0.8, 0.2])  # one FN, one FP at 0.5
    assert evaluate.total_cost(y, proba, 0.5) == COST_FN + COST_FP


def test_best_threshold_is_low_when_fn_is_expensive():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    proba = np.clip(y * 0.5 + rng.random(500) * 0.5, 0, 1)
    t, cost = evaluate.best_threshold(y, proba)
    assert t <= 0.5
    assert cost <= evaluate.total_cost(y, proba, 0.5)


def test_bootstrap_ci_is_ordered():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    proba = rng.random(300)
    ci = evaluate.bootstrap_ci(y, proba, 0.3, n=50)
    lo, hi = ci["average_precision"]
    assert lo <= hi


def test_calibrated_oof_and_slices():
    X, y = split_xy(data.load())
    proba = evaluate.oof_proba(evaluate.calibrated(evaluate.lgbm_pipeline(X, PARAMS)), X, y)
    assert proba.shape == (len(X),)
    assert ((proba >= 0) & (proba <= 1)).all()

    report = evaluate.slice_report(X, y, proba, 0.3)
    assert set(report.columns) == {"slice", "n", "churn_rate", "AP", "recall"}
    assert report["n"].sum() == 2 * len(X)  # contract slices + tenure slices


def test_shap_plot_writes_file(tmp_path):
    X, y = split_xy(data.load())
    out = tmp_path / "shap.png"
    evaluate.shap_plot(X, y, PARAMS, path=str(out))
    assert out.exists()
