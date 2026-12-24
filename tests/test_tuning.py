"""Smoke tests for Day 4: Optuna tuning and the named experiments."""

import mlflow
import pytest

from churn import data, experiments, tune
from churn.train import cat_columns, split_xy


@pytest.fixture
def xy():
    return split_xy(data.load())


@pytest.fixture
def tmp_mlflow(tmp_path, monkeypatch):
    """Keep MLflow runs in a throwaway sqlite db, never the real one."""
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment("p1-churn")
    yield
    mlflow.set_tracking_uri("sqlite:///mlflow.db")


def test_tune_then_read_best_params(xy, tmp_mlflow):
    X, y = xy
    study = tune.run(X, y, cat_columns(X), n_trials=1)
    assert 0 < study.best_value <= 1

    params = experiments.best_lgbm_params()
    assert isinstance(params["n_estimators"], int)
    assert params["subsample_freq"] == 1


def test_best_params_without_tuning_exits(tmp_mlflow):
    with pytest.raises(SystemExit):
        experiments.best_lgbm_params()


@pytest.mark.parametrize("model_name", ["logreg", "lgbm"])
@pytest.mark.parametrize("name", list(experiments.EXPERIMENTS))
def test_every_experiment_pipeline_fits(xy, model_name, name):
    X, y = xy
    kwargs = experiments.EXPERIMENTS[name]["kwargs"]
    model = experiments.build(model_name, kwargs, X, {"n_estimators": 20})
    proba = model.fit(X, y).predict_proba(X)[:, 1]
    assert proba.shape == (len(X),)
