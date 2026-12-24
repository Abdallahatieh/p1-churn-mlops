import lightgbm as lgb
import mlflow
import optuna
import pandas as pd
from sklearn.pipeline import Pipeline

from churn.features import make_preprocessor
from churn.train import cat_columns, cv_report, split_xy

mlflow.set_tracking_uri("sqlite:///mlflow.db")  # sqlite is required for the Model Registry
mlflow.set_experiment("p1-churn")


def objective(trial, X, y, cats):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1500),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 200),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
    }
    model = Pipeline(
        [("prep", make_preprocessor(cats)), ("clf", lgb.LGBMClassifier(**params, verbose=-1))]
    )
    with mlflow.start_run(nested=True):
        mlflow.log_params(params)
        rep = cv_report(model, X, y)
        for k, (mean, std) in rep.items():
            mlflow.log_metric(f"cv_{k}", mean)
            mlflow.log_metric(f"cv_{k}_std", std)
    return rep["average_precision"][0]


def run(X, y, cats, n_trials=50):
    with mlflow.start_run(run_name="lgbm-optuna"):
        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
        )
        study.optimize(lambda t: objective(t, X, y, cats), n_trials=n_trials)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_cv_ap", study.best_value)
    return study


if __name__ == "__main__":
    X, y = split_xy(pd.read_parquet("data/train.parquet"))
    study = run(X, y, cat_columns(X), n_trials=20)
    print(f"best CV average_precision = {study.best_value:.3f}")
    print(study.best_params)
