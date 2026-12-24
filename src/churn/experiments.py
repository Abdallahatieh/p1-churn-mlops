"""Day 4: named experiments, each with a written hypothesis, all tracked in MLflow.

Run: uv run python -m churn.experiments
"""

import lightgbm as lgb
import mlflow
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from churn.features import NUM, add_features, make_preprocessor
from churn.train import cat_columns, cv_report, split_xy

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("p1-churn")

EXPERIMENTS = {
    "exp1-baseline": {
        "hypothesis": "Reference point: the raw features, no engineering.",
        "kwargs": {},
    },
    "exp3-is-new": {
        "hypothesis": "Churners have ~18 months tenure vs ~38 for stayers, so a flag for "
        "tenure < 6 should help, mostly for LogReg which cannot learn thresholds.",
        "kwargs": {"is_new": True},
    },
    "exp4-n-services": {
        "hypothesis": "Customers with more add-on services are more locked in, so a count of "
        "services should lower predicted churn for them.",
        "kwargs": {"n_services": True},
    },
    "exp5-drop-total": {
        "hypothesis": "TotalCharges ~ tenure x MonthlyCharges, so dropping it should cost "
        "almost nothing and removes a possible leakage risk.",
        "kwargs": {"drop_total": True},
    },
}


def best_lgbm_params() -> dict:
    """Read the best params found by churn.tune (Day 4 Optuna search) from MLflow."""
    runs = mlflow.search_runs(
        experiment_names=["p1-churn"],
        filter_string="tags.mlflow.runName = 'lgbm-optuna'",
        order_by=["start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        raise SystemExit("Run `uv run python -m churn.tune` first.")
    row = runs.iloc[0]
    params = {c.removeprefix("params.best_"): row[c] for c in runs if c.startswith("params.best_")}
    ints = {"n_estimators", "num_leaves", "min_child_samples"}
    return {k: int(v) if k in ints else float(v) for k, v in params.items()} | {"subsample_freq": 1}


def build(model_name: str, kwargs: dict, X: pd.DataFrame, lgbm_params: dict) -> Pipeline:
    X_feat = add_features(X, **kwargs)
    num_cols = [c for c in [*NUM, "is_new", "n_services"] if c in X_feat.columns]
    clf = (
        LogisticRegression(max_iter=2000, class_weight="balanced")
        if model_name == "logreg"
        else lgb.LGBMClassifier(**lgbm_params, verbose=-1)
    )
    return Pipeline(
        [
            ("feat", FunctionTransformer(add_features, kw_args=kwargs)),
            ("prep", make_preprocessor(cat_columns(X_feat), num_cols)),
            ("clf", clf),
        ]
    )


def main() -> None:
    X, y = split_xy(pd.read_parquet("data/train.parquet"))
    lgbm_params = best_lgbm_params()
    rows = []
    for exp_name, exp in EXPERIMENTS.items():
        for model_name in ["logreg", "lgbm"]:
            with mlflow.start_run(run_name=f"{exp_name}-{model_name}"):
                mlflow.set_tag("hypothesis", exp["hypothesis"])
                mlflow.log_params({"model": model_name, **exp["kwargs"]})
                rep = cv_report(build(model_name, exp["kwargs"], X, lgbm_params), X, y)
                for k, (mean, std) in rep.items():
                    mlflow.log_metric(f"cv_{k}", mean)
                    mlflow.log_metric(f"cv_{k}_std", std)
            ap, ap_sd = rep["average_precision"]
            auc, _ = rep["roc_auc"]
            rows.append((exp_name, model_name, ap, ap_sd, auc))
            print(f"{exp_name:<18}{model_name:<8} AP={ap:.3f} ± {ap_sd:.3f}  ROC-AUC={auc:.3f}")

    print("\n| Experiment | Model | CV Average Precision | CV ROC-AUC |")
    print("|---|---|---|---|")
    for exp_name, model_name, ap, ap_sd, auc in rows:
        print(f"| {exp_name} | {model_name} | {ap:.3f} ± {ap_sd:.3f} | {auc:.3f} |")


if __name__ == "__main__":
    main()
