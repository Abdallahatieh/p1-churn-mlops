"""Day 6: train the final model and register it in MLflow as churn@champion.

Run: uv run python -m churn.register
"""

import mlflow
import pandas as pd
from mlflow import MlflowClient

from churn.evaluate import best_threshold, calibrated, lgbm_pipeline, oof_proba
from churn.experiments import best_lgbm_params
from churn.train import split_xy

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("p1-churn")

# MLflow saves sklearn models with skops (a safe format) and loads only types we trust.
# These are the standard library, numpy, sklearn and LightGBM types inside our pipeline.
TRUSTED_TYPES = [
    "collections.OrderedDict",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
    "numpy.dtype",
    "sklearn.calibration._CalibratedClassifier",
]


def main() -> None:
    X, y = split_xy(pd.read_parquet("data/train.parquet"))
    params = best_lgbm_params()

    # same threshold rule as Day 5: chosen on train out-of-fold predictions
    threshold, _ = best_threshold(y, oof_proba(calibrated(lgbm_pipeline(X, params)), X, y))

    final_model = calibrated(lgbm_pipeline(X, params)).fit(X, y)

    with mlflow.start_run(run_name="final"):
        info = mlflow.sklearn.log_model(
            final_model,
            name="model",
            registered_model_name="churn",
            input_example=X.head(3),
            pyfunc_predict_fn="predict_proba",
            skops_trusted_types=TRUSTED_TYPES,
        )
        mlflow.log_params(params)
        mlflow.log_metric("threshold", threshold)

    MlflowClient().set_registered_model_alias("churn", "champion", info.registered_model_version)
    print(
        f"registered churn v{info.registered_model_version} as @champion, threshold={threshold:.2f}"
    )


if __name__ == "__main__":
    main()
