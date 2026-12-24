"""Day 5: the ONE final check on the held-out test set. Run it once, then don't tune again.

Run: uv run python -m churn.final_test
"""

import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from churn.evaluate import (
    best_threshold,
    bootstrap_ci,
    calibrated,
    lgbm_pipeline,
    oof_proba,
    total_cost,
)
from churn.experiments import best_lgbm_params
from churn.train import split_xy


def main() -> None:
    X_train, y_train = split_xy(pd.read_parquet("data/train.parquet"))
    X_test, y_test = split_xy(pd.read_parquet("data/test.parquet"))
    params = best_lgbm_params()

    # threshold is chosen on TRAIN out-of-fold predictions only, never on test
    t, _ = best_threshold(
        y_train, oof_proba(calibrated(lgbm_pipeline(X_train, params)), X_train, y_train)
    )

    model = calibrated(lgbm_pipeline(X_train, params)).fit(X_train, y_train)
    p = model.predict_proba(X_test)[:, 1]

    print(f"TEST set: {len(y_test)} customers, churn rate {y_test.mean():.3f}")
    print(f"ROC-AUC = {roc_auc_score(y_test, p):.3f}")
    print(f"AP      = {average_precision_score(y_test, p):.3f}")
    print(f"Brier   = {brier_score_loss(y_test, p):.4f}")
    print(f"\ncost at 0.50 = ${total_cost(y_test, p, 0.5):,.0f}")
    print(f"cost at {t:.2f} = ${total_cost(y_test, p, t):,.0f}")

    ci = bootstrap_ci(y_test, p, t)
    lo, hi = ci["average_precision"]
    print(f"\nAP 95% CI: [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
