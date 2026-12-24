"""Day 5: calibration, cost-based threshold, bootstrap CI, SHAP and slice analysis.

Run: uv run python -m churn.evaluate
"""

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # save plots to files, no window
import matplotlib.pyplot as plt
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

from churn.config import COST_FN, COST_FP
from churn.experiments import best_lgbm_params
from churn.features import make_preprocessor
from churn.train import CV, cat_columns, split_xy


def lgbm_pipeline(X: pd.DataFrame, params: dict) -> Pipeline:
    return Pipeline(
        [
            ("prep", make_preprocessor(cat_columns(X))),
            ("clf", lgb.LGBMClassifier(**params, verbose=-1)),
        ]
    )


def calibrated(model: Pipeline) -> CalibratedClassifierCV:
    """Isotonic calibration: fixes probabilities so 0.7 really means ~70% churn."""
    return CalibratedClassifierCV(model, method="isotonic", cv=5)


def oof_proba(model, X: pd.DataFrame, y: pd.Series):
    """Out-of-fold probabilities: every row is predicted by a model that never saw it."""
    return cross_val_predict(model, X, y, cv=CV, method="predict_proba")[:, 1]


def total_cost(y, proba, threshold: float) -> float:
    """Money lost: missed churners cost COST_FN each, wasted calls cost COST_FP each."""
    pred = proba >= threshold
    fn = np.sum((y == 1) & ~pred)
    fp = np.sum((y == 0) & pred)
    return fn * COST_FN + fp * COST_FP


def best_threshold(y, proba) -> tuple[float, float]:
    """Try every threshold from 0.01 to 0.99 and keep the cheapest one."""
    grid = np.linspace(0.01, 0.99, 99)
    costs = [total_cost(y, proba, t) for t in grid]
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i])


def bootstrap_ci(y, proba, threshold: float, n: int = 1000, seed: int = 42) -> dict:
    """Resample rows with replacement n times; report the 2.5% and 97.5% percentiles."""
    rng = np.random.default_rng(seed)
    y, proba = np.asarray(y), np.asarray(proba)
    aps, costs = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        aps.append(average_precision_score(y[idx], proba[idx]))
        costs.append(total_cost(y[idx], proba[idx], threshold))
    return {
        "average_precision": np.percentile(aps, [2.5, 97.5]),
        "cost": np.percentile(costs, [2.5, 97.5]),
    }


def shap_plot(X: pd.DataFrame, y, params: dict, path: str = "docs/shap_summary.png") -> None:
    """Fit on all training rows, then explain which features push churn up or down."""
    model = lgbm_pipeline(X, params).fit(X, y)
    X_t = model["prep"].transform(X)
    if hasattr(X_t, "toarray"):
        X_t = X_t.toarray()
    names = model["prep"].get_feature_names_out()
    sv = shap.TreeExplainer(model["clf"]).shap_values(X_t)
    if isinstance(sv, list):  # older shap returns one array per class
        sv = sv[1]
    shap.summary_plot(sv, X_t, feature_names=names, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"\nsaved {path}")


def slice_report(X: pd.DataFrame, y, proba, threshold: float) -> pd.DataFrame:
    """Performance per customer group: a model can be good overall and bad for one group."""
    df = pd.DataFrame({"y": np.asarray(y), "p": proba, "Contract": X["Contract"].to_numpy()})
    df["tenure_bucket"] = pd.cut(
        X["tenure"].to_numpy(), [-1, 6, 24, 72], labels=["0-6m", "7-24m", "25-72m"]
    )
    rows = []
    for col in ["Contract", "tenure_bucket"]:
        for group, g in df.groupby(col, observed=True):
            caught = ((g.p >= threshold) & (g.y == 1)).sum()
            rows.append(
                {
                    "slice": f"{col}={group}",
                    "n": len(g),
                    "churn_rate": g.y.mean(),
                    "AP": average_precision_score(g.y, g.p) if g.y.nunique() > 1 else np.nan,
                    "recall": caught / max(g.y.sum(), 1),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    X, y = split_xy(pd.read_parquet("data/train.parquet"))
    params = best_lgbm_params()

    cal = oof_proba(calibrated(lgbm_pipeline(X, params)), X, y)
    brier, ap = brier_score_loss(y, cal), average_precision_score(y, cal)
    print(f"calibrated  Brier={brier:.4f}  AP={ap:.3f}")

    t, cost = best_threshold(y, cal)
    cost_05 = total_cost(y, cal, 0.5)
    print(f"\nthreshold 0.50 -> cost ${cost_05:,.0f}")
    print(f"threshold {t:.2f} -> cost ${cost:,.0f}  (saves ${cost_05 - cost:,.0f})")

    ci = bootstrap_ci(y, cal, t)
    lo, hi = ci["average_precision"]
    print(f"\nAP 95% CI: [{lo:.3f}, {hi:.3f}]")
    lo, hi = ci["cost"]
    print(f"cost at {t:.2f} 95% CI: [${lo:,.0f}, ${hi:,.0f}]")

    shap_plot(X, y, params)

    print("\n" + slice_report(X, y, cal, t).to_markdown(index=False, floatfmt=".3f"))


if __name__ == "__main__":
    main()
