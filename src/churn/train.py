import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from churn.config import SEED
from churn.data import TARGET
from churn.features import NUM, make_preprocessor

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
METRICS = ["roc_auc", "average_precision", "f1"]


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    return df.drop(columns=[TARGET]), df[TARGET].to_numpy()


def cat_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.select_dtypes(include=["object", "str"]).columns if c not in NUM]


def dummy_pipeline() -> DummyClassifier:
    return DummyClassifier(strategy="prior")


def baseline_pipeline(cat_cols: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("prep", make_preprocessor(cat_cols)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )


def cv_report(model, X, y) -> dict[str, tuple[float, float]]:
    res = cross_validate(model, X, y, cv=CV, scoring=METRICS)
    return {m: (float(np.mean(res[f"test_{m}"])), float(np.std(res[f"test_{m}"]))) for m in METRICS}


def main() -> None:
    X, y = split_xy(pd.read_parquet("data/train.parquet"))
    cats = cat_columns(X)
    models = {"dummy": dummy_pipeline(), "logreg": baseline_pipeline(cats)}

    print(f"{'model':<8}" + "".join(f"{m:>22}" for m in METRICS))
    for name, model in models.items():
        rep = cv_report(model, X, y)
        print(f"{name:<8}" + "".join(f"{f'{mu:.3f} ± {sd:.3f}':>22}" for mu, sd in rep.values()))


if __name__ == "__main__":
    main()
