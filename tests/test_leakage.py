import numpy as np
from sklearn.pipeline import Pipeline

from churn.data import load
from churn.train import baseline_pipeline, cat_columns, cv_report, split_xy


def test_preprocessing_lives_inside_pipeline():
    """The scaler must be fitted inside each CV fold, never on all the data."""
    X, _ = split_xy(load())
    model = baseline_pipeline(cat_columns(X))
    assert isinstance(model, Pipeline)
    assert model.steps[0][0] == "prep"


def test_shuffled_labels_give_chance_auc():
    """If labels are random, ROC-AUC must be ~0.5. Much higher means something leaks."""
    X, y = split_xy(load())
    y = y.copy()
    np.random.default_rng(0).shuffle(y)
    auc, _ = cv_report(baseline_pipeline(cat_columns(X)), X, y)["roc_auc"]
    assert 0.45 < auc < 0.55


def test_no_id_column():
    assert "customerID" not in load().columns


def test_blank_total_charges_become_nan():
    df = load()
    assert df["TotalCharges"].isna().sum() == (df["tenure"] == 0).sum()
