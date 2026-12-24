from churn.data import load
from churn.features import SERVICES, add_features


def test_add_features_is_new_and_n_services():
    df = load()
    out = add_features(df, is_new=True, n_services=True)
    assert set(out["is_new"].unique()) <= {0, 1}
    assert (out.loc[out["tenure"] < 6, "is_new"] == 1).all()
    assert out["n_services"].between(0, len(SERVICES)).all()


def test_add_features_drop_total_and_no_mutation():
    df = load()
    out = add_features(df, drop_total=True)
    assert "TotalCharges" not in out.columns
    assert "TotalCharges" in df.columns  # the input DataFrame is not changed
