# p1-churn-mlops

## Problem
Predict which telecom customers will cancel (churn), so the business can offer a retention
discount before they leave. Missing a churner costs about 12 months of revenue (KWD 240);
a discount to someone who would have stayed costs KWD 10.

Data: IBM Telco Customer Churn (Kaggle `blastchar/telco-customer-churn`), 7,043 customers,
21 columns, 26.5% churn.

## Architecture
`data.py` (load, clean, frozen stratified split) → `features.py` (row-wise features +
ColumnTransformer inside a Pipeline) → `train.py` (5-fold stratified CV) → `tune.py`
(Optuna + MLflow) → `experiments.py` (named experiments, tracked in MLflow).

## Results (5-fold CV on the training set)
| Model | CV Average Precision | CV ROC-AUC |
|---|---|---|
| Dummy (prior) | 0.265 | 0.500 |
| LogReg baseline | 0.660 ± 0.020 | 0.846 |
| LightGBM + Optuna (20 trials) | 0.672 ± 0.020 | 0.850 |

The test set is untouched until Day 5.

## Experiments
Each experiment has a hypothesis written before running it. All runs are in MLflow
(`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`, experiment `p1-churn`).

| # | Hypothesis | LogReg AP | LightGBM AP | Conclusion |
|---|---|---|---|---|
| 1 | Baseline: raw features, no engineering | 0.660 ± 0.020 | — | Reference point |
| 2 | A tuned gradient-boosted model beats a linear one | — | 0.672 ± 0.020 | +0.012, within 1 std: small gain |
| 3 | `is_new = tenure < 6` helps, mostly LogReg (cannot learn thresholds) | 0.662 ± 0.016 | 0.672 ± 0.020 | +0.002 LogReg, 0 LGBM: as expected, but tiny |
| 4 | `n_services` (count of add-ons) captures lock-in | 0.660 ± 0.020 | 0.671 ± 0.020 | No gain: one-hot columns already carry it |
| 5 | Dropping `TotalCharges` (≈ tenure × MonthlyCharges) costs almost nothing | 0.658 ± 0.019 | 0.670 ± 0.021 | −0.002: confirmed, it is redundant |

**Takeaways**
- No feature changed results by more than the CV standard deviation. On this small tabular
  dataset, the raw features already hold most of the signal.
- LightGBM is only slightly better than LogReg. The simpler, more explainable model is a
  serious candidate.
- `TotalCharges` can be dropped with no loss, which removes a possible leakage concern.

## Quickstart
```bash
uv sync
kaggle datasets download -d blastchar/telco-customer-churn -p data/raw --unzip
uv run python -m churn.data          # frozen train/test split
uv run python -m churn.train         # Dummy vs LogReg CV table
uv run python -m churn.tune          # Optuna search, logged to MLflow
uv run python -m churn.experiments   # named experiments
uv run pytest                        # runs on synthetic data, no Kaggle needed
```

## Evaluation
- Primary metric: Average Precision (PR-AUC), because the classes are imbalanced (26.5%).
- Leakage tests: preprocessing lives inside the Pipeline; shuffled labels give ROC-AUC ≈ 0.5;
  `customerID` is dropped.
- CI runs ruff, pytest (coverage ≥ 60%) and a Docker build on every PR.

## Limitations
- Results are CV on the training set only; the test set is used once, on Day 5.
- Only 20 Optuna trials; a longer search may find a little more.
- The business costs (KWD 240 / KWD 10) are assumptions, not measured values.

## What I'd do next
Day 5: calibration, a cost-based threshold, bootstrap confidence intervals, SHAP and
slice analysis on the test set.
