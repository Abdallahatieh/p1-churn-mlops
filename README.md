# p1-churn-mlops

[![CI](https://github.com/Abdallahatieh/p1-churn-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/Abdallahatieh/p1-churn-mlops/actions/workflows/ci.yml)

Churn prediction service: calibrated LightGBM with a cost-based threshold, tracked in
MLflow and served by FastAPI in Docker. **Test PR-AUC 0.662 (95% CI 0.61–0.71) vs 0.265
baseline; the cost threshold cuts expected loss by 79%.**

## Problem
Predict which telecom customers will cancel (churn), so the business can offer a retention
discount before they leave. Missing a churner costs about 12 months of revenue (KWD 240);
a discount to someone who would have stayed costs KWD 10.

Data: IBM Telco Customer Churn (Kaggle `blastchar/telco-customer-churn`), 7,043 customers,
21 columns, 26.5% churn.

## Architecture
```mermaid
flowchart LR
    A[Kaggle CSV] --> B[data.py<br/>clean + frozen split]
    B --> C[train.parquet]
    B --> D[test.parquet<br/>used once]
    C --> E[train.py / tune.py<br/>5-fold CV + Optuna]
    E --> F[(MLflow<br/>experiments)]
    C --> G[evaluate.py<br/>calibration, cost threshold,<br/>bootstrap CI, SHAP, slices]
    D --> H[final_test.py]
    G --> I[register.py<br/>churn@champion]
    I --> F
    F --> J[export.py<br/>models/champion + serving.json]
    J --> K[FastAPI /predict<br/>in Docker Compose]
```

`data.py` (load, clean, frozen stratified split) → `features.py` (row-wise features +
ColumnTransformer inside a Pipeline) → `train.py` (5-fold stratified CV) → `tune.py`
(Optuna + MLflow) → `experiments.py` (named experiments, tracked in MLflow) →
`evaluate.py` (calibration, cost threshold, bootstrap CI, SHAP, slices) →
`final_test.py` (one-time check on the held-out test set).

## Results (5-fold CV on the training set)
| Model | CV Average Precision | CV ROC-AUC |
|---|---|---|
| Dummy (prior) | 0.265 | 0.500 |
| LogReg baseline | 0.660 ± 0.020 | 0.846 |
| LightGBM + Optuna (20 trials) | 0.672 ± 0.020 | 0.850 |

The test set was used once, on Day 5 (see Evaluation).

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

All choices below were made on **out-of-fold predictions on the training set**
(`uv run python -m churn.evaluate`). The test set was opened once, at the end.

### Calibration
Isotonic calibration (`CalibratedClassifierCV`) on the tuned LightGBM.

| | Brier ↓ | AP |
|---|---|---|
| Raw LightGBM | 0.1334 | 0.669 |
| Calibrated | 0.1333 | 0.668 |

LightGBM was already well calibrated (it trains on log-loss). Calibration is kept because the
probabilities feed a money decision, but the gain is negligible.

### Cost-based threshold
A missed churner costs KWD 240 (FN), a wasted discount KWD 10 (FP). Searching thresholds
0.01–0.99 on out-of-fold predictions:

| Threshold | Total cost (train, 5,634 customers) |
|---|---|
| 0.50 (default) | KWD 171,260 |
| **0.06 (chosen)** | **KWD 33,380** (−80%) |

The theoretical optimum for calibrated probabilities is FP / (FP + FN) = 10 / 250 = 0.04, close
to the 0.06 found, which is another sign the probabilities are trustworthy.

### Bootstrap 95% confidence intervals (1,000 resamples, train OOF)
- AP: **[0.642, 0.693]**
- Cost at 0.06: **[KWD 30,810, KWD 36,330]**

The Day 4 feature experiments moved AP by ~0.002, far less than this interval's width.

### What drives the prediction (SHAP)
![SHAP summary](docs/shap_summary.png)

- A month-to-month contract is the strongest churn driver; a two-year contract the strongest
  protector.
- Short tenure, high monthly charges, no OnlineSecurity / TechSupport, fiber optic and
  electronic-check payment all push churn up.
- This matches the EDA, so the model learned real patterns, not noise.

**Business action:** offer new month-to-month customers a discount to move to an annual
contract, bundled with OnlineSecurity.

### Slice analysis (train OOF, threshold 0.06)
| Slice | n | Churn rate | AP | Recall |
|---|---|---|---|---|
| Contract = Month-to-month | 3,102 | 0.427 | 0.702 | 0.998 |
| Contract = One year | 1,173 | 0.111 | 0.210 | 0.900 |
| Contract = Two year | 1,359 | 0.029 | 0.110 | **0.564** |
| Tenure 0–6 months | 1,170 | 0.522 | 0.780 | 1.000 |
| Tenure 7–24 months | 1,385 | 0.321 | 0.653 | 0.991 |
| Tenure 25–72 months | 3,079 | 0.143 | 0.429 | 0.936 |

The model is strongest where churn is common (new, month-to-month customers). Its weak spot is
two-year contracts: only 56% of churners there are caught, but they are rare (2.9%), so the
money at stake is small. Low AP in low-churn slices is expected, since AP scales with the base
rate.

### Final result on the held-out test set (used once)
`uv run python -m churn.final_test`: model trained on all training rows, threshold fixed from
train OOF.

| Metric | Train CV | **Test (1,409 customers)** |
|---|---|---|
| ROC-AUC | 0.850 | **0.848** |
| Average Precision | 0.668 | **0.662** (95% CI 0.609–0.711) |
| Brier | 0.1333 | **0.1347** |
| Cost at 0.50 | — | KWD 41,550 |
| Cost at 0.06 | — | **KWD 8,770 (−79%)** |

Test results match CV closely (test AP is inside the train CI), so there is no sign of
overfitting. No model changes were made after seeing these numbers.

## Serving (Day 6)
The final model (calibrated LightGBM on all training rows) is registered in MLflow as
`churn@champion`, exported to a folder, and served by FastAPI in Docker.

```bash
make serve                          # register + export + docker compose up --build
# or step by step:
uv run python -m churn.register      # train final model, register churn@champion
uv run python -m churn.export        # copy champion + serving.json to models/champion
docker compose up --build            # API on http://localhost:8000 (docs at /docs)
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @tests/sample.json
```

Interactive docs at `/docs`:

![API docs](docs/api_docs.png)

Example response:
```json
{"churn_probability": 0.7359, "will_churn": true, "threshold": 0.06, "model_version": 3}
```

- **Strict schema:** missing fields, unknown categories, negative tenure or extra fields → 422.
- **Threshold** comes from `serving.json`, saved next to the model, never hard-coded.
- **No MLflow server in the container:** `models/` is mounted read-only (see ADR-003).
- **Safe loading:** skops with an explicit list of trusted types (see ADR-004).
- **Tests** train a tiny model on synthetic data, so CI needs no real model.

## Limitations
- The business costs (KWD 240 / KWD 10) are assumptions, not measured values; the threshold
  should be re-derived if they change.
- One global threshold: recall on two-year contracts is only 56%.
- Only 20 Optuna trials; a longer search may find a little more.
- One static snapshot of customers: no drift monitoring yet.

## What I'd do next
- Day 6: register the calibrated model in the MLflow Model Registry and serve it with FastAPI
  in Docker.
- Try a per-contract threshold to lift recall on two-year contracts.
- Monitor score drift and re-check calibration on new data.
