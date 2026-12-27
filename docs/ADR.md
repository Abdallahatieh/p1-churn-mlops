# Architecture Decision Records

## ADR-001: Use uv instead of pip/poetry
- Date: 2026-12-20
- Context: I need a fast, reproducible way to manage Python versions and dependencies.
- Decision: Use uv with a committed uv.lock.
- Rejected alternatives: pip + requirements.txt (no real lock file), poetry (slower, separate Python management).
- Consequences: Same versions on my machine, CI and Docker. Team members must install uv.

## ADR-002: Choose the decision threshold by cost, not 0.5
- Date: 2026-12-25
- Context: Missing a churner costs about KWD 240 (FN); a retention discount to a customer who would have stayed costs KWD 10 (FP). The default 0.5 threshold treats both errors as equal.
- Decision: Pick the threshold that minimises total cost on out-of-fold predictions on the training set (0.06). Store it next to the model in `serving.json` instead of hard-coding it in the API.
- Rejected alternatives: 0.5 (ignores costs); tuning the threshold on the test set (leaks the test set and overstates results).
- Consequences: Training cost fell from KWD 171,260 to KWD 33,380 and test cost from KWD 41,550 to KWD 8,770 (−79%). Many more customers get an offer, so the threshold must be re-derived if the costs change.

## ADR-003: Export the champion model to a folder; the container needs no MLflow server
- Date: 2026-12-27
- Context: The final model is registered in MLflow as `churn@champion`. The API must run in Docker, and running an MLflow server next to it adds a moving part that can fail.
- Decision: `churn.export` downloads `churn@champion` into `models/champion` (plus `serving.json` with the version and threshold). Docker Compose mounts that folder read-only at `/app/models`.
- Rejected alternatives: loading `models:/churn@champion` from an MLflow server at startup (extra service, network dependency); baking the model into the image (a rebuild for every new model).
- Consequences: The API starts with no network calls and a new champion needs only `export` + restart. The export step must not be forgotten, and `models/` is gitignored, so CI tests train a tiny model instead.

## ADR-004: Save the model with skops and an explicit list of trusted types
- Date: 2026-12-27
- Context: MLflow 3 saves sklearn models with skops. Unlike pickle, skops refuses to load any type it has not been told to trust, so a tampered model file cannot run arbitrary code.
- Decision: Keep skops and pass `skops_trusted_types` with exactly the five types our pipeline uses (LightGBM booster and classifier, sklearn calibration, numpy dtype, OrderedDict).
- Rejected alternatives: switching back to pickle/cloudpickle (any model file could execute code when loaded).
- Consequences: Loading the model is safe by default. If the pipeline gains a new model type, the list must be updated or registration fails loudly.
