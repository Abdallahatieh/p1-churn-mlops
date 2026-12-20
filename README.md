# ai-template

## Problem
A reusable engineering template so every project starts with uv, ruff, pytest, Docker and CI already set up.

## Architecture
FastAPI app (`src/ai_template/api.py`) → tests (pytest) → Docker image → GitHub Actions CI.

## Results
| Check | Status |
|---|---|
| Tests | 3 passed |
| Coverage | 92% |

## Quickstart
```bash
make install && make run   # open http://localhost:8000/docs
```

## How it works
- `/health` returns the service status
- `/echo` returns the text and its length

## Evaluation
CI runs ruff, pytest (coverage ≥ 60%) and a Docker build on every push and PR.

## Limitations
Template only, no ML logic yet.

## What I'd do next
Use it as the starting point for P1.
