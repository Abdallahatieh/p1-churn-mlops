.PHONY: install lint test run docker serve
install: ; uv sync
lint:    ; uv run ruff check . && uv run ruff format --check .
test:    ; uv run pytest --cov=src
run:     ; uv run uvicorn churn.api:app --reload
docker:  ; docker build -t $(notdir $(CURDIR)) .
serve:   ; uv run python -m churn.register && uv run python -m churn.export && docker compose up --build
