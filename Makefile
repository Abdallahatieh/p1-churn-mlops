.PHONY: install lint test run docker
install: ; uv sync
lint:    ; uv run ruff check . && uv run ruff format --check .
test:    ; uv run pytest --cov=src
run:     ; uv run uvicorn ai_template.api:app --reload
docker:  ; docker build -t $(notdir $(CURDIR)) .
