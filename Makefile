PYTHON ?= python3

.PHONY: setup lint typecheck test format all

setup:
	$(PYTHON) -m pip install --upgrade pip
	uv pip install -e ."[dev]"

lint:
	ruff check .

typecheck:
	mypy src/jax_microbatch

test:
	uv run pytest -q

format:
	ruff format .

all: lint typecheck test

