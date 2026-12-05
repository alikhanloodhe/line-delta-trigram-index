PY ?= python3

.PHONY: install lint test fuzz bench plots demo clean

install:
	$(PY) -m pip install -e ".[dev,bench,demo]"

lint:
	ruff check src tests
	mypy

test:
	pytest -m "not slow"

fuzz:
	pytest tests/fuzz -m slow

bench:
	$(PY) -m trigram_delta.bench run --config benchmarks/repos.json

plots:
	$(PY) -m trigram_delta.bench plots --results benchmarks/results/latest

demo:
	streamlit run demo/app.py

clean:
	rm -rf build dist *.egg-info src/*.egg-info .pytest_cache .mypy_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
