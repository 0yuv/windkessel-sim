PY ?= python3
export PYTHONPATH := src

.PHONY: test data eval clean

test:
	$(PY) -m pytest -q

data:
	$(PY) -m windkessel.sweep --n 5000

eval:
	$(PY) -m windkessel.eval

clean:
	rm -rf results __pycache__ src/windkessel/__pycache__ .pytest_cache
