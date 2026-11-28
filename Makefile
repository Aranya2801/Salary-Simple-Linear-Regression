.PHONY: install test results sim all

install:
	pip install -e ".[dev]"

test:
	pytest -q

results:
	python experiments/original_25.py
	python experiments/extended_500.py

# slow-ish (~1 min)
sim:
	python experiments/coverage_sim.py

all: test results sim
