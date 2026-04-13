.PHONY: help install test lint data repro modern ablate eval all clean

help:
	@echo "Targets: install, test, lint, data, repro, modern, ablate, eval, all, clean"

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests

data:
	python -m outperform.data.splits
	python -m outperform.data.entities

repro:
	bash scripts/run_repro.sh

modern:
	bash scripts/run_modern.sh

ablate:
	bash scripts/run_ablation.sh

eval:
	bash scripts/run_eval.sh

all: data repro modern ablate eval

clean:
	rm -rf outputs/ logs/ data/splits data/entities data/teacher data/scord data/crosslingual
