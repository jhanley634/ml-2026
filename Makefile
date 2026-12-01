
PROJECT := ml-2026
SHELL := bash
PATH += $(HOME)/.local/bin
ACTIVATE := source .venv/bin/activate
# PYTHONPATH := .

all:
	ls -l

.venv:
	which uv || curl -LsSf https://astral.sh/uv/install.sh | sh
	uv venv

install: .venv
	$(ACTIVATE) && uv sync
	$(ACTIVATE) && pre-commit install

STRICT = --strict --warn-unreachable --ignore-missing-imports --no-namespace-packages
BLACK := black  # --target-version py314

ruff-check:
	$(ACTIVATE) && $(BLACK) . && ruff check --preview --fix
lint: ruff-check
	$(ACTIVATE) && isort .
	$(ACTIVATE) && ty check
	$(ACTIVATE) && unset PYTHONPATH && pyrefly check --summary=none .
	$(ACTIVATE) && mypy $(STRICT) .
	$(ACTIVATE) && pyright .

COVERAGE = --cov --cov-report=term-missing

test:
	$(ACTIVATE) && python -m unittest */*/*_test.py so_2026/m??/*/*_test.py
	$(ACTIVATE) && pytest $(COVERAGE) {scrape,so_2026/{m??,m??/*}}/*_test.py

CACHES := .mypy_cache/ .pyre/ .pytype/ .ruff_cache/
clean-caches:
	rm -rf $(CACHES)
clean: clean-caches
	rm -rf .venv/

.PHONY: all .venv install ruff-check lint test clean-caches clean
