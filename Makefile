# FINN developer task runner.
# Run `make help` for the available targets.

PYTHON ?= python
PIP    ?= $(PYTHON) -m pip

.DEFAULT_GOAL := help
.PHONY: help install install-notebooks test test-fast test-slow lint format typecheck clean all

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

install: ## Editable install with dev tooling + pre-commit hooks
	$(PIP) install -e ".[dev]"
	pre-commit install

install-notebooks: ## Also install the Jupyter notebook extras
	$(PIP) install -e ".[dev,notebooks]"

test: ## Run the full test suite
	$(PYTHON) -m pytest

test-fast: ## Run only the fast tests (skip training/large simulations)
	$(PYTHON) -m pytest -m "not slow"

test-slow: ## Run only the slow (training / Monte-Carlo convergence) tests
	$(PYTHON) -m pytest -m "slow"

lint: ## Lint with ruff (no changes)
	$(PYTHON) -m ruff check src/ tests/

format: ## Auto-fix lint issues and sort imports
	$(PYTHON) -m ruff check --fix src/ tests/

all: format lint test ## Format, lint, then test

clean: ## Remove caches and build artifacts
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
