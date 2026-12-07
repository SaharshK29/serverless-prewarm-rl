.DEFAULT_GOAL := help
.PHONY: help setup lint fmt typecheck test ci clean

help:
	@echo "setup      install dependencies and git hooks"
	@echo "lint       ruff check + format check"
	@echo "fmt        ruff format and autofix (writes)"
	@echo "typecheck  basedpyright in typeCheckingMode=all"
	@echo "test       pytest with coverage"
	@echo "ci         everything CI runs, in CI order"
	@echo "clean      remove caches and build output"

setup:
	uv sync --dev
	uv run pre-commit install

lint:
	uv run ruff check
	uv run ruff format --check

fmt:
	uv run ruff format
	uv run ruff check --fix

typecheck:
	uv run basedpyright

test:
	uv run pytest --cov --cov-report=term-missing

ci: lint typecheck test

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov dist build
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
