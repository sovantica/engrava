SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

PYTHON ?= $(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts/python.exe,$(if $(wildcard .venv/bin/python),.venv/bin/python,python))
PIP    ?= $(PYTHON) -m pip
PYTEST_ARGS ?=
RUFF_ARGS   ?=
MYPY_ARGS   ?=

ifeq ($(OS),Windows_NT)
MAKE := make
endif

ifneq (,$(findstring xterm,$(TERM)))
    BLUE  := \033[34m
    GREEN := \033[32m
    YELLOW := \033[33m
    RED   := \033[31m
    RESET := \033[0m
else
    BLUE := GREEN := YELLOW := RED := RESET :=
endif

.PHONY: help install clean lint fmt fmt-check typecheck workflow-lint test test-cov check
.PHONY: gate hooks-active
.PHONY: verify-wheel-data smoke-gate _check-python

help:
	@echo ""
	@echo "$(BLUE)Engrava — Development Commands$(RESET)"
	@echo ""
	@echo "  install             Install package + dev dependencies + git hooks"
	@echo "  clean               Remove build/cache artifacts"
	@echo ""
	@echo "  lint                Ruff lint check"
	@echo "  fmt                 Ruff format (write changes)"
	@echo "  fmt-check           Ruff format check (read-only)"
	@echo "  typecheck           Mypy strict"
	@echo "  workflow-lint       actionlint over .github/workflows (pinned; needs the workflow-lint extra)"
	@echo "  test                pytest (90% cov enforced)"
	@echo "  test-cov            pytest + HTML coverage report"
	@echo "  check               Full quality gate: lint + fmt-check + typecheck + workflow-lint + test"
	@echo "  gate                Fast gate: hooks-active + lint + fmt-check + typecheck + workflow-lint + goldens"
	@echo "  hooks-active        Confirm core.hooksPath is actually wired"
	@echo ""
	@echo "$(GREEN)Pre-release (not part of check — builds wheel + sdist):$(RESET)"
	@echo "  verify-wheel-data   Verify schema_core.sql + synthetic-v1.json bundled in wheel/sdist"
	@echo "  smoke-gate          Pre-publish quality gate (synthetic benchmark binding ACs)"
	@echo ""

install:
	@echo "$(BLUE)>> Installing engrava + dev dependencies$(RESET)"
	$(PIP) install --upgrade pip setuptools wheel
	$(PIP) install -e ".[dev,workflow-lint]"
	@bash scripts/install_hooks.sh
	@echo "$(GREEN)>> Done. Run 'make check' to verify quality gate.$(RESET)"

clean:
	rm -rf build/ dist/ src/*.egg-info
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	rm -rf .coverage .coverage.* htmlcov coverage.xml
	find . \( -type d -name __pycache__ -o -type f -name '*.pyc' \) -prune -exec rm -rf {} +

lint:
	@echo "$(BLUE)>> Ruff lint$(RESET)"
	$(PYTHON) -m ruff check src/ tests/ examples/ scripts/ $(RUFF_ARGS)

fmt:
	$(PYTHON) -m ruff format src/ tests/ examples/ scripts/
	$(PYTHON) -m ruff check --fix src/ tests/ examples/ scripts/

fmt-check:
	@echo "$(BLUE)>> Ruff format check$(RESET)"
	$(PYTHON) -m ruff format --check src/ tests/ examples/ scripts/
	$(PYTHON) -m ruff check src/ tests/ examples/ scripts/

typecheck:
	@echo "$(BLUE)>> Mypy strict$(RESET)"
	$(PYTHON) -m mypy --strict src/ $(MYPY_ARGS)

# Lints every workflow file in .github/workflows/ with the actionlint that the
# 'workflow-lint' extra pins, so this gate and CI check the same thing. The
# executable is read from the selected interpreter's scripts directory, never
# from PATH. Discovery is the default one (run from the repository root, no file
# arguments), so every .yml and .yaml file there is linted. shellcheck and
# pyflakes are off: GitHub's runner has shellcheck and a developer machine may
# not, so with them on the two sides would check different things.
# What this catches: an invalid workflow file before it reaches GitHub. The CI
# step that runs this cannot report GitHub rejecting ci.yml itself (GitHub
# refuses that file before any job runs); it covers the other workflow files
# and later edits to them.
# The install hint is additive ('dev' stays installed): 'uv sync --extra
# workflow-lint' is exact by default and would remove the dev tools.
workflow-lint: _check-python
	@echo "$(BLUE)>> actionlint$(RESET)"
	@scripts_dir="$$($(PYTHON) -c 'import sysconfig; print(sysconfig.get_path("scripts"))')"; \
	exe=""; \
	for candidate in "$$scripts_dir/actionlint" "$$scripts_dir/actionlint.exe"; do \
		if [ -f "$$candidate" ]; then exe="$$candidate"; break; fi; \
	done; \
	if [ -z "$$exe" ]; then \
		if $(PYTHON) -m pip --version >/dev/null 2>&1; then \
			hint='$(PYTHON) -m pip install -e ".[dev,workflow-lint]"'; \
		else \
			hint='uv pip install --python "$(PYTHON)" -e ".[dev,workflow-lint]"'; \
		fi; \
		printf '%s\n' ">> actionlint is not installed for $(PYTHON). Run: $$hint"; \
		exit 1; \
	fi; \
	"$$exe" -shellcheck= -pyflakes=

test:
	@echo "$(BLUE)>> pytest$(RESET)"
	$(PYTHON) -m pytest --cov=engrava --cov-fail-under=90 $(PYTEST_ARGS)

test-cov:
	$(PYTHON) -m pytest --cov=engrava --cov-report=term-missing --cov-report=html $(PYTEST_ARGS)
	@echo "$(GREEN)>> Coverage HTML: htmlcov/index.html$(RESET)"

# Guard: validate Python interpreter before any quality gate step.
# Catches broken venv (interpreter path exists but binary is missing/corrupt).
_check-python:
	@$(PYTHON) --version >/dev/null 2>&1 || \
		(echo "$(RED)>> Python not found or venv broken. Run 'make install' or 'uv sync'.$(RESET)" && exit 1)

check: _check-python
	@echo "$(BLUE)>> Full quality gate$(RESET)"
	@$(MAKE) lint
	@$(MAKE) fmt-check
	@$(MAKE) typecheck
	@$(MAKE) workflow-lint
	@$(MAKE) test
	@echo "$(GREEN)>> Quality gate PASSED$(RESET)"

# Confirms git hooks are actually wired, not just present on disk.
# A hook that has quietly stopped running is worse than no hook at all: the
# absence of failures reads as a pass. See scripts/check_hooks_active.sh.
hooks-active:
	@bash scripts/check_hooks_active.sh

# Fast gate — no test suite, so it stays fast enough to run before every
# merge. Mirrors ci.yml's static jobs (lint, format, types, workflow lint,
# generated-goldens drift) and additionally confirms the local commit-msg hook is still wired,
# since that hook is this repository's only defence for a commit a local
# squash merge creates. See CONTRIBUTING.md for what it does and does not
# cover on a release branch that never becomes a pull request.
# Deliberately separate from 'check' above, which it does not replace.
gate: _check-python hooks-active
	@echo "$(BLUE)>> Fast gate (lint + format + types + workflow lint + goldens)$(RESET)"
	@$(MAKE) lint
	@$(MAKE) fmt-check
	@$(MAKE) typecheck
	@$(MAKE) workflow-lint
	$(PYTHON) scripts/regenerate_search_goldens.py --check
	@echo "$(GREEN)>> gate PASSED$(RESET)"

# Pre-release check — intentionally NOT part of 'check'.
# Runs 'python -m build' (slow) and asserts schema_core.sql + synthetic-v1.json
# are bundled in both the wheel and sdist. Run manually before tagging a release.
verify-wheel-data: _check-python
	@echo "$(BLUE)>> Verifying wheel + sdist package data$(RESET)"
	$(PYTHON) scripts/verify_wheel_data.py
	@echo "$(GREEN)>> verify-wheel-data PASSED$(RESET)"

# Pre-release quality gate — intentionally NOT part of 'check'.
# Drives the bundled synthetic benchmark in binding-AC mode and checks
# the committed floors in scripts/check_smoke_gate.py. Hard fail blocks the publish workflow.
# Requires the embeddings-local extra (sentence-transformers + torch).
smoke-gate: _check-python
	@echo "$(BLUE)>> Pre-publish smoke gate$(RESET)"
	$(PYTHON) scripts/check_smoke_gate.py
	@echo "$(GREEN)>> smoke-gate PASSED$(RESET)"
