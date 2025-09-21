# -------- Project Makefile --------
SHELL := /usr/bin/env bash   # for process substitution >( ... )

# Virtualenv path
VENV ?= ../penn_pos_venv

# Resolve python/pip: use venv if it exists, else fall back to system
PYTHON := $(if $(wildcard $(VENV)/bin/python*),$(VENV)/bin/python3,python3)
PIP    := $(if $(wildcard $(VENV)/bin/pip),$(VENV)/bin/pip,pip)

# Silence TensorFlow/Abseil info/warnings during "run"
#   TF_CPP_MIN_LOG_LEVEL=3 -> only TF errors
#   ABSL_LOGGING_MIN_LOG_LEVEL=3 -> only Abseil errors
#   PYTHONWARNINGS=ignore  -> suppress Python warnings (e.g., Keras deprecations)
RUN_ENV := TF_CPP_MIN_LOG_LEVEL=3 ABSL_LOGGING_MIN_LOG_LEVEL=3 PYTHONWARNINGS=ignore

# Filter for a couple of stubborn early INFO lines while preserving real errors.
# Disable with: make run NOFILTER=1
ERR_FILTER = 2> >(grep -vE 'All log messages before absl::InitializeLog|gpu_device\.cc:.*Created device')

.PHONY: help install run main format chill

help:
	@echo "Targets:"
	@echo "  install   - create venv ($(VENV)) and install requirements"
	@echo "  run/main  - run main.py with warnings silenced"
	@echo "  format    - format code with Black"
	@echo "  chill     - regenerate requirements with pip-chill"
	@echo ""
	@echo "Tips:"
	@echo "  Use an external venv: make VENV=../penn_pos_venv run"
	@echo "  Disable filters for debugging: make run NOFILTER=1"

install:
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

# Alias: `make run` or `make main`
run: main
main:
	@$(RUN_ENV) $(PYTHON) -W ignore main.py $(if $(NOFILTER),,${ERR_FILTER})

format:
	$(PYTHON) -m black .

chill:
	@which $(VENV)/bin/pip-chill >/dev/null 2>&1 || (echo "Installing pip-chill..."; $(PYTHON) -m pip install pip-chill)
	$(VENV)/bin/pip-chill > requirements.txt
