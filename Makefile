PYTHON := .venv/bin/python
# Lets PyTorch use the CPU for the few operations the Mac GPU does not support.
export PYTORCH_ENABLE_MPS_FALLBACK := 1

.PHONY: setup device data duplicates split figures test lint format all

setup:   ## Create the virtual environment and install the pinned libraries
	python3.11 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt

device:  ## Check whether the Mac GPU (mps) works and how fast it is
	$(PYTHON) -m src.device

data:    ## Download the chosen MVTec AD categories into data/raw/
	$(PYTHON) -m src.download

duplicates:  ## Rank the most similar photos, to be checked by eye
	$(PYTHON) -m src.duplicates

split:   ## Create the data split once (an existing one is never replaced)
	$(PYTHON) -m src.split

figures: ## Draw the figures in reports/figures/
	$(PYTHON) -m src.figures

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format:
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

all: data split figures test  ## Grows with the project: training, evaluation and figures come next
