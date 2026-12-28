PYTHON := .venv/bin/python
# Lets PyTorch use the CPU for the few operations the Mac GPU does not support.
export PYTORCH_ENABLE_MPS_FALLBACK := 1

.PHONY: setup device data duplicates split figures autoencoder patchcore coreset charts final errors cover app test lint format all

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

autoencoder: ## Train and judge the baseline, for example: make autoencoder CATEGORY=bottle
	$(PYTHON) -m src.train_autoencoder $(CATEGORY)

patchcore: ## Build and judge PatchCore, for example: make patchcore CATEGORY=bottle
	$(PYTHON) -m src.run_patchcore $(CATEGORY)

coreset: ## Compare memory bank sizes, for example: make coreset CATEGORY=bottle
	$(PYTHON) -m src.coreset_test $(CATEGORY)

charts:  ## Draw the charts that compare the results on validation
	$(PYTHON) -m src.charts
	$(PYTHON) -m src.compare

final:   ## Open the final test: it really runs only once, then it shows the saved results
	$(PYTHON) -m src.final_test

errors:  ## Draw every mistake PatchCore made in the final test, from the saved results
	$(PYTHON) -m src.error_analysis

cover:   ## Draw the pictures of the README and the summary, from the saved results
	$(PYTHON) -m src.cover

app:     ## Open the app in the browser (stop it with Ctrl+C)
	$(PYTHON) -m streamlit run app/app.py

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

all: data split figures autoencoder patchcore charts final errors cover test  ## Grows with the project: training, evaluation and figures come next
