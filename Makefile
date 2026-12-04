IMAGE_NAME=path-planning-hga
TAG=$(shell git describe --tags --always --dirty 2>/dev/null || echo latest)
CONTAINER_NAME_JUPYTER=path-planning-jupyter
RUNS?=runs/default

.PHONY: install test reproduce report build open-paper

# --- native (no docker) ------------------------------------------------------
install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest

# Reproduce the paper's tables (modes A, C, F and emergency EMC) with the default budget.
# Resumable: rerun to continue an interrupted batch.  WORKERS=4 to parallelise.
reproduce:
	naboo run --out $(RUNS) --workers $(or $(WORKERS),1)
	naboo report $(RUNS)

report:
	naboo report $(RUNS)

# --- docker ------------------------------------------------------------------
build:
	@sed -e 's|{NAME}|$(IMAGE_NAME)|g' -e 's|{VERSION}|$(TAG)|g' Dockerfile \
	| docker build -t $(IMAGE_NAME):$(TAG) -f - .

open-paper: build
	docker run -it --rm -p 8888:8888 --name=$(CONTAINER_NAME_JUPYTER) $(IMAGE_NAME):$(TAG) \
		jupyter lab --ip 0.0.0.0 --no-browser --allow-root
