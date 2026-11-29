ifeq ($(OS),Windows_NT)
	VENV_PY := .venv/Scripts/python.exe
else
	VENV_PY := .venv/bin/python
endif

PYTHON ?= $(if $(wildcard $(VENV_PY)),$(VENV_PY),python)
RUFF ?= $(if $(wildcard .venv/Scripts/ruff.exe),.venv/Scripts/ruff.exe,ruff)

IMAGE ?= assets/sample_road.jpg
OUT_DIR ?= results/infer

.PHONY: setup data train eval infer benchmark extra test lint all

setup:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) scripts/run_data.py --config configs/dataset.yaml

train:
	$(PYTHON) scripts/run_train.py --config configs/train.yaml --dataset configs/dataset.yaml

eval:
	$(PYTHON) scripts/run_eval.py --config configs/train.yaml --dataset configs/dataset.yaml

infer:
	$(PYTHON) scripts/run_infer.py --image "$(IMAGE)" --out "$(OUT_DIR)" --train-config configs/train.yaml --distance-config configs/distance.yaml

benchmark:
	$(PYTHON) scripts/run_benchmark.py --config configs/optimize.yaml --train-config configs/train.yaml --dataset configs/dataset.yaml --distance-config configs/distance.yaml

extra:
	$(PYTHON) scripts/run_extra_credit.py --config configs/extra_credit.yaml --distance-config configs/distance.yaml --train-config configs/train.yaml

test:
	$(PYTHON) -m pytest -v

lint:
	$(RUFF) check .

all: data train eval infer benchmark extra test lint
