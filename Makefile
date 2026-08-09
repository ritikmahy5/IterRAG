.PHONY: install install-serve constraints data indexes generate-plans train-planner train-fusion eval ablation erroranalysis figure serve loadtest concurrency-sweep test lint typecheck clean

# Eval knobs — override on the command line, e.g.
#   make eval N=500 DATASET=2wikimultihop
N        ?= 200
GEN      ?= Qwen/Qwen2.5-7B-Instruct
MAX_CTX  ?= 4000
PLANNER  ?= checkpoints/planner/final
DATASET  ?= hotpotqa

install:
	pip install -r requirements.txt

# Serving path only (no research deps), pinned to the committed closure.
install-serve:
	pip install -e ".[serve,dev]" -c constraints.txt

# Regenerate constraints.txt from a clean venv. See the header of that file for
# the platform caveat.
constraints:
	rm -rf .venv-constraints
	python3 -m venv .venv-constraints
	.venv-constraints/bin/pip install --quiet --upgrade pip setuptools wheel
	.venv-constraints/bin/pip install -e ".[serve]"
	.venv-constraints/bin/pip freeze --exclude-editable > constraints.body
	grep '^#' constraints.txt > constraints.head
	cat constraints.head constraints.body > constraints.txt
	rm -f constraints.head constraints.body
	rm -rf .venv-constraints

data:
	bash scripts/download_data.sh

indexes:
	bash scripts/build_indexes.sh

generate-plans:
	python -c "from scripts.generate_plan_data import create_rule_based_plans; create_rule_based_plans('data/hotpotqa/hotpot_train_v1.1.json', 'data/plans/hotpotqa_train_plans.json')"

train-planner:
	python -m src.training

train-fusion:
	python -m src.training.fusion_trainer model=fusion_mlp data=hotpotqa

# Baseline vs IterRAG side by side (GPU recommended for 7B-class generators).
eval:
	python3 scripts/run_eval_local.py $(N) $(GEN) $(MAX_CTX) $(PLANNER) $(DATASET)

# Component ablation (planner x fusion) with bootstrap 95% CIs.
ablation:
	python3 scripts/run_ablation.py $(N) $(GEN) $(MAX_CTX) $(PLANNER) $(DATASET)

# Per-example win/loss breakdown by question type and hop count.
erroranalysis:
	python3 scripts/error_analysis.py $(N) $(GEN) $(MAX_CTX) $(PLANNER) $(DATASET)

# Regenerate the README results figure from results/verified_runs/ (no GPU).
figure:
	python3 scripts/plot_results.py

# --- Serving --------------------------------------------------------------
# Online serving API. Override the model with SERVE_GENERATOR (default: mock,
# which isolates serving overhead; use e.g. google/flan-t5-base for end-to-end).
SERVE_GENERATOR ?= mock
SERVE_PORT      ?= 8000
serve:
	SERVE_GENERATOR=$(SERVE_GENERATOR) python3 -m uvicorn src.serving.app:app --port $(SERVE_PORT)

# Load test a running server: make loadtest [HOST=... NREQ=...]
HOST ?= http://127.0.0.1:$(SERVE_PORT)
NREQ ?= 200
loadtest:
	python3 scripts/loadtest.py --host $(HOST) --n $(NREQ) --levels 1,4,16,64 --tag $(SERVE_GENERATOR)

# Confirmatory experiment: does server-side p50 scale with the worker cap while
# throughput stays flat? Boots and tears down its own servers; no running server
# needed. ~20 min.
concurrency-sweep:
	python3 scripts/concurrency_sweep.py

test:
	pytest tests/ -v --cov=src

lint:
	ruff check src/ tests/

# Non-strict, scoped to src/serving/ (paths and settings live in pyproject.toml).
typecheck:
	mypy

clean:
	rm -rf indexes/ logs/ outputs/ wandb/ __pycache__ */__pycache__ **/__pycache__
