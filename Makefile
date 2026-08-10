.PHONY: install install-serve constraints tune gil-probe workflow-lint observe observe-down chaos chaos-redis cache-sharing docker-build kind-up kind-deploy rolling-restart kind-down data indexes generate-plans train-planner train-fusion eval ablation erroranalysis figure serve loadtest concurrency-sweep test lint typecheck clean

# Eval knobs — override on the command line, e.g.
#   make eval N=500 DATASET=2wikimultihop
N        ?= 200
GEN      ?= Qwen/Qwen2.5-7B-Instruct
MAX_CTX  ?= 4000
PLANNER  ?= checkpoints/planner/final
DATASET  ?= hotpotqa

# Thread/worker tuning sweep knobs (make tune)
TUNE_WORKERS ?= 2,4,8,16
TUNE_N       ?= 100
TUNE_REPEATS ?= 2

# GIL vs core-saturation probe (make gil-probe)
GIL_PROCS   ?= 1,2,4
GIL_WORKERS ?= 2,4
GIL_PCORES  ?= 8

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
SERVE_GENERATOR       ?= mock
SERVE_PORT            ?= 8000
# What actually bounds the drain is uvicorn's own graceful-shutdown timeout, not
# anything in lifespan: uvicorn holds in-flight requests open *before* it runs
# lifespan shutdown. Wire the two together so SERVE_DRAIN_TIMEOUT_S means what it
# says. Requests still running when it expires come back as 503, not 500.
SERVE_DRAIN_TIMEOUT_S ?= 30
# Threads each worker may use. Left unset by default: the right value is
# host-dependent (roughly cores/workers) and hardcoding one laptop's answer would
# overfit — derive it with `make tune`. OMP_NUM_THREADS has to be exported before
# Python imports torch, which is why it is set here in the launcher rather than
# in the app.
SERVE_THREADS_PER_WORKER ?=
_THREAD_ENV = $(if $(SERVE_THREADS_PER_WORKER),\
  OMP_NUM_THREADS=$(SERVE_THREADS_PER_WORKER) \
  MKL_NUM_THREADS=$(SERVE_THREADS_PER_WORKER) \
  SERVE_THREADS_PER_WORKER=$(SERVE_THREADS_PER_WORKER),)
serve:
	SERVE_GENERATOR=$(SERVE_GENERATOR) SERVE_DRAIN_TIMEOUT_S=$(SERVE_DRAIN_TIMEOUT_S) \
	$(_THREAD_ENV) \
	python3 -m uvicorn src.serving.app:app --port $(SERVE_PORT) \
	  --timeout-graceful-shutdown $(SERVE_DRAIN_TIMEOUT_S)

# Find the throughput knee: worker cap x threads-per-worker. Boots and tears down
# its own servers. ~1-2 h at defaults; narrow with WORKERS=... N=...
tune:
	python3 -m scripts.tune_threads --workers $(TUNE_WORKERS) --n $(TUNE_N) --repeats $(TUNE_REPEATS)

# Load test a running server: make loadtest [HOST=... NREQ=...]
HOST ?= http://127.0.0.1:$(SERVE_PORT)
NREQ ?= 200
loadtest:
	python3 scripts/loadtest.py --host $(HOST) --n $(NREQ) --levels 1,4,16,64 --tag $(SERVE_GENERATOR)

# Confirmatory experiment: does server-side p50 scale with the worker cap while
# throughput stays flat? Boots and tears down its own servers; no running server
# needed. ~20 min.
gil-probe:
	python3 -m scripts.gil_probe --processes $(GIL_PROCS) --workers $(GIL_WORKERS) --p-cores $(GIL_PCORES)

concurrency-sweep:
	python3 scripts/concurrency_sweep.py

# --- Observability -------------------------------------------------------
# app + prometheus + grafana, dashboard auto-provisioned.
#   make observe   -> http://localhost:3000 (anonymous viewer) and :9090
observe:
	docker compose up -d --build
	@echo "grafana  http://localhost:3000/d/iterrag-serving"
	@echo "prom     http://localhost:9090"
	@echo "app      http://localhost:8000"

observe-down:
	docker compose down -v

# Kill redis mid-load and prove zero requests fail, the circuit opens, and it
# recovers. Needs a running server pointed at a redis container.
# Hung generator + burst recovery. Boots its own servers; no redis needed.
chaos:
	python3 -m scripts.chaos_serving

# Second-process cache hit rate, local vs shared. Boots its own servers.
cache-sharing:
	python3 -m scripts.cache_sharing_probe

CHAOS_REDIS_CONTAINER ?= iterrag-redis
chaos-redis:
	python3 -m scripts.chaos_redis --host http://127.0.0.1:8000 --container $(CHAOS_REDIS_CONTAINER)

# --- Deployment -----------------------------------------------------------
IMAGE ?= iterrag-serve:dev
KIND_CLUSTER ?= iterrag

docker-build:
	docker build -t $(IMAGE) .
	@echo "image size: $$(docker image inspect $(IMAGE) --format '{{.Size}}' | awk '{printf "%.0f MB", $$1/1048576}')"

kind-up:
	kind create cluster --name $(KIND_CLUSTER) --config deploy/k8s/kind-cluster.yaml || true
	kind load docker-image $(IMAGE) --name $(KIND_CLUSTER)

kind-deploy:
	kubectl apply -k deploy/k8s
	kubectl rollout status deploy/iterrag-serve --timeout=15m

# Zero client-visible 5xx during a rolling restart. Exercises the preStop hook,
# uvicorn's graceful-shutdown deadline, and the CancelledError->503 conversion.
# Drives load through the NodePort (kind maps 30800 -> localhost:8000), NOT
# port-forward: that binds a single pod and its tunnel dies when the pod
# terminates, faking exactly the failure this test looks for.
rolling-restart:
	python3 -m scripts.rolling_restart_test --host http://127.0.0.1:8000

kind-down:
	kind delete cluster --name $(KIND_CLUSTER)

test:
	pytest tests/ -v --cov=src

# Validate the CI workflow locally. A block-scalar indentation slip in
# .github/workflows/ci.yml fails the whole run in 0s with only "workflow file
# issue" as the diagnosis, which is a slow way to learn about a typo.
workflow-lint:
	@python3 -c "import yaml,sys; \
	  d=yaml.safe_load(open('.github/workflows/ci.yml')); \
	  print('workflow OK — jobs:', list(d['jobs']))"

lint:
	ruff check src/ tests/ scripts/

# Non-strict, scoped to src/serving/ (paths and settings live in pyproject.toml).
typecheck:
	mypy

clean:
	rm -rf indexes/ logs/ outputs/ wandb/ __pycache__ */__pycache__ **/__pycache__
