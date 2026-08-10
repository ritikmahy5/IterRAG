# IterRAG — Iterative Retrieval-Augmented Generation for Multi-Hop QA

A modular PyTorch RAG system for multi-hop question answering built around **iterative
retrieve-reason**: it interleaves retrieval with reasoning so that a generated reasoning step
names the *bridge entity* and pulls in the next-hop document — the document a one-shot query
can't reach because it isn't similar to the question.

## Overview

Standard RAG retrieves in a single shot, which fails on multi-hop questions whose evidence
spans several documents — especially the *second hop*, whose document isn't lexically or
semantically close to the question. IterRAG addresses this in three validated moves:

1. **Retrieve** — hybrid dense (FAISS) + sparse (BM25/TF-IDF), fused with **RRF**.
2. **Reason → re-retrieve (iterate)** — generate one reasoning sentence from the question +
   context so far, then retrieve again *using that sentence*; the bridge entity it names
   surfaces the next-hop document. Repeat to a step budget (IRCoT-style).
3. **Aggregate → synthesize** — flatten all retrieved evidence into one window; original
   question + full context → generator → answer.

## Architecture

```
Question ─► [Hybrid Retriever: Dense FAISS + Sparse, RRF] ─► docs
   ▲                                                          │
   │                                              [Reader: reasoning step]
   │                                                          │
   └──────── re-retrieve with reasoning sentence ◄────────────┘   (×N, IRCoT-style)
                              ↓
              [Aggregated Context] ─► [Generator] ─► Answer
```

## Key Features

- **Iterative retrieve-reason** — interleaves retrieval with one-sentence reasoning to reach the second-hop document (recall 0.71 → 0.81 open-domain). *This is the component that drives the gains* (see ablations).
- **Multi-query retrieval + context aggregation** — issues several retrieval queries and flattens all evidence into one window instead of a single-shot lookup.
- **Hybrid retrieval** — Dense FAISS + sparse BM25/TF-IDF, fused by RRF (default) or a learned FusionMLP. Ablations below show **RRF beats the learned MLP** downstream.
- **Pluggable generators** — local HuggingFace seq2seq (flan-t5) **and decoder-only instruct LMs** (Qwen2.5, Llama-3.1, gemma-2, ... via chat templates), plus OpenAI / Anthropic / DeepSeek APIs.
- **Multi-dataset, statistically-tested** — HotpotQA (2.1 hops) and 2WikiMultihopQA (2.4 hops), with bootstrap 95% CIs and component ablations.

## Benchmarks

![IterRAG F1 reader scaling and IterRAG-vs-baseline with 95% CIs](results/figures/iterrag_results.png)

**Verified results** — distractor protocol (retrieval over each question's own provided
paragraphs), Qwen2.5 reader scaled 7B→32B, bootstrap 95% CIs, local models on cluster
H200/V100, no API. Reproduce: `make eval` / `scripts/run_distractor.py`.

| Dataset | Reader | Retrieval | Baseline F1 | **IterRAG F1** |
|---------|--------|-----------|-------------|--------------|
| HotpotQA | 7B | top-5 | 0.480 | 0.590 |
| HotpotQA | 32B | top-5 | 0.555 | 0.611 |
| HotpotQA | 32B | read-all | 0.712 | **0.732** |
| 2WikiMultihopQA | 32B | top-5 | 0.447 | 0.542 |
| 2WikiMultihopQA | 32B | read-all | 0.584 | **0.658** |

Two clean findings: **reader scale is the dominant lever** (biggest on the harder 2Wiki,
+0.095 F1 at 7B→32B), and **IterRAG's advantage is largest when retrieval is imperfect**
(top-5: +0.06–0.11 F1) — it shrinks once all gold is fed, except on 2Wiki where reranking
still adds +0.074 by fighting lost-in-the-middle on long multi-hop context.

### Open-domain comparison with published zero-shot systems

HotpotQA answer F1, **open-domain setting** (retrieval over full Wikipedia, 5.2M passages —
BeIR/hotpotqa, bge-large dense index, 32B reader, N=300):

| System | Reader | HotpotQA F1 | Doc recall |
|--------|--------|-------------|------------|
| PRISM | GPT-4o | 66.96 | — |
| DSP | GPT-3.5 | 62.9 | — |
| IRCoT | GPT-3 (175B) | 60.7 | — |
| **IterRAG + iterative retrieve-reason** | **Qwen2.5-32B** | **56.8** | **0.808** |
| IterRAG (parallel sub-queries) | Qwen2.5-32B | 52.7 | 0.705 |
| Baseline (single-shot) | Qwen2.5-32B | 47.0 | 0.705 |

Iterative retrieve-reason (generate a reasoning sentence → retrieve *with it* so the bridge
entity pulls in the next-hop document) lifts **document recall 0.705 → 0.808** and **F1 52.7 →
56.8** by recovering the second-hop document that one-shot retrieval misses. With a 32B open
reader, IterRAG reaches **F1 56.8** — in the range of the GPT-3-class IRCoT (60.7) and DSP
(62.9); PRISM (GPT-4o) leads at 67.0. The remaining gap tracks reader scale. The distractor
numbers above use an easier setting (gold paragraphs provided) and are not directly comparable
to these open-domain figures.

> The ablations and second-generator study below use a harder open-corpus setting (pooled
> paragraphs, recall ~0.6–0.7, 7B reader), so their absolute F1 is lower; the component
> conclusions (RRF > learned fusion, trained ≈ untrained planner) hold across settings.

### What actually drives the gain (ablations, open-corpus setting, N=500, Qwen-7B, F1)

| Config | HotpotQA F1 | 2Wiki F1 |
|--------|-------------|----------|
| baseline (single-shot) | 0.435 | 0.271 |
| IterRAG, trained planner + learned fusion | 0.506 | 0.378 |
| **IterRAG, trained planner + RRF** | **0.543** | **0.389** |
| IterRAG, trained planner + dense-only | 0.517 | 0.386 |
| IterRAG, **untrained** planner + learned fusion | 0.506 | 0.378 |

Two findings from the ablation:

1. **RRF fusion outperforms the learned FusionMLP** on both datasets, with higher Recall@5
   (0.738 vs 0.708) — so RRF is the default.
2. **The trained planner matches an untrained single-step fallback** (identical F1); the gain
   comes from multi-query retrieval + context aggregation rather than learned decomposition.

### The benefit is generator- and depth-conditional (second generator: Llama-3.1-8B, N=200)

| Dataset | Baseline F1 | IterRAG F1 | Verdict |
|---------|-------------|----------|---------|
| HotpotQA | **0.496** | 0.463 | IterRAG slightly **worse** |
| 2WikiMultihopQA | 0.244 | **0.274** | IterRAG **better** |

With a stronger single-shot reader (Llama-8B baseline F1 0.496 on HotpotQA), IterRAG's extra
retrieval adds noise and slightly hurts on the shallower task — but **still wins on the deeper
2Wiki**. Takeaway across both generators: **IterRAG helps most as reasoning depth grows; on
shallow tasks with a strong reader the benefit narrows.**

## Quick Start

```bash
git clone https://github.com/ritikmahy5/IterRAG.git
cd IterRAG
pip install -r requirements.txt

# Download HotpotQA (90K train, 7.4K dev) into data/
make data            # or: python3 scripts/download_data_hf.py

# Reproduce the verified benchmark: baseline vs IterRAG, side by side.
# Args: N_QUERIES  GENERATOR  MAX_CTX_CHARS  PLANNER  [DATASET]  [DEV_PATH]
python3 scripts/run_eval_local.py 200 Qwen/Qwen2.5-7B-Instruct 4000 checkpoints/planner/final hotpotqa
python3 scripts/run_eval_local.py 200 Qwen/Qwen2.5-7B-Instruct 4000 checkpoints/planner/final 2wikimultihop

# Or call the pipelines directly (any HF model id works as the generator):
python3 -c "from src.pipeline.orchestrator import run_baseline; run_baseline(dataset_name='hotpotqa', generator_model='Qwen/Qwen2.5-7B-Instruct', max_context_chars=4000)"
python3 -c "from src.pipeline.orchestrator import run_iterrag; run_iterrag(dataset_name='hotpotqa', planner_path='checkpoints/planner/final', generator_model='Qwen/Qwen2.5-7B-Instruct', max_context_chars=4000)"
```

On the Northeastern HPC cluster, submit as a batch job (auto-selects a free GPU):

```bash
sbatch --gres=gpu:v100-sxm2:1 scripts/eval_qwen_h200.sh 200 Qwen/Qwen2.5-7B-Instruct 4000 checkpoints/planner_h200/best hotpotqa
```

### Training (Cluster — H200 GPU)

```bash
sbatch scripts/slurm_train.sh     # 90K plans, 3 epochs, 5.3 min
make generate-plans                # Rule-based plan traces
bash scripts/run_train_cluster.sh  # Direct GPU node
```

## Project Structure

```
IterRAG/
├── src/
│   ├── models/         planner, fusion, generator
│   ├── data/           dataset, hotpotqa, wiki_multihop, preprocessing
│   ├── retrieval/      dense (FAISS), sparse (BM25/TF-IDF), hybrid, indexing
│   ├── pipeline/       baseline, iterrag (fusion + step-by-step), orchestrator
│   ├── training/       planner_trainer, fusion_trainer, losses
│   └── evaluation/     metrics (EM, F1, recall@K, latency), reporter
├── configs/            Hydra config (7 yamls)
├── scripts/            eval (run_eval_local), ablation, error_analysis, plot_results, train, slurm
├── results/            RESULTS.md, figures/, verified_runs/ (raw result JSONs), SLURM logs
├── experiments/        Notebook stubs
└── tests/              98 tests
```

## Reproduce

```bash
make figure          # regenerate the results plot from results/verified_runs/ (no GPU)
make eval            # baseline vs IterRAG, HotpotQA, Qwen2.5-7B  (GPU recommended)
make ablation        # planner x fusion sweep with bootstrap 95% CIs
make erroranalysis   # per-example win/loss by question type and hop count
make test            # test suite (offline + serving)

# Override any knob: make eval N=500 DATASET=2wikimultihop GEN=meta-llama/Llama-3.1-8B-Instruct
```

> **Model access.** The headline generator **Qwen2.5-7B-Instruct is ungated** — the main
> results reproduce with no Hugging Face token. The secondary `Llama-3.1-8B-Instruct` run is
> **gated**: accept its license and `huggingface-cli login` (or set `HF_TOKEN`) before that one.
> No token is committed to this repo.

## Serving

[![CI](https://github.com/ritikmahy5/IterRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/ritikmahy5/IterRAG/actions/workflows/ci.yml)

IterRAG ships an **online serving layer** (`src/serving/`) — the same parity-tested
`answer_one` path the eval uses, behind warm singletons, a threadpool + semaphore, a
query/sub-query cache, structured logging, Prometheus metrics, a container and k8s
manifests.

```bash
make observe    # app + prometheus + grafana → localhost:3000 (dashboard provisioned)
make serve      # FastAPI on :8000 (SERVE_GENERATOR=mock, no GPU needed)
make loadtest   # throughput + p50/p95/p99, cold vs warm
```

`POST /query` → `{answer, sources, latency_ms{planning,retrieval,reasoning,synthesis,
total}, cache_hit}`; plus `/livez`, `/readyz`, `/metrics` (Prometheus), `/stats` (JSON).

![Grafana dashboard under load](results/serving/figures/grafana_dashboard_under_load.png)

**Measured findings** — full detail in [results/SERVING.md](results/SERVING.md),
deployment rationale in [deploy/README.md](deploy/README.md):

- **The bottleneck is the GIL, not cores.** Redistributing a fixed 8 worker threads across
  *processes* takes throughput 0.96 → 3.43 req/s (**3.6×**), and the same unit of CPU buys
  **~1.7×** more — which plain serialization cannot produce. Peak CPU never exceeds ~37% of the
  machine. So the deployment scales by processes/replicas, and the HPA runs on queue depth
  rather than CPU, which would never trip a threshold.
  <br>*(This corrects an earlier claim in this README that concurrency was core-bound —
  see [#4](https://github.com/ritikmahy5/IterRAG/issues/4). Scoped to the mock generator,
  which isolates serving overhead.)*
- **Zero client-visible failures during a rolling restart.** 400/400 OK under load on kind:
  no 5xx, no connection errors. In-flight requests are held for the rollout rather than
  dropped — at the cost of paying its full duration in tail latency.
- **Container is 562 MB**, down from 3143 MB by excluding a CUDA stack a CPU-only image
  cannot use; starts with **no network at all** in ~16s.
- **Batching scales throughput on GPU.** A generator microbenchmark (Qwen2.5-7B, H200) shows
  batched `generate` reaching a **~2.3× throughput plateau** by batch 16 (flat on CPU). The
  gain trades against latency (per-batch 65→901 ms); batch 8 is the knee (2.1× @ 249 ms).

Known gaps, tracked rather than hidden: warm-cache *throughput* figures are withdrawn as
unmeasurable ([#3](https://github.com/ritikmahy5/IterRAG/issues/3)); admission control is
designed and deferred — the GIL finding gave "out of capacity" a cheaper answer than
shedding.

## License

MIT
