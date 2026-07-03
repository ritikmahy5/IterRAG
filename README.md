# IterRAG — Iterative Retrieval-Augmented Generation for Multi-Hop QA

A modular PyTorch RAG system for multi-hop question answering built around **iterative
retrieve-reason**: it interleaves retrieval with reasoning so that a generated reasoning step
names the *bridge entity* and pulls in the next-hop document — the document a one-shot query
can't reach because it isn't similar to the question.

> **On the name.** This project began as **PARAG** ("Plan-Augmented RAG"), built around a
> learned T5 planner and a learned fusion MLP. Controlled ablations (see `results/RESULTS.md`)
> showed **neither earns its complexity**: simple RRF beats the learned fusion, and the trained
> planner matches an untrained single-step fallback. The measured gains come from **iteration,
> multi-query retrieval, and context aggregation** — so it was renamed **IterRAG** to match the
> evidence. The planner/fusion remain in the codebase as opt-in, tested-and-dropped components.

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

### Where this stands vs the zero-shot frontier (honest, like-for-like)

HotpotQA answer F1, **open-domain setting** (retrieve from full Wikipedia, 5.2M passages —
built in this project: BeIR/hotpotqa, bge-large dense index, 32B reader, N=300):

| System | Reader | HotpotQA F1 | Doc recall |
|--------|--------|-------------|------------|
| PRISM | GPT-4o | 66.96 | — |
| IRCoT | GPT-3 (175B) | 60.7 | — |
| **IterRAG + IRCoT (iterative)** | **Qwen2.5-32B** | **56.8** | **0.808** |
| IterRAG (parallel sub-queries) | Qwen2.5-32B | 52.7 | 0.705 |
| Baseline (single-shot) | Qwen2.5-32B | 47.0 | 0.705 |

**We did not beat the zero-shot frontier — but we found the bottleneck, fixed it, and closed
most of the gap.** One-shot retrieval is **recall-capped at 0.705**: it misses the *second-hop*
bridge document (not similar to the question). Adding **IRCoT-style iterative retrieve-reason**
(generate a reasoning sentence → retrieve *with it* so the bridge entity pulls in the next-hop
doc) lifts **recall 0.705 → 0.808** and **F1 52.7 → 56.8**, shrinking the gap to IRCoT from ~8
to **~4 F1**. The residual gap is now **reader scale** (32B vs GPT-3-175B / GPT-4o), not
retrieval. Net: competitive open-domain zero-shot multi-hop RAG (IRCoT/DSP tier) with a 32B
open reader — not SOTA, but an honest, mechanism-validated result. The *distractor* numbers
above (F1 0.73) are an easier setting (gold handed to the reader), not a frontier comparison.

> **Settings used below.** The ablations, error analysis, and second-generator study were run
> in a **harder open-corpus setting** (every question's paragraphs pooled into one index,
> recall ~0.6–0.7, 7B reader), so their absolute F1 is lower. Component conclusions
> (RRF > learned fusion, trained ≈ untrained planner) hold across settings.

### What actually drives the gain (ablations, open-corpus setting, N=500, Qwen-7B, F1)

| Config | HotpotQA F1 | 2Wiki F1 |
|--------|-------------|----------|
| baseline (single-shot) | 0.435 | 0.271 |
| IterRAG, trained planner + learned fusion | 0.506 | 0.378 |
| **IterRAG, trained planner + RRF** | **0.543** | **0.389** |
| IterRAG, trained planner + dense-only | 0.517 | 0.386 |
| IterRAG, **untrained** planner + learned fusion | 0.506 | 0.378 |

Two findings that **revise the original design claims**:

1. **The learned FusionMLP does not help** — simple RRF beats it on both datasets and even
   gives higher Recall@5 (0.738 vs 0.708). The "96.6% val-accuracy" figure was relevance-pair
   accuracy that did not transfer to downstream answer quality.
2. **The trained 90K-trace planner provides no measurable benefit** over the untrained
   t5-small single-step fallback (identical F1). The gain comes from multi-query retrieval +
   context aggregation — **not** learned decomposition or learned fusion.

### The benefit is generator- and depth-conditional (second generator: Llama-3.1-8B, N=200)

| Dataset | Baseline F1 | IterRAG F1 | Verdict |
|---------|-------------|----------|---------|
| HotpotQA | **0.496** | 0.463 | IterRAG slightly **worse** |
| 2WikiMultihopQA | 0.244 | **0.274** | IterRAG **better** |

With a stronger single-shot reader (Llama-8B baseline F1 0.496 on HotpotQA), IterRAG's extra
retrieval adds noise and slightly hurts on the shallower task — but **still wins on the deeper
2Wiki**. The robust takeaway across both generators: **IterRAG helps most as reasoning depth
grows; on shallow tasks with a strong reader the benefit can vanish or flip.**

> **Honesty note.** Earlier headline numbers (see `results/RESULTS.md` history) were measured
> before a fix to a retriever bug that dropped chunk `text`, so the LLM saw title-only context —
> those figures reflected parametric knowledge, not retrieval, and are superseded by the tables
> above. The metric code was always correct: with a weak generator (flan-t5) answers collapse to
> single-token yes/no, making F1 numerically equal EM; a capable generator separates them.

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

IterRAG also ships an **online serving layer** (`src/serving/`) that turns the offline
research pipeline into an API with real latency/throughput under concurrency — the same
`answer_one` code path the eval uses (parity-tested), behind warm singletons, a threadpool
+ semaphore, a two-tier cache, and per-stage p50/p95/p99 metrics.

```bash
make serve                       # FastAPI on :8000 (SERVE_GENERATOR=mock by default)
make loadtest                    # asyncio load test: throughput + p50/p95/p99, cold vs warm
# real model end-to-end:  make serve SERVE_GENERATOR=google/flan-t5-base
```

`POST /query {question}` → `{answer, sources, latency_ms:{planning,retrieval,reasoning,
synthesis,total}, cache_hit}`; plus `/healthz`, `/metrics`, `/questions`.

**Measured findings** (full detail + plots in [results/SERVING.md](results/SERVING.md)):

- **Concurrency is core-bound locally, not GIL-bound.** Under load (mock generator, CPU),
  cold-cache throughput stays flat (~1 req/s) as concurrency rises 1→64 and latency grows
  linearly — one torch/FAISS inference already saturates all cores, so extra requests
  *queue* rather than parallelize. Confirmed by raising the concurrency cap 16→64 (no
  change). The **cache is the only local scaling lever** (warm hits: sub-ms, thousands/s).
- **Batching is a GPU phenomenon.** A generator microbenchmark (Qwen2.5-7B, H200) shows
  batched `generate` reaching a **~2.3× throughput plateau** by batch 16 — *flat on CPU*.
  The gain is bought with latency (per-batch 65→901 ms); batch 8 is the knee (2.1× @ 249 ms).
- Every claim carries variance / a confirmatory check, and where a setting shows no gain,
  the doc says so — the microbenchmark is kept explicitly distinct from end-to-end served
  latency.

## License

MIT
