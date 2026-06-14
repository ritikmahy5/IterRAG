# PARAG — Plan-Augmented Retrieval-Augmented Generation

A modular PyTorch-based RAG system that uses a **learned neural planner** to generate structured retrieval plans before retrieval, addressing the context fragmentation and coherence trade-offs in standard RAG pipelines.

## Overview

Standard RAG retrieves documents in a single shot before generation. This works for simple queries but fails on multi-hop reasoning tasks where the required information spans multiple documents and reasoning steps.

PARAG introduces an explicit **planning phase** before retrieval:

1. **Plan** — A lightweight T5-based neural planner decomposes the query into structured sub-queries with assigned retriever types and fusion weights
2. **Retrieve** — A hybrid retriever (dense FAISS + sparse BM25 with learned fusion) executes each plan step
3. **Aggregate** — All retrieved documents are flattened into a single continuous context window
4. **Synthesize** — Original query + full context → generator → answer

## Architecture

```
Query → [T5 Planner] → [(sub_q, ret_type, fusion_w), ...]
                         ↓
          [Hybrid Retriever] ← [Dense FAISS] + [Sparse BM25]
                         ↓    [FusionMLP] or [RRF]
          [Aggregated Context] — all docs in one window
                         ↓
          [Generator] → Final Answer
```

## Key Features

- **Learned neural planner** — T5-small trained on 90K plan traces; decomposes queries into retrieval steps
- **Hybrid retrieval** — Dense FAISS + sparse BM25 with learned FusionMLP (96.6% val acc)
- **Plan-Aggregated Context** — All retrieved docs flattened; no step-by-step fragmentation
- **Multi-dataset evaluated** — HotpotQA (2.1 hops) and 2WikiMultihopQA (2.4 hops, 12K dev)
- **Pluggable generators** — local HuggingFace seq2seq (flan-t5) **and decoder-only instruct LMs** (Qwen2.5, Llama-3.1, gemma-2, ... via chat templates), plus OpenAI / Anthropic / DeepSeek APIs

## Benchmarks

**Verified results** — single generator (Qwen2.5-7B-Instruct), N=200 dev queries,
re-run end-to-end *after* the retrieval/context fixes described below. Local model
on a V100-32GB, no API. Reproduce with `scripts/run_eval_local.py`.

| Dataset | Avg hops | Baseline EM | PARAG EM | Baseline F1 | PARAG F1 | F1 gain |
|---------|----------|-------------|----------|-------------|----------|---------|
| HotpotQA (distractor) | 2.1 | 0.360 | **0.405** | 0.439 | **0.515** | +17% |
| 2WikiMultihopQA | 2.4 | 0.250 | **0.325** | 0.293 | **0.380** | +30% |

PARAG beats the single-shot baseline on **both EM and F1 on both datasets**, and the
relative advantage **grows with reasoning depth** (larger gain on the deeper
2WikiMultihopQA). Qualitatively, the single-shot baseline returns "cannot answer"
on chains it can't decompose; PARAG's plan-aggregated context resolves them. The
cost is latency: PARAG runs ~2.5× the baseline wall time (planner + per-step retrieval).

> **Honesty note.** Earlier headline numbers (see `results/RESULTS.md` history) were
> measured before a fix to a retriever bug that dropped chunk `text`, so the LLM saw
> title-only context — those figures reflected parametric knowledge, not retrieval, and
> are superseded by the table above. The metric code was always correct: with a weak
> generator (flan-t5) answers collapse to single-token yes/no, making F1 numerically
> equal EM; a capable generator separates them (F1 > EM) as shown.

## Quick Start

```bash
git clone https://github.com/ritikmahy5/PARAG.git
cd PARAG
pip install -r requirements.txt

# Download HotpotQA (90K train, 7.4K dev)
python3 -c "from datasets import load_dataset; ..."

# Reproduce the verified benchmark: baseline vs PARAG, side by side.
# Args: N_QUERIES  GENERATOR  MAX_CTX_CHARS  PLANNER  [DATASET]  [DEV_PATH]
python3 scripts/run_eval_local.py 200 Qwen/Qwen2.5-7B-Instruct 4000 checkpoints/planner/final hotpotqa
python3 scripts/run_eval_local.py 200 Qwen/Qwen2.5-7B-Instruct 4000 checkpoints/planner/final 2wikimultihop

# Or call the pipelines directly (any HF model id works as the generator):
python3 -c "from src.pipeline.orchestrator import run_baseline; run_baseline(dataset_name='hotpotqa', generator_model='Qwen/Qwen2.5-7B-Instruct', max_context_chars=4000)"
python3 -c "from src.pipeline.orchestrator import run_parag; run_parag(dataset_name='hotpotqa', planner_path='checkpoints/planner/final', generator_model='Qwen/Qwen2.5-7B-Instruct', max_context_chars=4000)"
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
PARAG/
├── src/
│   ├── models/         planner, fusion, generator
│   ├── data/           dataset, hotpotqa, wiki_multihop, preprocessing
│   ├── retrieval/      dense (FAISS), sparse (BM25/TF-IDF), hybrid, indexing
│   ├── pipeline/       baseline, parag (fusion + step-by-step), orchestrator
│   ├── training/       planner_trainer, fusion_trainer, losses
│   └── evaluation/     metrics (EM, F1, recall@K, latency), reporter
├── configs/            Hydra config (7 yamls)
├── scripts/            download, index, train (cluster + local), eval, slurm
├── results/            RESULTS.md + all SLURM logs
├── experiments/        Notebook stubs
└── tests/              93 tests
```

## License

MIT
