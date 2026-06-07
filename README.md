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
- **Multi-scale generators** — flan-t5-small (77M), flan-t5-base (250M), deepseek-chat (GPT-4-class)

## Benchmarks

10 runs across 3 datasets, 3 generator scales. Full history in `results/RESULTS.md`.

| Run | Generator | Dataset | Baseline EM | PARAG EM | Baseline F1 | PARAG F1 |
|-----|-----------|---------|-------------|----------|-------------|----------|
| 9 ★ | DeepSeek (tuned) | HotpotQA | 0.2000 | **0.3667** | 0.2357 | **0.5781** |
| 8 ★ | DeepSeek | 2WikiMultihopQA | 0.0000 | **0.1000** | 0.0048 | **0.1525** |
| 5 ★ | flan-t5-base | HotpotQA | 0.1500 | **0.1900** | 0.1897 | **0.2713** |
| 1 | flan-t5-small | HotpotQA (synth) | 0.0000 | 0.0000 | 0.0000 | **0.1623** |

PARAG F1 beats baseline in **all 10 runs.** Advantage grows with reasoning depth —
largest on 2WikiMultihopQA (31.8x F1) where baseline gets near-zero.

## Quick Start

```bash
git clone https://github.com/ritikmahy5/PARAG.git
cd PARAG
pip install -r requirements.txt

# Download HotpotQA (90K train, 7.4K dev)
python3 -c "from datasets import load_dataset; ..."

# Run baseline (single-shot RAG)
python3 -c "from src.pipeline.orchestrator import run_baseline; run_baseline(dataset_name='hotpotqa', generator_model='google/flan-t5-base')"

# Run PARAG (plan → retrieve → aggregate → generate)
python3 -c "from src.pipeline.orchestrator import run_parag; run_parag(dataset_name='hotpotqa', planner_path='checkpoints/planner/epoch_1', generator_model='google/flan-t5-base')"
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
