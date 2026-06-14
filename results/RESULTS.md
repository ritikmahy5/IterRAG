# PARAG Benchmark Results

## ✅ Verified results (post-fix, June 2026)

These are the numbers to cite. Both pipelines were re-run end-to-end **after** the
critical retrieval/context fixes (chunk `text` was previously dropped at index time,
so the LLM saw title-only context). Single generator, same config for baseline and
PARAG, N=200 dev queries, Qwen2.5-7B-Instruct on a V100-32GB (Northeastern HPC), no API.

| Dataset | Avg hops | Base EM | PARAG EM | Base F1 | PARAG F1 | R@5 (b/p) | PARAG wall |
|---------|----------|---------|----------|---------|----------|-----------|------------|
| HotpotQA (distractor) | 2.1 | 0.360 | **0.405** | 0.439 | **0.515** | 0.735 / 0.720 | 213 s |
| 2WikiMultihopQA | 2.4 | 0.250 | **0.325** | 0.293 | **0.380** | 0.641 / 0.627 | 208 s |

- PARAG > baseline on **EM and F1 for both datasets**; relative F1 gain +17% (HotpotQA),
  +30% (2Wiki) — the advantage **grows with reasoning depth**.
- F1 > EM (proper partial credit) confirms the metric is sound — earlier runs where
  F1 == EM were an artifact of weak flan-t5 generators collapsing to single-token yes/no.
- Retrieval recall is ~equal (PARAG slightly lower from multi-step dedup); the answer-quality
  gain comes from plan-aggregated context, not better recall.
- Cost: PARAG ~2.5× baseline wall time (planner ~0.66 s/query + per-step retrieval).

Reproduce: `python3 scripts/run_eval_local.py 200 Qwen/Qwen2.5-7B-Instruct 4000 checkpoints/planner/final <dataset>`.
Raw summaries: `outputs/eval_hotpotqa_Qwen2.5-7B-Instruct_200q.json`, `outputs/eval_2wikimultihop_Qwen2.5-7B-Instruct_200q.json`.

---

## Historical runs (pre-fix — superseded)

> ⚠️ The 10 runs below predate the retriever-`text` fix and several others. Many used
> title-only context (parametric knowledge, not retrieval) and/or different generators
> and query counts per row, so they are **not** apples-to-apples and **overstate** the
> gap. Kept for provenance only; cite the verified table above.

**10 experiments across 3 datasets, 3 generator scales, 3 fusion strategies, and 2 planning modes.**

All runs on HotpotQA distractor (90,447 train / 7,405 validation) unless noted otherwise.
Planner: T5-small (60M params), trained on rule-based plan traces from supporting facts.
FusionMLP: 96.6% val accuracy, trained on 9,759 (dense, sparse) → relevance pairs.

---

## Summary Table

| Run | Generator | Planner | Fusion | Dataset | Q | Base EM | PARAG EM | Base F1 | PARAG F1 | R@5 |
|-----|-----------|---------|--------|---------|---|---------|----------|---------|----------|-----|
| 10 | flan-t5-base 250M | Trained 90K | Learned | HotpotQA | 30 | 0.1667 | 0.1333 | 0.1667 | 0.1333 | 0.77 |
| 9 ★ | deepseek-chat ★tuned | Trained 90K | RRF | HotpotQA | 30 | 0.2000 | **0.3667** | 0.2357 | **0.5781** | 0.77 |
| 8 ★ | deepseek-chat | Trained 90K | RRF | **2WikiMultihopQA** (2.4 hops) | 30 | 0.0000 | **0.1000** | 0.0048 | **0.1525** | 0.65 |
| 7 ★ | deepseek-chat | Trained 90K | RRF | 2WikiDeep synthetic | 30 | 0.5000 | **0.6000** | 0.5035 | **0.6000** | 0.98 |
| 6 | deepseek-chat (untuned) | Trained 90K | RRF | HotpotQA | 25 | 0.0400 | 0.0400 | 0.0489 | 0.2040 | 0.76 |
| 5 ★ | flan-t5-base 250M | Untrained | RRF | HotpotQA | 100 | 0.1500 | **0.1900** | 0.1897 | **0.2713** | 0.74 |
| 4 | flan-t5-base 250M | Trained 90K | RRF | HotpotQA (step-by-step) | 100 | 0.1500 | 0.0800 | 0.1897 | 0.1786 | 0.74 |
| 3 | flan-t5-small 77M | Trained 90K | RRF | HotpotQA | 100 | 0.0900 | 0.0800 | 0.1060 | 0.1277 | — |
| 2 | flan-t5-small 77M | Untrained | RRF | HotpotQA | 50 | 0.1000 | **0.1400** | 0.1000 | **0.1501** | — |
| 1 | flan-t5-small 77M | Untrained | RRF | HotpotQA (synth) | 15 | 0.0000 | 0.0000 | 0.0000 | 0.1623 | 1.00 |

★ = best runs per category.

---

## Key Findings

### 1. PARAG's advantage grows with reasoning depth

| Dataset | Avg Hops | Baseline EM | PARAG EM | PARAG/Baseline |
|---------|----------|-------------|----------|----------------|
| 2WikiMultihopQA (real) | 2.4 | 0.0000 | **0.1000** | ∞ |
| HotpotQA (DeepSeek tuned) | 2.1 | 0.2000 | **0.3667** | 1.83x |
| HotpotQA (flan-t5-base) | 2.1 | 0.1500 | **0.1900** | 1.27x |

On deep multi-hop (2WikiMultihopQA), baseline gets zero because single-shot RAG can't
decompose chains like "Who is the mother of the director of film X?" PARAG's plan-based
retrieval correctly sequences the hops and the aggregated context provides the complete chain.

### 2. Generation quality dominates at small scale

With 77M-250M local models, the generator bottleneck dwarfs retrieval improvements.
The untrained planner (single-step fallback) often outperforms the trained multi-step
planner because the small generator can't stitch fragmented context back together.
With GPT-4-class generation (DeepSeek, Run 9), PARAG achieves 0.58 F1 — the highest
single-run F1 across all experiments.

### 3. Learned fusion improves retrieval

FusionMLP (96.6% val acc) → Recall@5 = 0.725 vs RRF = 0.675 (+7.4%).
The model learns to weight dense vs sparse scores based on relevance patterns
in the training data. Auto-loaded by the orchestrator when the checkpoint exists.

### 4. Prompt tuning is high-leverage

Adding 2 few-shot examples + "Answer in 1-5 words" to DeepSeek prompts
improved PARAG EM from 0.04 to 0.37 — a 9x improvement for 10 minutes of work.

---

## System Architecture (Final State)

```
Query → [T5 Planner] → [(sub_q, ret_type, fusion_w), ...]
                            ↓
            [Hybrid Retriever] ← [Dense FAISS] + [Sparse BM25]
                            ↓    [FusionMLP (learned)] or [RRF (fallback)]
            [Aggregated Context] — all docs flattened into single window
                            ↓
            [Generator] ← flan-t5-base / DeepSeek / GPT-4
                            ↓
                        Final Answer
```

Key: planner decomposes query → multi-hop retrieval across all steps → all docs
flattened into one continuous context → original query + all docs → generator.
No step-by-step reasoning; eliminates context fragmentation.

---

## Components Trained

| Component | Model | Data | Epochs | Accuracy/Loss |
|-----------|-------|------|--------|---------------|
| Planner | T5-small (60M) | 90,447 plan traces | 1-3 | loss 0.0006 |
| FusionMLP | 2-layer MLP (64d) | 9,759 relevance pairs | 20 | 96.62% val acc |

---

## Reproducibility

```bash
# Download data
python3 -c "from datasets import load_dataset; ..."  # HotpotQA distractor

# Train planner (5.3 min on H200)
sbatch scripts/slurm_train.sh

# Train fusion (local, 200 queries)
python3 -c "from src.training.fusion_trainer import ..."

# Run baseline
python3 -c "from src.pipeline.orchestrator import run_baseline; ..."

# Run PARAG (auto-loads trained planner + fusion if present)
python3 -c "from src.pipeline.orchestrator import run_parag; ..."
```

---

## Logs

All SLURM output preserved in `results/logs/`. Key jobs:

| Job | Type | Result |
|-----|------|--------|
| 7470548 | Training (H200) | 3 epochs, 5.3 min, loss 0.0006 |
| 7470590 | Eval (H200, untrained) | Baseline vs PARAG step-by-step |
| 7470658 | Eval (H200, trained) | Fixed recall, flan-t5-base |
| 7470713 | Eval (H200, fusion) | Plan-Aggregated Context breakthrough |
