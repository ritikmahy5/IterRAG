# IterRAG Benchmark Results

## ✅ Verified results (post-fix, June 2026)

These are the numbers to cite. Everything below was re-run end-to-end **after** the
critical retrieval/context fixes (chunk `text` was previously dropped at index time, so
the LLM saw title-only context). Identical config for baseline and IterRAG, on
Northeastern HPC V100-32GB GPUs, local models, no API.

### 🏆 Headline — reader scaling on the distractor protocol (best IterRAG F1)

Distractor protocol (retrieval restricted to each question's own provided paragraphs).
Reader scaled 7B → 32B; "read-all" feeds all provided paragraphs (recall = 1.0, pure
reading-comprehension ceiling). N=300 for 32B, N=500 for 7B; bootstrap 95% CIs.

| Dataset | Reader | Retrieval | Baseline F1 | **IterRAG F1** | Δ |
|---------|--------|-----------|-------------|--------------|---|
| HotpotQA | 7B | top-5 of ~10 | 0.480 | 0.590 | +0.110 |
| HotpotQA | 32B | top-5 of ~10 | 0.555 | 0.611 | +0.056 |
| HotpotQA | 32B | read-all | 0.712 | **0.732** | +0.020 |
| 2WikiMultihopQA | 7B | top-5 of ~10 | 0.374 | 0.447 | +0.073 |
| 2WikiMultihopQA | 32B | top-5 of ~10 | 0.447 | 0.542 | +0.095 |
| 2WikiMultihopQA | 32B | read-all | 0.584 | **0.658** | +0.074 |

Best IterRAG F1: **HotpotQA 0.732, 2Wiki 0.658** (32B, read-all). Two clean findings:
- **Reader scale is the dominant lever**, especially on the harder 2Wiki (+0.095 F1 going
  7B→32B at fixed retrieval).
- **IterRAG's advantage is largest when retrieval is imperfect** (top-5: +0.06–0.11 F1) and
  shrinks once all gold is fed (read-all HotpotQA: +0.02, CIs overlap) — *except* on 2Wiki,
  where IterRAG still adds +0.074 even with all paragraphs present, because reranking/aggregation
  fights lost-in-the-middle on long multi-hop context.

### ⚖️ Frontier comparison — open-domain (like-for-like), honest verdict

HotpotQA, full-Wikipedia open-domain (BeIR/hotpotqa 5.2M passages, bge-large dense index,
32B reader, N=300). Our three rows measured here; frontier rows from published results.

| System | Reader | HotpotQA EM / F1 | Doc recall |
|--------|--------|------------------|------------|
| PRISM | GPT-4o | 54.2 / 66.96 | — |
| DSP | GPT-3.5 | 51.4 / 62.9 | — |
| IRCoT | GPT-3 (175B) | 49.3 / 60.7 | — |
| **IterRAG + IRCoT (iterative)** | **Qwen2.5-32B** | **43.3 / 56.8** | **0.808** |
| IterRAG (parallel sub-queries) | Qwen2.5-32B | 39.3 / 52.7 | 0.705 |
| Baseline (single-shot) | Qwen2.5-32B | 34.0 / 47.0 | 0.705 |

**Did we beat the zero-shot frontier? No — but we identified the bottleneck, fixed it, and
closed most of the gap.** The honest arc:

1. **One-shot/parallel retrieval is recall-capped at 0.705** over 5.2M passages — it finds the
   first-hop doc but misses the *second-hop* bridge doc (not similar to the question). Open-domain
   F1 52.7, ~8 below IRCoT.
2. **Adding IRCoT-style iterative retrieve-reason** (`scripts/run_opendomain.py … ircot`) — generate
   a reasoning sentence, retrieve *with it* so the bridge entity pulls in the next-hop doc — lifts
   **recall 0.705 → 0.808** and **F1 52.7 → 56.8** (EM 39.3 → 43.3). That closes the gap to IRCoT
   from ~8 to **~4 F1**.
3. **Residual gap is now the reader, not retrieval.** At recall 0.808 we're near the retrieval
   ceiling; the remaining ~4 to IRCoT (60.7) and ~10 to PRISM (67) is reader scale — Qwen2.5-32B
   vs GPT-3-175B / GPT-4o. The earlier distractor F1 0.73 was an easier setting (gold handed to
   the reader), not a frontier comparison.

**Verdict:** competitive open-domain zero-shot multi-hop RAG with a 32B open reader — IRCoT/DSP
tier on the right setting — not SOTA. Mechanism validated: recall was the lever, iterative
retrieval is the fix. Reproduce: `scripts/build_opendomain_index.py` then
`scripts/run_opendomain.py 300 Qwen/Qwen2.5-32B-Instruct 10 6000 <planner> data/opendomain/hotpotqa ircot`.

### Standard distractor protocol — 7B reader (N=500, prior headline)

| Dataset | Baseline EM / F1 [95% CI] | IterRAG EM / F1 [95% CI] | Recall@5 b/p |
|---------|---------------------------|------------------------|--------------|
| HotpotQA | 0.382 / 0.480 [0.441, 0.524] | **0.458 / 0.590** [0.552, 0.628] | 0.817 / 0.852 |
| 2WikiMultihopQA | 0.312 / 0.374 [0.334, 0.417] | **0.378 / 0.447** [0.406, 0.487] | 0.796 / 0.769 |

### Open-corpus setting (harder; all questions' paragraphs pooled into one index, N=500)

Recall is the bottleneck here (~0.6–0.7), so absolute F1 is lower — but the *relative*
IterRAG advantage and all component conclusions below are unchanged.

| Dataset | Baseline EM / F1 [95% CI] | IterRAG EM / F1 [95% CI] | Significant? |
|---------|---------------------------|------------------------|--------------|
| HotpotQA | 0.344 / 0.435 [0.396, 0.479] | **0.422 / 0.543** [0.505, 0.583] | ✅ disjoint F1 CIs |
| 2WikiMultihopQA | 0.216 / 0.271 [0.234, 0.308] | **0.328 / 0.389** [0.350, 0.428] | ✅ disjoint F1 CIs |

F1 > EM (proper partial credit) confirms the metric is sound; earlier runs where F1 == EM
were an artifact of weak flan-t5 generators collapsing to single-token yes/no, not a bug.

### Component ablation (open-corpus, Qwen-7B, N=500, F1 [95% CI])

| Config | HotpotQA F1 | 2Wiki F1 | Recall@5 (Hotpot) |
|--------|-------------|----------|-------------------|
| baseline (single-shot) | 0.435 [0.396, 0.479] | 0.271 [0.234, 0.308] | 0.730 |
| IterRAG trained planner + learned fusion | 0.506 [0.464, 0.547] | 0.378 [0.340, 0.419] | 0.708 |
| **IterRAG trained planner + RRF** | **0.543 [0.505, 0.583]** | **0.389 [0.350, 0.428]** | 0.738 |
| IterRAG trained planner + dense-only | 0.517 [0.478, 0.557] | 0.386 [0.345, 0.428] | 0.730 |
| IterRAG **untrained** planner + learned fusion | 0.506 [0.467, 0.547] | 0.378 [0.337, 0.422] | 0.708 |

**Findings that revise the original design claims:**

1. **Learned FusionMLP does NOT beat RRF.** RRF wins F1 on both datasets and has higher
   Recall@5 (0.738 vs 0.708). The "96.6% val acc" was relevance-pair accuracy that did not
   transfer downstream. → This supersedes "Key Finding #3" below, which is **incorrect**.
2. **The trained 90K-trace planner gives no measurable gain** over the untrained t5-small
   single-step fallback (identical F1, identical Recall). The benefit of IterRAG comes from
   **multi-query retrieval + context aggregation**, not learned decomposition or fusion.

### Second generator (Llama-3.1-8B-Instruct, N=200) — benefit is depth-conditional

| Dataset | Baseline EM / F1 | IterRAG EM / F1 | Verdict |
|---------|------------------|---------------|---------|
| HotpotQA | 0.290 / **0.496** | 0.255 / 0.463 | IterRAG slightly **worse** |
| 2WikiMultihopQA | 0.150 / 0.244 | **0.170 / 0.274** | IterRAG **better** |

Llama-8B is a stronger single-shot reader on HotpotQA (baseline F1 0.496), and there IterRAG's
extra retrieval adds noise and slightly hurts — but it **still wins on the deeper 2Wiki**.
Robust takeaway across both generators: **IterRAG helps most as reasoning depth grows; on
shallow tasks with a strong reader the benefit can vanish or flip.**

Reproduce: `python3 scripts/run_ablation.py 500 Qwen/Qwen2.5-7B-Instruct 4000 checkpoints/planner_h200/best <dataset>`.
Raw: `outputs/ablation_{hotpotqa,2wikimultihop}_Qwen2.5-7B-Instruct_500q.json`,
`outputs/eval_{hotpotqa,2wikimultihop}_Llama-3.1-8B-Instruct_200q.json`.

### Error analysis — *where* IterRAG helps (Qwen-7B, N=200, per-example F1 delta)

A win/loss is a per-example F1 change > 0.05. The gain is not uniform — it concentrates
in **multi-entity (comparison) questions** and **deeper hop counts**, and is flat-to-negative
on single-chain questions where one good retrieval already suffices.

**By hop count (2WikiMultihopQA):**

| Hops | n | win / tie / loss | Baseline F1 → IterRAG F1 |
|------|---|------------------|------------------------|
| 2 | 160 | 22 / 128 / 10 | 0.270 → 0.326 (**+0.056**) |
| 4 | 40 | 10 / 27 / 3 | 0.383 → 0.558 (**+0.175**) |

The 4-hop gain is ~3× the 2-hop gain — direct per-example evidence that the advantage
**scales with reasoning depth**.

**By question type (consistent across both datasets):**

| Type | Dataset | Baseline F1 → IterRAG F1 |
|------|---------|------------------------|
| comparison | HotpotQA | 0.424 → **0.694** (+0.27) |
| comparison | 2Wiki | 0.438 → **0.651** (+0.21) |
| bridge_comparison | 2Wiki | 0.383 → **0.558** (+0.175) |
| inference | 2Wiki | 0.378 → 0.428 (+0.05) |
| bridge | HotpotQA | 0.442 → 0.480 (+0.04) |
| compositional | 2Wiki | 0.155 → 0.128 (**−0.027**) |

**Mechanism.** Comparison / multi-entity questions need evidence about *two or more*
entities — multi-query retrieval gathers all of it, and the baseline often returns
"cannot answer." Single-chain questions (bridge, compositional) need one good hop;
there IterRAG's extra retrieved context can introduce a distractor and *lower* F1 (most
IterRAG losses are bridge/compositional where the baseline was already correct). This is
the same mechanism behind the Llama HotpotQA regression above.

Reproduce: `python3 scripts/error_analysis.py 200 Qwen/Qwen2.5-7B-Instruct 4000 checkpoints/planner_h200/best <dataset>`.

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

| Run | Generator | Planner | Fusion | Dataset | Q | Base EM | IterRAG EM | Base F1 | IterRAG F1 | R@5 |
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

### 1. IterRAG's advantage grows with reasoning depth

| Dataset | Avg Hops | Baseline EM | IterRAG EM | IterRAG/Baseline |
|---------|----------|-------------|----------|----------------|
| 2WikiMultihopQA (real) | 2.4 | 0.0000 | **0.1000** | ∞ |
| HotpotQA (DeepSeek tuned) | 2.1 | 0.2000 | **0.3667** | 1.83x |
| HotpotQA (flan-t5-base) | 2.1 | 0.1500 | **0.1900** | 1.27x |

On deep multi-hop (2WikiMultihopQA), baseline gets zero because single-shot RAG can't
decompose chains like "Who is the mother of the director of film X?" IterRAG's plan-based
retrieval correctly sequences the hops and the aggregated context provides the complete chain.

### 2. Generation quality dominates at small scale

With 77M-250M local models, the generator bottleneck dwarfs retrieval improvements.
The untrained planner (single-step fallback) often outperforms the trained multi-step
planner because the small generator can't stitch fragmented context back together.
With GPT-4-class generation (DeepSeek, Run 9), IterRAG achieves 0.58 F1 — the highest
single-run F1 across all experiments.

### 3. Learned fusion improves retrieval — ❌ RETRACTED

> This claim does not hold up. The controlled N=500 ablation above shows **RRF beats the
> learned FusionMLP** on downstream F1 *and* on Recall@5 (0.738 vs 0.708). The 0.725-vs-0.675
> figure here came from a pre-fix, smaller, non-controlled run. Cite the verified ablation.

~~FusionMLP (96.6% val acc) → Recall@5 = 0.725 vs RRF = 0.675 (+7.4%).~~

### 4. Prompt tuning is high-leverage

Adding 2 few-shot examples + "Answer in 1-5 words" to DeepSeek prompts
improved IterRAG EM from 0.04 to 0.37 — a 9x improvement for 10 minutes of work.

---

## System Architecture (Final State)

```
Question ─► [Hybrid Retriever: Dense FAISS + Sparse, RRF] ─► docs
   ▲                                                          │
   │                                              [Reader: reasoning step]
   │                                                          │
   └──────── re-retrieve with reasoning sentence ◄────────────┘   (×N, IRCoT-style)
                              ↓
              [Aggregated Context] ─► [Generator: Qwen2.5-7B/32B] ─► Answer
```

Key: **iterative retrieve-reason** (the validated driver) recovers the second-hop document a
one-shot query misses; hybrid retrieval uses **RRF** (not the learned FusionMLP, which lost in
ablations); all retrieved docs are aggregated into one window. The learned T5 planner and
FusionMLP are opt-in but **add no measurable gain** — kept for provenance, not used by default.

---

## Components Trained

| Component | Model | Data | Epochs | Accuracy/Loss |
|-----------|-------|------|--------|---------------|
| Planner | T5-small (60M) | 90,447 plan traces | 1-3 | loss 0.0006 |
| FusionMLP | 2-layer MLP (64d) | 9,759 relevance pairs | 20 | 96.62% val acc |

---

## Reproducibility

```bash
make data                                   # download HotpotQA into data/
make eval     N=500 DATASET=hotpotqa        # baseline vs IterRAG (GPU)
make ablation N=500 DATASET=2wikimultihop   # planner x fusion sweep + CIs
make erroranalysis N=200                    # per-example win/loss breakdown
make figure                                 # regenerate the README plot

# Optional: retrain components (cluster). Note the ablation shows neither
# beats the simpler RRF / single-step defaults.
sbatch scripts/slurm_train.sh               # planner (~5 min on H200)
```

---

## Logs

All SLURM output preserved in `results/logs/`. Key jobs:

| Job | Type | Result |
|-----|------|--------|
| 7470548 | Training (H200) | 3 epochs, 5.3 min, loss 0.0006 |
| 7470590 | Eval (H200, untrained) | Baseline vs IterRAG step-by-step |
| 7470658 | Eval (H200, trained) | Fixed recall, flan-t5-base |
| 7470713 | Eval (H200, fusion) | Plan-Aggregated Context breakthrough |
