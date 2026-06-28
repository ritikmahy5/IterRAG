"""Reproducible eval: baseline vs IterRAG on HotpotQA with a configurable generator.

Runs both pipelines on the same query budget, prints a comparison table, and
writes a combined summary JSON (including sample predictions for transparency).
Works with local HF generators (flan-t5, Qwen, Llama, ...) and API models.

Usage:
    python3 scripts/run_eval_local.py [n_queries] [generator_model] [max_ctx_chars] [planner]
"""
import json
import logging
import sys
import time
import warnings
from pathlib import Path

# Allow `python3 scripts/run_eval_local.py` from anywhere: the project root
# (parent of scripts/) must be importable for `import src...` to resolve.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")

from src.pipeline.orchestrator import run_baseline, run_iterrag  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
GEN = sys.argv[2] if len(sys.argv) > 2 else "google/flan-t5-base"
MAX_CTX = int(sys.argv[3]) if len(sys.argv) > 3 else 1200
PLANNER = sys.argv[4] if len(sys.argv) > 4 else "checkpoints/planner/final"
DATASET = sys.argv[5] if len(sys.argv) > 5 else "hotpotqa"
DEFAULT_DEV = {
    "hotpotqa": "data/hotpotqa/hotpot_dev_distractor_v1.json",
    "2wikimultihop": "data/2wikimultihop/dev.json",
}
DEV_PATH = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] else DEFAULT_DEV[DATASET]
KEYS = ["em", "f1", "recall@5", "recall@10", "empty_pred_rate", "gen_truncated_prompts"]

print(f"config: n={N} gen={GEN} max_ctx_chars={MAX_CTX} planner={PLANNER} "
      f"dataset={DATASET} dev={DEV_PATH}", flush=True)

t0 = time.time()
print(f"=== BASELINE {GEN}, {N} queries ===", flush=True)
b = run_baseline(dataset_name=DATASET, dev_path=DEV_PATH, generator_model=GEN,
                 max_tokens=64, top_k=5, max_queries=N, output_dir="outputs",
                 max_context_chars=MAX_CTX)
t1 = time.time()
print(f"=== IterRAG {GEN}, {N} queries (planner={PLANNER}) ===", flush=True)
p = run_iterrag(dataset_name=DATASET, dev_path=DEV_PATH, generator_model=GEN,
              planner_path=PLANNER, max_tokens=64, top_k=5, max_plan_steps=5,
              max_queries=N, output_dir="outputs", max_context_chars=MAX_CTX)
t2 = time.time()

print("\n" + "=" * 62)
print(f"{'metric':>22s}  {'baseline':>10s}  {'iterrag':>10s}")
print("-" * 62)
for k in KEYS:
    bv, pv = b["metrics"].get(k, 0) or 0, p["metrics"].get(k, 0) or 0
    print(f"{k:>22s}  {bv:>10.4f}  {pv:>10.4f}")
print("-" * 62)
print(f"baseline wall: {t1 - t0:.1f}s   iterrag wall: {t2 - t1:.1f}s")
print("=" * 62)

# Capture a handful of (gold, baseline_pred, iterrag_pred) triples for inspection.
bp, pp, gt = b.get("predictions", []), p.get("predictions", []), b.get("ground_truths", [])
samples = [
    {"gold": gt[i], "baseline": bp[i], "iterrag": pp[i]}
    for i in range(min(15, len(gt), len(bp), len(pp)))
]

summary = {
    "n_queries": N, "generator": GEN, "max_context_chars": MAX_CTX, "planner": PLANNER,
    "dataset": DATASET, "dev_path": DEV_PATH,
    "baseline": b["metrics"], "iterrag": p["metrics"],
    "baseline_wall_s": round(t1 - t0, 1), "iterrag_wall_s": round(t2 - t1, 1),
    "baseline_latency": b.get("latency", {}), "iterrag_latency": p.get("latency", {}),
    "samples": samples,
}
out = Path("outputs") / f"eval_{DATASET}_{GEN.split('/')[-1]}_{N}q.json"
out.write_text(json.dumps(summary, indent=2))
print(f"Wrote {out}")
