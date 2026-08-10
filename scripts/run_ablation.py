"""Ablation + bootstrap-CI harness for IterRAG.

Runs a single-shot baseline and several IterRAG configurations on the same query
budget, then reports per-config EM/F1 with bootstrap 95% confidence intervals so
the baseline-vs-IterRAG gap (and each component's contribution) is statistically
legible rather than a single point estimate.

Configs:
  baseline                  single-shot RAG
  iterrag-learned (trained)   trained planner + learned FusionMLP   <- main system
  iterrag-rrf     (trained)   trained planner + RRF fusion
  iterrag-dense   (trained)   trained planner + dense-only retrieval
  iterrag-learned (untrained) untrained t5-small planner + learned fusion

Usage:
  python3 scripts/run_ablation.py [N] [GEN] [MAX_CTX] [TRAINED_PLANNER] [DATASET] [DEV_PATH]
"""
import json
import logging
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import warnings  # noqa: E402

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")

from src.evaluation.metrics import exact_match, f1_score  # noqa: E402
from src.pipeline.orchestrator import run_baseline, run_iterrag  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
GEN = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen2.5-7B-Instruct"
MAX_CTX = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
TRAINED = sys.argv[4] if len(sys.argv) > 4 else "checkpoints/planner_h200/best"
DATASET = sys.argv[5] if len(sys.argv) > 5 else "hotpotqa"
DEFAULT_DEV = {
    "hotpotqa": "data/hotpotqa/hotpot_dev_distractor_v1.json",
    "2wikimultihop": "data/2wikimultihop/dev.json",
}
DEV = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] else DEFAULT_DEV[DATASET]
UNTRAINED = "t5-small"
B = 1000  # bootstrap resamples
random.seed(0)


def per_query(preds, golds):
    em = [1.0 if exact_match(p, g) else 0.0 for p, g in zip(preds, golds, strict=False)]
    f1 = [f1_score(p, g) for p, g in zip(preds, golds, strict=False)]
    return em, f1


def boot_ci(values):
    """Mean and bootstrap 95% CI for a list of per-query scores."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    means = []
    for _ in range(B):
        s = [values[random.randrange(n)] for _ in range(n)]
        means.append(sum(s) / n)
    means.sort()
    lo = means[int(0.025 * B)]
    hi = means[min(int(0.975 * B), B - 1)]
    return sum(values) / n, lo, hi


def evaluate(name, result):
    em, f1 = per_query(result["predictions"], result["ground_truths"])
    em_m, em_lo, em_hi = boot_ci(em)
    f1_m, f1_lo, f1_hi = boot_ci(f1)
    return {
        "name": name,
        "n": len(em),
        "em": em_m, "em_ci": [em_lo, em_hi],
        "f1": f1_m, "f1_ci": [f1_lo, f1_hi],
        "recall@5": result["metrics"].get("recall@5"),
        "em_per_query": em, "f1_per_query": f1,
    }


common = {"dataset_name": DATASET, "dev_path": DEV, "generator_model": GEN,
              "max_tokens": 64, "top_k": 5, "max_queries": N, "output_dir": "outputs",
              "max_context_chars": MAX_CTX}

print(f"ablation: N={N} gen={GEN} dataset={DATASET} trained_planner={TRAINED}", flush=True)
rows = []
t0 = time.time()

print("[1/5] baseline", flush=True)
rows.append(evaluate("baseline", run_baseline(**common)))

print("[2/5] iterrag trained+learned", flush=True)
rows.append(evaluate("iterrag trained+learned",
                     run_iterrag(planner_path=TRAINED, fusion="learned", max_plan_steps=5, **common)))

print("[3/5] iterrag trained+rrf", flush=True)
rows.append(evaluate("iterrag trained+rrf",
                     run_iterrag(planner_path=TRAINED, fusion="rrf", max_plan_steps=5, **common)))

print("[4/5] iterrag trained+dense", flush=True)
rows.append(evaluate("iterrag trained+dense",
                     run_iterrag(planner_path=TRAINED, fusion="dense", max_plan_steps=5, **common)))

print("[5/5] iterrag untrained+learned", flush=True)
rows.append(evaluate("iterrag untrained+learned",
                     run_iterrag(planner_path=UNTRAINED, fusion="learned", max_plan_steps=5, **common)))

print("\n" + "=" * 78)
print(f"{'config':<26} {'EM (95% CI)':>22} {'F1 (95% CI)':>22}  R@5")
print("-" * 78)
for r in rows:
    em = f"{r['em']:.3f} [{r['em_ci'][0]:.3f},{r['em_ci'][1]:.3f}]"
    f1 = f"{r['f1']:.3f} [{r['f1_ci'][0]:.3f},{r['f1_ci'][1]:.3f}]"
    rc = r["recall@5"]
    print(f"{r['name']:<26} {em:>22} {f1:>22}  {rc:.3f}" if rc is not None
          else f"{r['name']:<26} {em:>22} {f1:>22}  -")
print("=" * 78)
print(f"total wall: {time.time() - t0:.0f}s")

# Drop the bulky per-query arrays from the on-disk table but keep one copy for CIs.
out = Path("outputs") / f"ablation_{DATASET}_{GEN.split('/')[-1]}_{N}q.json"
out.write_text(json.dumps({
    "config": {"n": N, "generator": GEN, "dataset": DATASET, "dev": DEV,
               "trained_planner": TRAINED, "max_context_chars": MAX_CTX, "bootstrap": B},
    "rows": rows,
}, indent=2))
print(f"Wrote {out}")
