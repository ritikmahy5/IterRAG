"""Per-example error analysis: where does IterRAG beat / lose to the baseline?

Runs the single-shot baseline and IterRAG (RRF fusion, trained planner) on the same
queries, aligns predictions per example, and breaks the F1 delta down by question
type and by hop count (number of distinct supporting-fact titles). Substantiates the
"benefit grows with reasoning depth" story with per-example evidence rather than
aggregate point estimates.

Usage:
  python3 scripts/error_analysis.py [N] [GEN] [MAX_CTX] [PLANNER] [DATASET] [DEV_PATH]
"""
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
import logging  # noqa: E402

logging.basicConfig(level=logging.WARNING)

from src.evaluation.metrics import exact_match, f1_score  # noqa: E402
from src.pipeline.orchestrator import DATASET_LOADERS, run_baseline, run_iterrag  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
GEN = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen2.5-7B-Instruct"
MAX_CTX = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
PLANNER = sys.argv[4] if len(sys.argv) > 4 else "checkpoints/planner_h200/best"
DATASET = sys.argv[5] if len(sys.argv) > 5 else "hotpotqa"
DEFAULT_DEV = {
    "hotpotqa": "data/hotpotqa/hotpot_dev_distractor_v1.json",
    "2wikimultihop": "data/2wikimultihop/dev.json",
}
DEV = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] else DEFAULT_DEV[DATASET]
WIN = 0.05  # |delta F1| below this counts as a tie

common = {"dataset_name": DATASET, "dev_path": DEV, "generator_model": GEN,
              "max_tokens": 64, "top_k": 5, "max_queries": N, "output_dir": "outputs",
              "max_context_chars": MAX_CTX}

print(f"error-analysis: N={N} gen={GEN} dataset={DATASET}", flush=True)
b = run_baseline(**common)
p = run_iterrag(planner_path=PLANNER, fusion="rrf", max_plan_steps=5, **common)

# Re-load the dataset in the same order to recover per-item metadata.
ds = DATASET_LOADERS[DATASET](data_path=DEV, max_queries=N)
items = [ds[i] for i in range(len(ds))]

rows = []
for i, item in enumerate(items):
    gold = b["ground_truths"][i]
    bp, pp = b["predictions"][i], p["predictions"][i]
    fb, fp = f1_score(bp, gold), f1_score(pp, gold)
    hops = len({t for t, _ in item.get("supporting_facts", [])})
    rows.append({
        "q": item["question"], "type": item.get("type", "") or "unknown",
        "hops": hops, "gold": gold, "baseline": bp, "iterrag": pp,
        "f1_base": fb, "f1_iterrag": fp, "delta": fp - fb,
        "em_base": int(exact_match(bp, gold)), "em_iterrag": int(exact_match(pp, gold)),
    })


def bucket(rows):
    w = sum(1 for r in rows if r["delta"] > WIN)
    loss = sum(1 for r in rows if r["delta"] < -WIN)
    t = len(rows) - w - loss
    db = sum(r["f1_base"] for r in rows) / len(rows)
    dp = sum(r["f1_iterrag"] for r in rows) / len(rows)
    return w, t, loss, db, dp


def report(title, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    print(f"\n--- by {title} ---")
    print(f"{key:<14} {'n':>4} {'win':>4} {'tie':>4} {'loss':>5} {'baseF1':>8} {'iterragF1':>8}")
    for g in sorted(groups, key=lambda x: str(x)):
        w, t, loss, db, dp = bucket(groups[g])
        print(f"{str(g):<14} {len(groups[g]):>4} {w:>4} {t:>4} {loss:>5} {db:>8.3f} {dp:>8.3f}")


w, t, loss, db, dp = bucket(rows)
print(f"\noverall: n={len(rows)} win={w} tie={t} loss={loss}  baseF1={db:.3f} iterragF1={dp:.3f}")
report("question type", "type")
report("hop count", "hops")

wins = sorted([r for r in rows if r["delta"] > WIN], key=lambda r: -r["delta"])[:6]
losses = sorted([r for r in rows if r["delta"] < -WIN], key=lambda r: r["delta"])[:6]
print("\n=== biggest IterRAG WINS (gold | baseline | iterrag) ===")
for r in wins:
    print(f"[{r['type']},{r['hops']}h] {r['gold'][:30]} | {r['baseline'][:30]} | {r['iterrag'][:30]}")
print("\n=== biggest IterRAG LOSSES (gold | baseline | iterrag) ===")
for r in losses:
    print(f"[{r['type']},{r['hops']}h] {r['gold'][:30]} | {r['baseline'][:30]} | {r['iterrag'][:30]}")

out = Path("outputs") / f"erroranalysis_{DATASET}_{GEN.split('/')[-1]}_{N}q.json"
out.write_text(json.dumps({"config": {"n": N, "gen": GEN, "dataset": DATASET}, "rows": rows}, indent=2))
print(f"\nWrote {out}")
