"""Generate the headline results figure from the verified run JSONs.

Panel A: baseline vs PARAG F1 (RRF fusion) with bootstrap 95% CI error bars,
         on HotpotQA and 2WikiMultihopQA.
Panel B: PARAG's F1 gain over baseline by hop count on 2Wiki — the "advantage
         grows with reasoning depth" story, straight from per-example deltas.

Writes results/figures/parag_results.png. Run from the repo root.
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "verified_runs"
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BASE = "#9aa5b1"
PARAG = "#2f6db5"


def load(name):
    return json.loads((RUNS / name).read_text())


def row(ablation, key):
    return next(r for r in ablation["rows"] if r["name"] == key)


hot = load("distractor_hotpotqa_Qwen2.5-7B-Instruct_500q.json")
wiki = load("distractor_2wikimultihop_Qwen2.5-7B-Instruct_500q.json")
err = load("erroranalysis_2wikimultihop_Qwen2.5-7B-Instruct_200q.json")

fig, (axA, axB) = plt.subplots(1, 2, figsize=(11, 4.2))

# --- Panel A: baseline vs PARAG F1 with 95% CI (standard distractor setting) ---
datasets = ["HotpotQA\n(2.1 hops)", "2WikiMultihop\n(2.4 hops)"]
b_f1, p_f1, b_err, p_err = [], [], [], []
for d in (hot, wiki):
    b, p = d["baseline"], d["parag"]
    b_f1.append(b["f1"]); p_f1.append(p["f1"])
    b_err.append([[b["f1"] - b["f1_ci"][0]], [b["f1_ci"][1] - b["f1"]]])
    p_err.append([[p["f1"] - p["f1_ci"][0]], [p["f1_ci"][1] - p["f1"]]])

x = range(len(datasets))
w = 0.36
for i in x:
    axA.bar(i - w / 2, b_f1[i], w, yerr=b_err[i], capsize=5,
            color=BASE, label="Baseline" if i == 0 else None)
    axA.bar(i + w / 2, p_f1[i], w, yerr=p_err[i], capsize=5,
            color=PARAG, label="PARAG" if i == 0 else None)
    axA.text(i + w / 2, p_f1[i] + p_err[i][1][0] + 0.012, f"{p_f1[i]:.3f}",
             ha="center", fontsize=9, fontweight="bold", color=PARAG)
    axA.text(i - w / 2, b_f1[i] + b_err[i][1][0] + 0.012, f"{b_f1[i]:.3f}",
             ha="center", fontsize=9, color="#5b6670")
axA.set_xticks(list(x)); axA.set_xticklabels(datasets)
axA.set_ylabel("Answer F1"); axA.set_ylim(0, 0.72)
axA.set_title("PARAG vs single-shot baseline\n(standard distractor, Qwen2.5-7B, N=500, 95% CI)", fontsize=10.5)
axA.legend(frameon=False, loc="upper right")
axA.spines[["top", "right"]].set_visible(False)

# --- Panel B: F1 gain by hop count (2Wiki) ---
by_hop = defaultdict(lambda: {"b": [], "p": []})
for r in err["rows"]:
    by_hop[r["hops"]]["b"].append(r["f1_base"])
    by_hop[r["hops"]]["p"].append(r["f1_parag"])
hops = sorted(by_hop)
gains = [sum(by_hop[h]["p"]) / len(by_hop[h]["p"]) - sum(by_hop[h]["b"]) / len(by_hop[h]["b"])
         for h in hops]
bars = axB.bar([str(h) for h in hops], gains, color=PARAG, width=0.5)
for bar, g in zip(bars, gains):
    axB.text(bar.get_x() + bar.get_width() / 2, g + 0.004, f"+{g:.3f}",
             ha="center", fontsize=10, fontweight="bold", color=PARAG)
axB.axhline(0, color="#5b6670", linewidth=0.8)
axB.set_xlabel("Hop count (2WikiMultihop)")
axB.set_ylabel("PARAG F1 gain over baseline")
axB.set_ylim(0, max(gains) * 1.25)
axB.set_title("Advantage grows with reasoning depth", fontsize=11)
axB.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
path = OUT / "parag_results.png"
fig.savefig(path, dpi=150, bbox_inches="tight")
print(f"Wrote {path}")
