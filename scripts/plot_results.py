"""Generate the headline results figure from the verified run JSONs.

Panel A: PARAG answer-F1 scaling across reader size and retrieval setting
         (7B top-5 -> 32B top-5 -> 32B read-all), with the open-domain zero-shot
         frontier drawn as reference lines.
Panel B: baseline vs PARAG F1 (32B, top-5) with bootstrap 95% CIs — PARAG's edge
         where retrieval is imperfect.

Writes results/figures/parag_results.png. Run from the repo root.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "verified_runs"
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
BASE, PARAG, ACC = "#9aa5b1", "#2f6db5", "#c44e52"


def f1(name, who):
    return json.loads((RUNS / name).read_text())[who]


# PARAG F1 across reader/setting
H = [f1("distractor_hotpotqa_Qwen2.5-7B-Instruct_500q.json", "parag")["f1"],
     f1("distractor_hotpotqa_Qwen2.5-32B_top5_300q.json", "parag")["f1"],
     f1("distractor_hotpotqa_Qwen2.5-32B_readall_300q.json", "parag")["f1"]]
W = [f1("distractor_2wikimultihop_Qwen2.5-7B-Instruct_500q.json", "parag")["f1"],
     f1("distractor_2wikimultihop_Qwen2.5-32B_top5_300q.json", "parag")["f1"],
     f1("distractor_2wikimultihop_Qwen2.5-32B_readall_300q.json", "parag")["f1"]]
labels = ["7B\ntop-5", "32B\ntop-5", "32B\nread-all"]

fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.5, 4.4))

# --- Panel A: reader/setting scaling ---
x = range(len(labels)); w = 0.38
axA.bar([i - w / 2 for i in x], H, w, color=PARAG, label="HotpotQA")
axA.bar([i + w / 2 for i in x], W, w, color="#7AAE5C", label="2WikiMultihop")
for i in x:
    axA.text(i - w / 2, H[i] + 0.012, f"{H[i]:.2f}", ha="center", fontsize=9, fontweight="bold", color=PARAG)
    axA.text(i + w / 2, W[i] + 0.012, f"{W[i]:.2f}", ha="center", fontsize=9, fontweight="bold", color="#4d7a33")
axA.axhline(0.67, ls="--", lw=1, color=ACC)
axA.text(-0.45, 0.685, "PRISM (GPT-4o, open-domain): 0.67", fontsize=7.5,
         color=ACC, ha="left", va="bottom")
axA.set_xticks(list(x)); axA.set_xticklabels(labels)
axA.set_ylabel("PARAG answer F1"); axA.set_ylim(0, 0.82)
axA.set_title("Reader scaling lifts PARAG F1\n(distractor setting, Qwen2.5)", fontsize=10.5)
axA.legend(frameon=False, loc="upper left")
axA.spines[["top", "right"]].set_visible(False)

# --- Panel B: baseline vs PARAG, 32B top-5, with CIs ---
hot = json.loads((RUNS / "distractor_hotpotqa_Qwen2.5-32B_top5_300q.json").read_text())
wiki = json.loads((RUNS / "distractor_2wikimultihop_Qwen2.5-32B_top5_300q.json").read_text())
ds = ["HotpotQA", "2WikiMultihop"]
bf = [hot["baseline"]["f1"], wiki["baseline"]["f1"]]
pf = [hot["parag"]["f1"], wiki["parag"]["f1"]]
be = [[[d["baseline"]["f1"] - d["baseline"]["f1_ci"][0]], [d["baseline"]["f1_ci"][1] - d["baseline"]["f1"]]] for d in (hot, wiki)]
pe = [[[d["parag"]["f1"] - d["parag"]["f1_ci"][0]], [d["parag"]["f1_ci"][1] - d["parag"]["f1"]]] for d in (hot, wiki)]
x2 = range(len(ds))
for i in x2:
    axB.bar(i - w / 2, bf[i], w, yerr=be[i], capsize=5, color=BASE, label="Baseline" if i == 0 else None)
    axB.bar(i + w / 2, pf[i], w, yerr=pe[i], capsize=5, color=PARAG, label="PARAG" if i == 0 else None)
    axB.text(i + w / 2, pf[i] + pe[i][1][0] + 0.012, f"{pf[i]:.3f}", ha="center", fontsize=9, fontweight="bold", color=PARAG)
    axB.text(i - w / 2, bf[i] + be[i][1][0] + 0.012, f"{bf[i]:.3f}", ha="center", fontsize=9, color="#5b6670")
axB.set_xticks(list(x2)); axB.set_xticklabels(ds)
axB.set_ylabel("Answer F1"); axB.set_ylim(0, 0.72)
axB.set_title("PARAG vs baseline, 32B reader, top-5\n(retrieval imperfect; N=300, 95% CI)", fontsize=10.5)
axB.legend(frameon=False, loc="upper right")
axB.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
path = OUT / "parag_results.png"
fig.savefig(path, dpi=150, bbox_inches="tight")
print(f"Wrote {path}")
