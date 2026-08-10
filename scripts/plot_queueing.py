"""Queueing-gap plot: client-side latency vs actual compute (server stages) under load.

At high concurrency the client waits far longer than the request computes — the gap
is queueing delay behind the saturated compute path. Reads a loadtest JSON
(results/serving/loadtest_<tag>.json) and plots, for the cold run, client p50 vs
server-side total p50 across concurrency, shading the gap.

Usage: python3 scripts/plot_queueing.py [tag]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else "mock"
data = json.loads(Path(f"results/serving/loadtest_{tag}.json").read_text())
cold = data["results"]["cold"]

x = [r["concurrency"] for r in cold]
client = [r["client_ms"]["p50"] for r in cold]
server = [r["server_ms"]["p50"] for r in cold]

fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.plot(x, client, "o-", color="#2f6db5", label="client p50 (wall, incl. queueing)")
ax.plot(x, server, "o-", color="#c44e52", label="server p50 (actual compute)")
ax.fill_between(x, server, client, color="#2f6db5", alpha=0.12, label="queueing delay")
ax.set_xlabel("concurrency"); ax.set_ylabel("latency (ms)")
ax.set_title(f"Where time goes under load — cold cache ({tag})\nclient−server gap = queueing")
ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = Path(f"results/serving/queueing_gap_{tag}.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"wrote {out}")
