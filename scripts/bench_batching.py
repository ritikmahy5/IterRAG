"""Generator batching microbenchmark — does batched generation beat sequential?

Isolates the batching question from the async serving stack: build N realistic
synthesis prompts, then time (a) sequential generate() and (b) generate_batch() at
increasing batch sizes, reporting throughput (prompts/s) and speedup. Batched
generation wins on GPU (batched kernels) and is roughly a wash on CPU — run this on
the H200 for the real number, and note the local CPU result for contrast.

Usage: python3 scripts/bench_batching.py [GEN] [N] [MAX_TOKENS] [BATCH_SIZES]
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os  # noqa: E402

os.environ.setdefault("TQDM_DISABLE", "1")
import warnings  # noqa: E402

warnings.filterwarnings("ignore")

import math  # noqa: E402
import statistics  # noqa: E402

import torch  # noqa: E402

from src.models.generator import Generator  # noqa: E402
from src.pipeline.iterrag_pipeline import FUSION_PROMPT  # noqa: E402

GEN = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-7B-Instruct"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 128
MAX_TOKENS = int(sys.argv[3]) if len(sys.argv) > 3 else 64
BATCH_SIZES = [int(x) for x in (sys.argv[4].split(",") if len(sys.argv) > 4 else "1,2,4,8,16,32".split(","))]
REPEATS = int(sys.argv[5]) if len(sys.argv) > 5 else 3
DEV = "data/hotpotqa/hotpot_dev_distractor_v1.json"


def build_prompts(n):
    data = json.loads(Path(DEV).read_text())[:n]
    prompts = []
    for item in data:
        ctx = " ".join(
            f"[{title}] " + " ".join(sents)
            for title, sents in item.get("context", [])[:4]
        )[:1600]
        prompts.append(FUSION_PROMPT.format(all_context=ctx, question=item["question"]))
    while len(prompts) < n:                       # pad if dev slice is short
        prompts.append(prompts[len(prompts) % max(1, len(data))])
    return prompts[:n]


def timed(fn):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter() - t0


gen = Generator(model=GEN, max_tokens=MAX_TOKENS, temperature=0.0)
prompts = build_prompts(N)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"bench: gen={GEN} N={N} max_tokens={MAX_TOKENS} device={device}", flush=True)

gen.generate(prompts[0])                          # warmup (model load + alloc)


def mstd(xs):
    return (round(statistics.mean(xs), 3),
            round(statistics.pstdev(xs), 3) if len(xs) > 1 else 0.0)


def repeat_measure(runner, num_batches):
    """Run `runner` (processes all N prompts once) REPEATS times. Returns
    throughput samples (prompts/s) and per-batch latency samples (ms) — per-batch
    latency = wall / num_batches = the compute latency a request in a batch waits
    (no fill wait here; that's an online-serving cost). Sequential: num_batches=N."""
    tputs, lat_ms = [], []
    for _ in range(REPEATS):
        s = timed(runner)
        tputs.append(N / s)
        lat_ms.append(s / num_batches * 1000)
    return tputs, lat_ms


seq_tputs, seq_lat = repeat_measure(lambda: [gen.generate(p) for p in prompts], N)
seq_t, seq_t_sd = mstd(seq_tputs)
seq_l, seq_l_sd = mstd(seq_lat)
print(f"sequential: {seq_t:.2f}±{seq_t_sd:.2f} prompts/s  per-req {seq_l:.0f}±{seq_l_sd:.0f} ms  (x{REPEATS})", flush=True)

rows = [{"mode": "sequential", "batch_size": 1, "tput_mean": seq_t, "tput_std": seq_t_sd,
         "speedup": 1.0, "latency_ms_mean": seq_l, "latency_ms_std": seq_l_sd, "repeats": REPEATS}]
for bs in BATCH_SIZES:
    nb = math.ceil(N / bs)

    def runner(bs=bs):
        for i in range(0, N, bs):
            gen.generate_batch(prompts[i:i + bs])

    tputs, lat = repeat_measure(runner, nb)
    t_mean, t_sd = mstd(tputs)
    l_mean, l_sd = mstd(lat)
    rows.append({"mode": "batched", "batch_size": bs, "tput_mean": t_mean, "tput_std": t_sd,
                 "speedup": round(t_mean / seq_t, 2), "latency_ms_mean": l_mean,
                 "latency_ms_std": l_sd, "repeats": REPEATS})
    print(f"batched bs={bs:>3}: {t_mean:.2f}±{t_sd:.2f} prompts/s ({t_mean / seq_t:.2f}x)  "
          f"per-batch {l_mean:.0f}±{l_sd:.0f} ms", flush=True)

out = Path("results/serving") / f"bench_batching_{GEN.split('/')[-1]}_{device}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"gen": GEN, "n": N, "max_tokens": MAX_TOKENS, "device": device,
                           "repeats": REPEATS, "seq_throughput": seq_t, "rows": rows}, indent=2))
print(f"wrote {out}", flush=True)
