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

import torch  # noqa: E402
from src.models.generator import Generator  # noqa: E402
from src.pipeline.iterrag_pipeline import FUSION_PROMPT  # noqa: E402

GEN = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-7B-Instruct"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 64
MAX_TOKENS = int(sys.argv[3]) if len(sys.argv) > 3 else 64
BATCH_SIZES = [int(x) for x in (sys.argv[4].split(",") if len(sys.argv) > 4 else "1,2,4,8,16,32".split(","))]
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

seq_s = timed(lambda: [gen.generate(p) for p in prompts])
seq_tput = N / seq_s
print(f"sequential: {seq_s:.1f}s  {seq_tput:.2f} prompts/s", flush=True)

rows = [{"mode": "sequential", "batch_size": 1, "throughput": round(seq_tput, 3), "speedup": 1.0, "wall_s": round(seq_s, 2)}]
for bs in BATCH_SIZES:
    def run(bs=bs):
        for i in range(0, N, bs):
            gen.generate_batch(prompts[i:i + bs])
    s = timed(run)
    tput = N / s
    rows.append({"mode": "batched", "batch_size": bs, "throughput": round(tput, 3),
                 "speedup": round(tput / seq_tput, 2), "wall_s": round(s, 2)})
    print(f"batched bs={bs:>3}: {s:.1f}s  {tput:.2f} prompts/s  ({tput / seq_tput:.2f}x seq)", flush=True)

out = Path("results/serving") / f"bench_batching_{GEN.split('/')[-1]}_{device}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"gen": GEN, "n": N, "max_tokens": MAX_TOKENS, "device": device,
                           "seq_throughput": round(seq_tput, 3), "rows": rows}, indent=2))
print(f"wrote {out}", flush=True)
