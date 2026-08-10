"""Standard distractor-setting eval: baseline vs IterRAG.

Unlike run_eval_local.py (which pools every question's paragraphs into one global
index — a harder, non-standard setting), this follows the official HotpotQA /
2WikiMultihopQA *distractor* protocol: for each question, retrieval is restricted to
that question's own ~10 provided paragraphs (2 gold + distractors). This is the setting
published benchmark numbers use, and it lifts retrieval recall toward ~1.0 so answer
quality reflects the reader rather than a corpus-scale retrieval bottleneck.

The dense encoder, sparse retriever, planner, and generator are each loaded once and
reused; only the tiny per-question index is rebuilt each step.

Usage:
  python3 scripts/run_distractor.py [N] [GEN] [MAX_CTX] [PLANNER] [DATASET] [DEV_PATH] [TOP_K]
"""
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("TQDM_DISABLE", "1")  # silence per-question encode bars
warnings.filterwarnings("ignore")
import logging  # noqa: E402

logging.basicConfig(level=logging.ERROR)

from src.evaluation.metrics import exact_match, f1_score, recall_at_k  # noqa: E402
from src.models.generator import Generator  # noqa: E402
from src.models.planner import Planner, PlanStep  # noqa: E402
from src.pipeline.baseline_pipeline import RAG_PROMPT  # noqa: E402
from src.pipeline.iterrag_pipeline import FUSION_PROMPT, _fit_context  # noqa: E402
from src.pipeline.orchestrator import DATASET_LOADERS  # noqa: E402
from src.retrieval.dense import DenseRetriever  # noqa: E402
from src.retrieval.hybrid import HybridRetriever  # noqa: E402
from src.retrieval.sparse import SparseRetriever  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
GEN = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen2.5-7B-Instruct"
MAX_CTX = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
PLANNER = sys.argv[4] if len(sys.argv) > 4 else "checkpoints/planner_h200/best"
DATASET = sys.argv[5] if len(sys.argv) > 5 else "hotpotqa"
DEFAULT_DEV = {
    "hotpotqa": "data/hotpotqa/hotpot_dev_distractor_v1.json",
    "2wikimultihop": "data/2wikimultihop/dev.json",
}
DEV = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] else DEFAULT_DEV[DATASET]
TOP_K = int(sys.argv[7]) if len(sys.argv) > 7 else 5
EMB = "sentence-transformers/all-MiniLM-L6-v2"
B = 1000
random.seed(0)


def boot_ci(values):
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    means = sorted(sum(values[random.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return sum(values) / n, means[int(0.025 * B)], means[min(int(0.975 * B), B - 1)]


def paras_to_chunks(paras):
    # One chunk per paragraph; chunk_id == title so recall_at_k maps cleanly to
    # the gold supporting-fact titles (which carry no chunk suffix).
    return [{"title": p["title"], "text": p["text"], "chunk_id": p["title"]}
            for p in paras if p.get("text", "").strip()]


def rerank(encoder, question, chunks):
    if not chunks:
        return chunks
    emb = encoder.encode([question] + [c["text"] for c in chunks],
                         normalize_embeddings=True, show_progress_bar=False)
    q, docs = emb[0], emb[1:]
    order = sorted(range(len(chunks)), key=lambda i: -float(docs[i] @ q))
    return [chunks[i] for i in order]


print(f"distractor: N={N} gen={GEN} dataset={DATASET} top_k={TOP_K}", flush=True)
ds = DATASET_LOADERS[DATASET](data_path=DEV, max_queries=N)
dense = DenseRetriever(embedding_model=EMB, index_type="Flat", top_k=TOP_K)
sparse = SparseRetriever(top_k=TOP_K)
planner = Planner(backbone=PLANNER, max_plan_steps=5)
import torch  # noqa: E402

planner.model.to("cuda" if torch.cuda.is_available() else "cpu")
gen = Generator(model=GEN, max_tokens=64, temperature=0.0)

b_pred, p_pred, golds = [], [], []
b_ret, p_ret, gold_ids = [], [], []
t0 = time.time()

for i in range(len(ds)):
    item = ds[i]
    q, ans = item["question"], item["answer"]
    gtitles = list({t for t, _ in item.get("supporting_facts", [])})
    chunks = paras_to_chunks(ds.get_context(i))
    if not chunks:
        b_pred.append(""); p_pred.append(""); golds.append(ans)
        b_ret.append([]); p_ret.append([]); gold_ids.append(gtitles)
        continue

    dense.build_index(chunks)
    sparse.build_index(chunks)
    hybrid = HybridRetriever(dense=dense, sparse=sparse, fusion_type="rrf", final_top_k=TOP_K)

    # Baseline: single-shot dense retrieval over this question's paragraphs.
    _, _, dres = dense.search(q)
    btop = dres[:TOP_K]
    bctx = _fit_context([f"[{r['title']}] {r['text']}" for r in btop], MAX_CTX)
    b_pred.append(gen.generate(RAG_PROMPT.format(context=bctx, question=q)))
    b_ret.append([r["chunk_id"] for r in btop])

    # IterRAG: plan -> multi-query hybrid retrieval -> dedup -> rerank -> aggregate.
    plan_text = planner.generate_plan(q)
    try:
        steps = planner.parse_plan(plan_text)
    except ValueError:
        steps = [PlanStep(sub_query=q, retriever_type="hybrid", fusion_weight=0.5)]
    seen, deduped, rids = set(), [], []
    for step in steps:
        for r in hybrid.search(step.sub_query):
            cid = r.get("chunk_id", "")
            if cid and cid not in seen:
                seen.add(cid); deduped.append(r); rids.append(cid)
    deduped = rerank(dense.model, q, deduped)
    pctx = _fit_context([f"[{r.get('title','?')}] {r.get('text','')}" for r in deduped], MAX_CTX)
    p_pred.append(gen.generate(FUSION_PROMPT.format(all_context=pctx, question=q)))
    p_ret.append(rids)

    golds.append(ans); gold_ids.append(gtitles)
    if (i + 1) % 50 == 0:
        print(f"  {i + 1}/{len(ds)}", flush=True)


def metrics(preds, rets):
    em = [1.0 if exact_match(p, g) else 0.0 for p, g in zip(preds, golds, strict=False)]
    f1 = [f1_score(p, g) for p, g in zip(preds, golds, strict=False)]
    r5 = [recall_at_k(r, g, 5) for r, g in zip(rets, gold_ids, strict=False)]
    em_m, em_lo, em_hi = boot_ci(em)
    f1_m, f1_lo, f1_hi = boot_ci(f1)
    return {"em": em_m, "em_ci": [em_lo, em_hi], "f1": f1_m, "f1_ci": [f1_lo, f1_hi],
            "recall@5": sum(r5) / len(r5) if r5 else 0.0}


mb, mp = metrics(b_pred, b_ret), metrics(p_pred, p_ret)
print("\n" + "=" * 72)
print(f"{'metric':<10} {'baseline [95% CI]':>30} {'IterRAG [95% CI]':>30}")
for k in ("em", "f1", "recall@5"):
    if k == "recall@5":
        print(f"{k:<10} {mb[k]:>30.3f} {mp[k]:>30.3f}")
    else:
        print(f"{k:<10} {mb[k]:.3f} [{mb[k+'_ci'][0]:.3f},{mb[k+'_ci'][1]:.3f}]".rjust(41)
              + f"{mp[k]:.3f} [{mp[k+'_ci'][0]:.3f},{mp[k+'_ci'][1]:.3f}]".rjust(31))
print("=" * 72)
print(f"wall: {time.time() - t0:.0f}s")

out = Path("outputs") / f"distractor_{DATASET}_{GEN.split('/')[-1]}_{N}q.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps({
    "setting": "standard-distractor-per-question", "n": len(golds), "generator": GEN,
    "dataset": DATASET, "top_k": TOP_K, "baseline": mb, "iterrag": mp,
    "samples": [{"gold": golds[i], "baseline": b_pred[i], "iterrag": p_pred[i]}
                for i in range(min(15, len(golds)))],
}, indent=2))
print(f"Wrote {out}")
