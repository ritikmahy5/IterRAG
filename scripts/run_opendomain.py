"""Open-domain (full-Wikipedia) eval: baseline vs IterRAG over the BeIR/hotpotqa
5.2M-passage corpus — the like-for-like setting used by PRISM / IRCoT.

Retrieval is over the prebuilt global FAISS index (build_opendomain_index.py),
not each question's gold paragraphs. Recall is genuinely hard here, so this is
the honest frontier-comparable measurement (not the easier distractor setting).

Usage: python3 scripts/run_opendomain.py [N] [GEN] [TOP_K] [MAX_CTX] [PLANNER] [INDEX_DIR]
"""
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("TQDM_DISABLE", "1")
warnings.filterwarnings("ignore")
import logging  # noqa: E402

logging.basicConfig(level=logging.ERROR)

import faiss  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from src.evaluation.metrics import exact_match, f1_score  # noqa: E402
from src.models.generator import Generator  # noqa: E402
from src.models.planner import Planner, PlanStep  # noqa: E402
from src.pipeline.baseline_pipeline import RAG_PROMPT  # noqa: E402
from src.pipeline.iterative import iterative_retrieve_reason  # noqa: E402
from src.pipeline.iterrag_pipeline import FUSION_PROMPT, _fit_context  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
GEN = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen2.5-32B-Instruct"
TOP_K = int(sys.argv[3]) if len(sys.argv) > 3 else 10
MAX_CTX = int(sys.argv[4]) if len(sys.argv) > 4 else 6000
PLANNER = sys.argv[5] if len(sys.argv) > 5 else "checkpoints/planner_h200/best"
IDX = Path(sys.argv[6] if len(sys.argv) > 6 else "data/opendomain/hotpotqa")
MODE = sys.argv[7] if len(sys.argv) > 7 else "ircot"  # "iterrag" (parallel) | "ircot" (iterative)
MAX_ITER = 3
DEV = "data/hotpotqa/hotpot_dev_distractor_v1.json"
B = 1000
random.seed(0)
QPREFIX = "Represent this sentence for searching relevant passages: "  # bge query instr


def boot_ci(v):
    n = len(v)
    if n == 0:
        return 0.0, 0.0, 0.0
    m = sorted(sum(v[random.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return sum(v) / n, m[int(0.025 * B)], m[min(int(0.975 * B), B - 1)]


print(f"open-domain: N={N} gen={GEN} top_k={TOP_K} index={IDX}", flush=True)
meta = json.loads((IDX / "meta.json").read_text())
index = faiss.read_index(str(IDX / "index.faiss"))
index.nprobe = meta.get("nprobe", 64)
# allow_pickle is safe: titles.npy is produced by our own build_opendomain_index.py.
titles = np.load(IDX / "titles.npy", allow_pickle=True)
# Texts aligned to FAISS ids (same row order the index was built in).
import glob  # noqa: E402

hf_home = os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))
corpus_pq = next(c for c in glob.glob(f"{hf_home}/**/datasets--BeIR--hotpotqa/**/*.parquet", recursive=True) if "corpus" in c.lower())
texts = pq.read_table(corpus_pq, columns=["text"]).column("text").to_pylist()
print(f"loaded index n={index.ntotal}, titles={len(titles)}, texts={len(texts)}", flush=True)

encoder = SentenceTransformer(meta["embed_model"], device="cuda" if torch.cuda.is_available() else "cpu")
planner = Planner(backbone=PLANNER, max_plan_steps=5)
planner.model.to("cuda" if torch.cuda.is_available() else "cpu")
gen = Generator(model=GEN, max_tokens=64, temperature=0.0)

data = json.loads(Path(DEV).read_text())[:N]


def retrieve(query, k):
    qv = encoder.encode([QPREFIX + query], normalize_embeddings=True, show_progress_bar=False)
    scores, ids = index.search(np.asarray(qv, dtype=np.float32), k)
    return [(int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=False) if i >= 0]


def retrieve_docs(query, k):
    return [{"title": titles[i], "text": texts[i], "id": int(i)} for i, _ in retrieve(query, k)]


b_pred, p_pred, golds = [], [], []
b_recall, p_recall = [], []
t0 = time.time()
for qi, item in enumerate(data):
    q, ans = item["question"], item["answer"]
    gold_titles = {t for t, _ in item.get("supporting_facts", [])}

    # Baseline: single-shot retrieval.
    bhits = retrieve(q, TOP_K)
    bctx = _fit_context([f"[{titles[i]}] {texts[i]}" for i, _ in bhits], MAX_CTX)
    b_pred.append(gen.generate(RAG_PROMPT.format(context=bctx, question=q)))
    btitles = {titles[i] for i, _ in bhits}
    b_recall.append(len(btitles & gold_titles) / len(gold_titles) if gold_titles else 0.0)

    if MODE == "ircot":
        # IRCoT: interleave retrieval and one-sentence reasoning so the bridge
        # entity named mid-reasoning pulls in the second-hop document.
        docs, _ = iterative_retrieve_reason(
            q, retrieve_docs, gen.generate,
            max_iter=MAX_ITER, top_k=TOP_K, max_ctx_chars=MAX_CTX, key="title")
        pctx = _fit_context([f"[{d['title']}] {d['text']}" for d in docs], MAX_CTX)
        p_pred.append(gen.generate(FUSION_PROMPT.format(all_context=pctx, question=q)))
        ptitles = {d["title"] for d in docs}
        p_recall.append(len(ptitles & gold_titles) / len(gold_titles) if gold_titles else 0.0)
    else:
        # IterRAG (parallel): plan -> multi-query retrieval -> dedup -> rerank -> aggregate.
        try:
            steps = planner.parse_plan(planner.generate_plan(q))
        except ValueError:
            steps = [PlanStep(sub_query=q, retriever_type="hybrid", fusion_weight=0.5)]
        seen, cand = set(), []
        for st in steps:
            for i, _s in retrieve(st.sub_query, TOP_K):
                if i not in seen:
                    seen.add(i); cand.append(i)
        if cand:  # rerank candidates by similarity to the original question
            cv = encoder.encode([QPREFIX + q] + [f"{titles[i]}. {texts[i]}" for i in cand],
                                normalize_embeddings=True, show_progress_bar=False)
            qv, dv = cv[0], cv[1:]
            cand = [c for _, c in sorted(zip((dv @ qv).tolist(), cand, strict=False), reverse=True)]
        cand = cand[:TOP_K]
        pctx = _fit_context([f"[{titles[i]}] {texts[i]}" for i in cand], MAX_CTX)
        p_pred.append(gen.generate(FUSION_PROMPT.format(all_context=pctx, question=q)))
        ptitles = {titles[i] for i in cand}
        p_recall.append(len(ptitles & gold_titles) / len(gold_titles) if gold_titles else 0.0)

    golds.append(ans)
    if (qi + 1) % 25 == 0:
        print(f"  {qi + 1}/{len(data)}", flush=True)


def metrics(preds, rec):
    em = [1.0 if exact_match(p, g) else 0.0 for p, g in zip(preds, golds, strict=False)]
    f1 = [f1_score(p, g) for p, g in zip(preds, golds, strict=False)]
    em_m, em_lo, em_hi = boot_ci(em)
    f1_m, f1_lo, f1_hi = boot_ci(f1)
    return {"em": em_m, "em_ci": [em_lo, em_hi], "f1": f1_m, "f1_ci": [f1_lo, f1_hi],
            "recall": sum(rec) / len(rec) if rec else 0.0}


sys_label = "IRCoT" if MODE == "ircot" else "IterRAG"
mb, mp = metrics(b_pred, b_recall), metrics(p_pred, p_recall)
print("\n" + "=" * 72)
print(f"{'metric':<10}{'baseline [95% CI]':>30}{sys_label + ' [95% CI]':>30}")
for k in ("em", "f1"):
    print(f"{k:<10}" + f"{mb[k]:.3f} [{mb[k+'_ci'][0]:.3f},{mb[k+'_ci'][1]:.3f}]".rjust(30)
          + f"{mp[k]:.3f} [{mp[k+'_ci'][0]:.3f},{mp[k+'_ci'][1]:.3f}]".rjust(30))
print(f"{'recall':<10}{mb['recall']:>30.3f}{mp['recall']:>30.3f}")
print("=" * 72)
print(f"mode={MODE} wall: {time.time() - t0:.0f}s")

out = Path("outputs") / f"opendomain_{MODE}_hotpotqa_{GEN.split('/')[-1]}_{N}q.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps({"setting": "open-domain-fullwiki-beir", "mode": MODE, "n": len(golds),
    "generator": GEN, "top_k": TOP_K, "embed_model": meta["embed_model"],
    "baseline": mb, "iterrag": mp,
    "samples": [{"gold": golds[i], "baseline": b_pred[i], "iterrag": p_pred[i]} for i in range(min(15, len(golds)))]},
    indent=2))
print(f"Wrote {out}")
