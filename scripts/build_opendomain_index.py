"""Build a FAISS index over the BeIR/hotpotqa open-domain corpus (~5.2M passages).

This is the one-time, GPU-heavy step that turns the distractor task into the
full open-domain setting (retrieve from all of Wikipedia, like PRISM/IRCoT).
Embeds title+text with a strong retriever (bge-large) and writes an IVF index
plus a row-aligned titles array (FAISS id i == corpus row i).

Outputs (under --out):
  index.faiss          IVF index (inner-product over normalized embeddings)
  titles.npy           object array of passage titles, aligned to FAISS ids
  meta.json            {dim, n, embed_model, nlist, nprobe}

Usage: python3 scripts/build_opendomain_index.py [EMBED_MODEL] [OUT_DIR]
"""
import json
import sys
from pathlib import Path

import faiss
import numpy as np
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer

EMBED = sys.argv[1] if len(sys.argv) > 1 else "BAAI/bge-large-en-v1.5"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "data/opendomain/hotpotqa")
OUT.mkdir(parents=True, exist_ok=True)
HF = Path.home() / ".cache/huggingface"  # overridden by HF_HOME in env normally

# Locate the BeIR corpus parquet in the HF datasets cache.
import glob  # noqa: E402
import os  # noqa: E402

hf_home = os.environ.get("HF_HOME", str(HF))
cands = glob.glob(f"{hf_home}/**/BeIR*hotpotqa*/**/corpus*.parquet", recursive=True) \
    or glob.glob(f"{hf_home}/**/datasets--BeIR--hotpotqa/**/*.parquet", recursive=True)
corpus_pq = next((c for c in cands if "corpus" in c.lower()), cands[0] if cands else None)
assert corpus_pq, f"BeIR corpus parquet not found under {hf_home}"
print(f"corpus parquet: {corpus_pq}", flush=True)

tbl = pq.read_table(corpus_pq, columns=["title", "text"])
titles = tbl.column("title").to_pylist()
texts = tbl.column("text").to_pylist()
n = len(titles)
print(f"loaded {n} passages", flush=True)

model = SentenceTransformer(EMBED, device="cuda")
model = model.half()  # fp16 inference ~2-3x faster on H200; recall unaffected
dim = model.get_sentence_embedding_dimension()
print(f"embed model {EMBED} dim={dim} (fp16)", flush=True)

# Embed title + text (helps title-level recall on HotpotQA).
to_embed = [f"{t}. {x}" if t else x for t, x in zip(titles, texts, strict=False)]
emb = np.zeros((n, dim), dtype=np.float32)
B = 16384
for i in range(0, n, B):
    chunk = to_embed[i:i + B]
    v = model.encode(chunk, batch_size=512, normalize_embeddings=True,
                     show_progress_bar=False, convert_to_numpy=True)
    emb[i:i + len(chunk)] = v.astype(np.float32)
    if (i // B) % 10 == 0:
        print(f"  embedded {min(i + B, n)}/{n}", flush=True)

nlist = 4096
quantizer = faiss.IndexFlatIP(dim)
index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
train_sample = emb[np.random.choice(n, min(300_000, n), replace=False)]
print("training IVF...", flush=True)
index.train(train_sample)
index.add(emb)
index.nprobe = 64

faiss.write_index(index, str(OUT / "index.faiss"))
np.save(OUT / "titles.npy", np.array(titles, dtype=object))
(OUT / "meta.json").write_text(json.dumps(
    {"dim": dim, "n": n, "embed_model": EMBED, "nlist": nlist, "nprobe": 64}))
print(f"wrote index to {OUT} (n={n}, dim={dim})", flush=True)
