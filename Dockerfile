# Multi-stage build for the IterRAG serving layer.
#
# No `# syntax=` directive on purpose. It makes BuildKit fetch a frontend image
# from Docker Hub on every build, which is a network dependency this file does
# not need — nothing here uses syntax-v1-only features. A CI run already failed
# on exactly that fetch timing out while the build itself was fine.
#
# Sizing decisions come from results/serving/gil_probe.json rather than from
# convention. The measured bottleneck is the GIL, not cores: at constant total
# worker threads, redistributing them across *processes* takes throughput from
# 0.96 to 3.43 rps. So the deployment scales by processes — and because
# per-process RSS makes N pods x 1 process no more expensive than 1 pod x N
# processes, this image runs **one process** and k8s scales replicas.
# See deploy/README.md.

# ---------------------------------------------------------------- builder ---
FROM python:3.12-slim AS builder

# Build toolchain lives here and never reaches the runtime image.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY pyproject.toml constraints.txt README.md LICENSE ./
COPY src ./src

# A venv, so the runtime stage copies one self-contained tree.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# torch FIRST, from the CPU-only index. This is not an optimisation, it is a
# correctness-of-size fix: on linux the default PyPI torch wheel drags in the
# CUDA stack — nvidia_cudnn_cu13 alone is 444 MB, plus cuda_toolkit and friends,
# none of which a CPU-only serving image can use. macOS torch has no CUDA
# variant, so constraints.txt (a darwin freeze) gives no hint that this happens.
# Both image sizes are recorded in deploy/README.md from an actual build.
#
# Installing it up front means the ".[serve]" resolve below finds torch already
# satisfied and never reaches for the CUDA build.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        "torch==2.13.0+cpu"

# constraints.txt is the darwin-arm64 freeze from `make constraints`. Applying it
# means a pin with no linux wheel fails loudly here rather than silently
# resolving to something else at runtime. torch is excluded from it because the
# +cpu local version identifier cannot match a bare `torch==2.13.0` pin.
RUN grep -v '^torch==' constraints.txt > /tmp/constraints-nocuda.txt \
    && pip install --no-cache-dir ".[serve]" -c /tmp/constraints-nocuda.txt

# The linux/CPU closure, resolved rather than hand-written. Because CPU torch was
# installed first, the nvidia-* packages simply never enter the resolution — so
# this file needs no `+cpu` local version identifiers, which pip handles poorly
# in constraints. Extract with:
#   docker run --rm --entrypoint cat IMAGE /opt/venv/constraints-linux-cpu.txt
RUN pip freeze --exclude-editable > /opt/venv/constraints-linux-cpu.txt

# Pre-warm the model cache so a cold pod does not need network to become ready.
# Without this, startupProbe has to cover an unbounded download.
ENV HF_HOME=/opt/hf
RUN python -c "\
from transformers import AutoTokenizer, T5ForConditionalGeneration; \
from sentence_transformers import SentenceTransformer; \
AutoTokenizer.from_pretrained('t5-small'); \
T5ForConditionalGeneration.from_pretrained('t5-small'); \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')" \
    && find /opt/hf \( -name '*.h5' -o -name '*.msgpack' -o -name '*.onnx' \) -delete

# ---------------------------------------------------------------- runtime ---
FROM python:3.12-slim AS runtime

# curl only, for HEALTHCHECK. No compiler, no headers.
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin iterrag

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=iterrag:iterrag /opt/hf /opt/hf
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app
COPY --chown=iterrag:iterrag src ./src
COPY --chown=iterrag:iterrag deploy/fixtures ./deploy/fixtures

# OpenMP reads OMP_NUM_THREADS when the library loads — before Python imports
# torch — so it must be in the environment, not set from application code.
# Pinning it is not cosmetic: 6 of 6 paired comparisons favour pinned over
# library-default (sign test p=0.016). src/serving/threads.py additionally sizes
# the torch and FAISS pools, reaching them via sys.modules only; importing
# either from that path aborts the process on a duplicate libomp.
ENV OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    SERVE_THREADS_PER_WORKER=2 \
    SERVE_MAX_CONCURRENCY=2 \
    SERVE_GENERATOR=mock \
    SERVE_PLANNER=t5-small \
    SERVE_DEV_PATH=/app/deploy/fixtures/hotpotqa_dev_sample.json \
    SERVE_REQUEST_LOG=/tmp/requests.jsonl \
    SERVE_DRAIN_TIMEOUT_S=30 \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER iterrag
EXPOSE 8000

# /livez, not /readyz: a liveness check that fails during model load would
# restart-loop the container before it ever finished starting. Readiness is k8s's
# job and is wired to /readyz in deploy/k8s.
HEALTHCHECK --interval=15s --timeout=3s --start-period=180s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/livez || exit 1

# Exec form, no shell wrapper: uvicorn must be PID 1 so it receives SIGTERM
# directly. A shell wrapper would swallow it and the drain would never run.
# --timeout-graceful-shutdown is what actually bounds the drain; uvicorn holds
# in-flight requests open before lifespan shutdown, so a lifespan wait loop
# cannot do it.
ENTRYPOINT ["python", "-m", "uvicorn", "src.serving.app:app", \
            "--host", "0.0.0.0", "--port", "8000", \
            "--timeout-graceful-shutdown", "30", \
            "--log-level", "warning"]
