"""Partition CPU threads across worker threads.

The worker sweep (`results/serving/concurrency_sweep.json`) found throughput
*degrading* as the worker cap rose — X propto W^-0.59, with service time growing
super-linearly at S propto W^1.57. That is the signature of oversubscription, not
of a badly chosen cap: torch fans a single inference across every core, so W
workers each doing that is W-fold oversubscription, and the cost surfaces as
cache thrashing and context switching.

Three pools have to agree or the partitioning leaks:

- ``OMP_NUM_THREADS`` — read by OpenMP when the library loads, i.e. before
  ``import torch``. It therefore **cannot** be set from here; the launcher owns
  it (`make serve`, and the Phase 5 Dockerfile entrypoint). This module only
  reports whether it was set, so a mismatch is visible in the logs.
- ``torch.set_num_threads`` — intra-op pool, settable at runtime.
- ``faiss.omp_set_num_threads`` — FAISS runs its own OpenMP pool for dense
  retrieval, independent of torch's. Missing this leaves retrieval
  oversubscribed even when torch is partitioned.

No default is imposed. The right value is host-dependent (roughly cores/workers)
and baking one machine's answer in would overfit; derive it with `make tune`.
"""
import logging
import os
import sys
from typing import Any

logger = logging.getLogger(__name__)

# Module constants rather than inline literals so the precedence chain is
# testable without a container. This is the code path that silently
# oversubscribes when it goes wrong, so it needs unit coverage, not just an
# integration run that happens to exercise one branch.
CGROUP_V2_CPU_MAX = "/sys/fs/cgroup/cpu.max"
CGROUP_V1_QUOTA = "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"
CGROUP_V1_PERIOD = "/sys/fs/cgroup/cpu/cpu.cfs_period_us"


def cpu_allocation() -> tuple[float, str]:
    """How many cores this process may actually use, and where that came from.

    ``os.cpu_count()`` is the trap. Inside a container it reports the **node's**
    core count, not the pod's allocation — so on a 16-core node a pod requesting
    2 cores would size its thread pools for 16. That is the oversubscription this
    module exists to prevent, reintroduced by the environment.

    Precedence, most authoritative first:

    1. ``SERVE_CPU_ALLOCATION`` — set from the k8s Downward API
       (``resourceFieldRef: requests.cpu``). This is the only source that knows
       the *request* rather than the limit, which matters because the deployment
       deliberately sets no CPU limit: throttling a GIL-bound process that cannot
       saturate its allocation adds tail latency and protects nothing.
    2. cgroup quota — v2 ``cpu.max``, v1 ``cpu.cfs_quota_us``/``cfs_period_us``.
       Reads ``max``/``-1`` when unlimited, which is exactly the no-limit case,
       hence the Downward API taking priority.
    3. ``os.cpu_count()`` — last resort, and wrong under a cgroup quota.
    """
    env = os.environ.get("SERVE_CPU_ALLOCATION", "").strip()
    if env:
        try:
            v = float(env)
            if v > 0:
                return v, "SERVE_CPU_ALLOCATION"
        except ValueError:
            logger.warning("SERVE_CPU_ALLOCATION=%r is not a number; ignoring", env)

    try:  # cgroup v2
        raw = open(CGROUP_V2_CPU_MAX).read().split()
        if raw and raw[0] != "max":
            quota, period = float(raw[0]), float(raw[1])
            if quota > 0 and period > 0:
                return quota / period, "cgroup_v2_cpu_max"
    except OSError:
        pass

    try:  # cgroup v1
        quota = float(open(CGROUP_V1_QUOTA).read().strip())
        period = float(open(CGROUP_V1_PERIOD).read().strip())
        if quota > 0 and period > 0:
            return quota / period, "cgroup_v1_cfs_quota"
    except OSError:
        pass

    return float(os.cpu_count() or 1), "os.cpu_count (NOT cgroup-aware)"


def configure_threads() -> dict[str, Any]:
    """Apply SERVE_THREADS_PER_WORKER to the torch and FAISS pools.

    Returns a report of what was actually applied, including the OpenMP
    environment this process inherited, so a launcher that forgot to export
    OMP_NUM_THREADS is diagnosable from the startup log rather than from a
    confusing benchmark.
    """
    requested = os.environ.get("SERVE_THREADS_PER_WORKER", "").strip()
    cpus, cpu_source = cpu_allocation()
    report: dict[str, Any] = {
        "requested": requested or None,
        "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS"),
        "cpu_allocation": cpus,
        "cpu_allocation_source": cpu_source,
        # Kept alongside so a mismatch between the two is visible in the log:
        # if these differ, os.cpu_count() would have oversubscribed.
        "logical_cpus_unscoped": os.cpu_count(),
        "torch": None,
        "faiss": None,
    }

    if not requested:
        logger.info("thread partitioning not configured; using library defaults",
                    extra=report)
        return report

    try:
        n = max(1, int(requested))
    except ValueError:
        logger.warning("SERVE_THREADS_PER_WORKER=%r is not an integer; ignoring",
                       requested, extra=report)
        return report

    # NEVER import from here — only configure what is already loaded.
    #
    # torch and faiss-cpu each link their own libomp on macOS. Importing either
    # one from this function changes the process's OpenMP initialisation order
    # and trips "OMP: Error #15: Initializing libomp.dylib, but found
    # libomp.dylib already initialized", which kills the process at boot.
    # Measured: with SERVE_THREADS_PER_WORKER set, the server never became ready
    # under either import order (torch-then-faiss and faiss-then-torch both
    # died); with no import at all it starts cleanly. The documented workaround
    # KMP_DUPLICATE_LIB_OK=TRUE is explicitly unsafe — "may cause crashes or
    # silently produce incorrect results" — which is not acceptable underneath a
    # benchmark whose whole purpose is trustworthy numbers.
    #
    # So this runs *after* the Service build, by which point the normal import
    # chain has loaded both, and it only reaches them via sys.modules.
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            torch.set_num_threads(n)
            report["torch"] = torch.get_num_threads()
        except Exception:
            logger.debug("could not set torch thread count", exc_info=True)

    faiss = sys.modules.get("faiss")
    if faiss is not None:
        try:
            faiss.omp_set_num_threads(n)
            report["faiss"] = n
        except Exception:
            logger.debug("could not set faiss thread count", exc_info=True)

    if report["torch"] is None and report["faiss"] is None:
        logger.warning(
            "SERVE_THREADS_PER_WORKER set but neither torch nor faiss is "
            "imported yet; only OMP_NUM_THREADS from the launcher is in effect",
            extra=report,
        )

    if report["omp_num_threads_env"] != requested:
        # Not fatal, but worth shouting about: OpenMP already picked its pool
        # size at import, so torch's intra-op setting is only half the fix.
        logger.warning(
            "OMP_NUM_THREADS=%r does not match SERVE_THREADS_PER_WORKER=%r; "
            "OpenMP reads it at library load, so it must be exported by the "
            "launcher before Python starts",
            report["omp_num_threads_env"], requested, extra=report,
        )

    logger.info("thread partitioning applied", extra=report)
    return report
