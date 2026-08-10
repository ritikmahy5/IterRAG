"""Tests for CPU-allocation detection and thread pinning.

This is the code path that silently oversubscribes when it goes wrong, and its
failure mode is a slow service rather than an error — so it needs unit coverage
rather than an integration run that happens to take one branch.

Two behaviours are load-bearing:

- **`os.cpu_count()` must be last resort.** In a container it reports the node's
  cores, not the pod's allocation, so preferring it would size thread pools for a
  16-core node when the pod asked for 2.
- **`configure_threads()` must never import torch or faiss.** Doing so changes
  the process's OpenMP initialisation order and aborts at boot with
  `OMP: Error #15`. That was measured, not theorised.
"""
import sys
import types

import pytest

from src.serving import threads as th


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch):
    for var in ("SERVE_CPU_ALLOCATION", "SERVE_THREADS_PER_WORKER", "OMP_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    # Point cgroup paths at somewhere guaranteed absent unless a test says
    # otherwise, so the host's real cgroup files cannot leak into results.
    monkeypatch.setattr(th, "CGROUP_V2_CPU_MAX", "/nonexistent/cpu.max")
    monkeypatch.setattr(th, "CGROUP_V1_QUOTA", "/nonexistent/quota")
    monkeypatch.setattr(th, "CGROUP_V1_PERIOD", "/nonexistent/period")


# ---------------------------------------------------------------------------
# cpu_allocation precedence
# ---------------------------------------------------------------------------
def test_downward_api_value_wins(monkeypatch):
    monkeypatch.setenv("SERVE_CPU_ALLOCATION", "2")
    cpus, source = th.cpu_allocation()
    assert cpus == 2.0
    assert source == "SERVE_CPU_ALLOCATION"


def test_downward_api_beats_cgroup(monkeypatch, tmp_path):
    """The Downward API knows the *request*; cgroup only knows the limit, and
    the deployment deliberately sets no CPU limit."""
    cg = tmp_path / "cpu.max"
    cg.write_text("400000 100000")          # cgroup would say 4 cores
    monkeypatch.setattr(th, "CGROUP_V2_CPU_MAX", str(cg))
    monkeypatch.setenv("SERVE_CPU_ALLOCATION", "2")
    assert th.cpu_allocation() == (2.0, "SERVE_CPU_ALLOCATION")


@pytest.mark.parametrize("bad", ["", "   ", "not-a-number", "0", "-1"])
def test_unusable_downward_api_value_falls_through(monkeypatch, bad):
    monkeypatch.setenv("SERVE_CPU_ALLOCATION", bad)
    _, source = th.cpu_allocation()
    assert source != "SERVE_CPU_ALLOCATION"


def test_cgroup_v2_quota_is_read(monkeypatch, tmp_path):
    cg = tmp_path / "cpu.max"
    cg.write_text("250000 100000")           # 2.5 cores
    monkeypatch.setattr(th, "CGROUP_V2_CPU_MAX", str(cg))
    assert th.cpu_allocation() == (2.5, "cgroup_v2_cpu_max")


def test_cgroup_v2_max_means_unlimited_and_falls_through(monkeypatch, tmp_path):
    """`max` is exactly the no-CPU-limit case this deployment runs in."""
    cg = tmp_path / "cpu.max"
    cg.write_text("max 100000")
    monkeypatch.setattr(th, "CGROUP_V2_CPU_MAX", str(cg))
    _, source = th.cpu_allocation()
    assert source != "cgroup_v2_cpu_max"


def test_cgroup_v1_quota_is_read(monkeypatch, tmp_path):
    q, p = tmp_path / "quota", tmp_path / "period"
    q.write_text("150000")
    p.write_text("100000")                   # 1.5 cores
    monkeypatch.setattr(th, "CGROUP_V1_QUOTA", str(q))
    monkeypatch.setattr(th, "CGROUP_V1_PERIOD", str(p))
    assert th.cpu_allocation() == (1.5, "cgroup_v1_cfs_quota")


def test_last_resort_is_labelled_as_not_cgroup_aware():
    """The fallback must announce itself — a silent node-wide count is the bug."""
    cpus, source = th.cpu_allocation()
    assert cpus >= 1
    assert "NOT cgroup-aware" in source


# ---------------------------------------------------------------------------
# configure_threads
# ---------------------------------------------------------------------------
def test_no_request_leaves_libraries_alone():
    report = th.configure_threads()
    assert report["requested"] is None
    assert report["torch"] is None and report["faiss"] is None


def test_non_integer_request_is_ignored_not_raised(monkeypatch):
    monkeypatch.setenv("SERVE_THREADS_PER_WORKER", "two")
    report = th.configure_threads()          # must not raise
    assert report["torch"] is None


def test_never_imports_torch_or_faiss(monkeypatch):
    """Regression: importing either from this path changes the OpenMP init order
    and aborts the process at boot with a duplicate-libomp error."""
    monkeypatch.setenv("SERVE_THREADS_PER_WORKER", "2")
    for name in ("torch", "faiss"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) \
        else __builtins__.__import__

    def guard(name, *a, **kw):
        assert not (name == "torch" or name == "faiss" or
                    name.startswith(("torch.", "faiss."))), \
            f"configure_threads() imported {name!r} — this aborts at boot"
        return real_import(name, *a, **kw)

    monkeypatch.setattr("builtins.__import__", guard)
    report = th.configure_threads()
    # Neither was loaded, so neither could be configured — and that is reported
    # rather than silently passing.
    assert report["torch"] is None and report["faiss"] is None


def test_applies_to_already_imported_modules(monkeypatch):
    calls = {}

    fake_torch = types.SimpleNamespace(
        set_num_threads=lambda n: calls.__setitem__("torch", n),
        get_num_threads=lambda: calls.get("torch"),
    )
    fake_faiss = types.SimpleNamespace(
        omp_set_num_threads=lambda n: calls.__setitem__("faiss", n),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "faiss", fake_faiss)
    monkeypatch.setenv("SERVE_THREADS_PER_WORKER", "3")
    monkeypatch.setenv("OMP_NUM_THREADS", "3")

    report = th.configure_threads()
    assert calls == {"torch": 3, "faiss": 3}
    assert report["torch"] == 3
    assert report["faiss"] == 3


def test_request_below_one_is_clamped(monkeypatch):
    calls = {}
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        set_num_threads=lambda n: calls.__setitem__("torch", n),
        get_num_threads=lambda: calls.get("torch")))
    monkeypatch.delitem(sys.modules, "faiss", raising=False)
    monkeypatch.setenv("SERVE_THREADS_PER_WORKER", "0")
    th.configure_threads()
    assert calls["torch"] == 1


def test_report_exposes_allocation_and_unscoped_count(monkeypatch):
    """Both numbers are recorded so a silent fallback is visible in the log."""
    monkeypatch.setenv("SERVE_CPU_ALLOCATION", "2")
    report = th.configure_threads()
    assert report["cpu_allocation"] == 2.0
    assert report["cpu_allocation_source"] == "SERVE_CPU_ALLOCATION"
    assert report["logical_cpus_unscoped"] >= 1
