import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class Reporter:
    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def report(
        self,
        experiment_name: str,
        dataset_name: str,
        metrics: Dict[str, float],
        latency: Dict[str, Dict[str, float]],
    ) -> str:
        report_lines = [
            f"Experiment: {experiment_name}",
            f"Dataset: {dataset_name}",
            "-" * 50,
            "Answer Quality:",
        ]

        for key in ("em", "f1", "supporting_facts_em"):
            if key in metrics:
                report_lines.append(f"  {key}: {metrics[key]:.4f}")

        for key in ("recall@5", "recall@10"):
            if key in metrics:
                report_lines.append(f"  {key}: {metrics[key]:.4f}")

        report_lines.extend(["", "Latency (ms):"])
        for phase, stats in latency.items():
            report_lines.append(
                f"  {phase}: "
                f"mean={stats['mean']:.1f}, "
                f"p50={stats['p50']:.1f}, "
                f"p95={stats['p95']:.1f}"
            )

        report = "\n".join(report_lines)
        logger.info("\n%s", report)

        result = {
            "experiment": experiment_name,
            "dataset": dataset_name,
            "metrics": metrics,
            "latency": latency,
        }
        run_id = os.environ.get("SLURM_JOB_ID") or datetime.now().strftime(
            "%Y%m%dT%H%M%S"
        )
        timestamped_path = (
            self.output_dir
            / f"{experiment_name}_{dataset_name}_{run_id}.json"
        )
        with open(timestamped_path, "w") as f:
            json.dump(result, f, indent=2)

        latest_path = (
            self.output_dir
            / f"{experiment_name}_{dataset_name}_results.json"
        )
        with open(latest_path, "w") as f:
            json.dump(result, f, indent=2)

        return report

    def compare(
        self, results: List[Dict[str, Any]]
    ) -> str:
        lines = ["Comparison Report", "=" * 60]
        # BUG (pre-existing, deliberately not fixed here): `header` is built but
        # never appended to `lines`, so compare() emits a headerless table. The
        # fix is `lines.append(header)`, but that changes the output of a
        # research-side reporter and this commit is packaging-only. Flagged for
        # a separate decision rather than silently altering report output.
        header = f"{'System':<20} {'EM':>8} {'F1':>8} {'Dataset':>15}"  # noqa: F841

        for r in results:
            exp = r.get("experiment", "?")
            ds = r.get("dataset", "?")
            m = r.get("metrics", {})
            lines.append(
                f"{exp:<20} {m.get('em', 0):>8.4f} "
                f"{m.get('f1', 0):>8.4f} {ds:>15}"
            )

        return "\n".join(lines)
