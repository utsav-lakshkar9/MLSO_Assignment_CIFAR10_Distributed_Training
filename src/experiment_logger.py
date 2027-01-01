"""Persistent experiment logging and reproducibility utilities."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml

from src.utils import get_git_info, get_system_info


def generate_run_id() -> str:
    """Generate a unique experiment identifier."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}_{uuid4().hex[:8]}"


def write_json(
    path: Path,
    content: Any,
) -> None:
    """Write structured JSON using atomic file replacement."""
    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(
        json.dumps(
            content,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    temporary.replace(path)


class ExperimentLogger:
    """Persist experiment configuration, metrics and summaries."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        experiment_type: str = "baseline",
        smoke_test: bool = False,
    ):
        """Initialize an independent experiment directory."""
        if experiment_type not in {"baseline", "distributed"}:
            raise ValueError("Unsupported experiment type.")

        git_info = get_git_info()

        self.run_id = generate_run_id()

        self.run_dir = (
            Path(config["output"]["results_dir"]) / experiment_type / self.run_id
        )

        self.run_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        self.history: list[dict[str, Any]] = []

        self.final_test_metrics: dict[str, Any] | None = None
        self.test_history: list[dict[str, Any]] = []

        self.metadata = {
            "run_id": self.run_id,
            "experiment_type": experiment_type,
            "smoke_test": smoke_test,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "running",
            "git": git_info,
        }

        (self.run_dir / "config.yaml").write_text(
            yaml.safe_dump(
                config,
                sort_keys=False,
            ),
            encoding="utf-8",
        )

        write_json(
            self.run_dir / "system_info.json",
            get_system_info(),
        )

        write_json(
            self.run_dir / "summary.json",
            self.metadata,
        )

    def log_epoch(
        self,
        metrics: dict[str, Any],
    ) -> None:
        """Persist epoch metrics in JSON and CSV formats."""
        candidate_history = [
            *self.history,
            dict(metrics),
        ]

        write_json(
            self.run_dir / "metrics.json",
            candidate_history,
        )

        self._write_csv(candidate_history)

        self.history = candidate_history

    def _write_csv(
        self,
        history: list[dict[str, Any]],
    ) -> None:
        """Write accumulated metrics as a CSV table."""
        fieldnames = list(dict.fromkeys(key for metrics in history for key in metrics))

        destination = self.run_dir / "metrics.csv"
        temporary = destination.with_suffix(".csv.tmp")

        with temporary.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")

            writer.writeheader()
            writer.writerows(history)

        temporary.replace(destination)

    def log_test_evaluation(
        self,
        metrics: dict[str, Any],
    ) -> None:
        """Persist scheduled official test evaluation history."""
        candidate_history = [
            *self.test_history,
            dict(metrics),
        ]

        write_json(
            self.run_dir / "test_history.json",
            candidate_history,
        )

        self.test_history = candidate_history

    def log_final_test(
        self,
        metrics: dict[str, Any],
    ) -> None:
        """Persist final official test evaluation metrics."""
        write_json(
            self.run_dir / "test_metrics.json",
            metrics,
        )

        self.final_test_metrics = dict(metrics)

    def finalize(
        self,
        *,
        elapsed_time_seconds: float,
        status: str = "completed",
    ) -> None:
        """Write the final experiment summary."""
        summary = {
            **self.metadata,
            "status": status,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_runtime_seconds": elapsed_time_seconds,
            "epochs_completed": len(self.history),
            "final_metrics": (self.history[-1] if self.history else None),
        }

        if self.test_history:
            summary["test_evaluations_completed"] = len(self.test_history)

        if self.final_test_metrics is not None:
            summary["final_test_metrics"] = self.final_test_metrics

        write_json(
            self.run_dir / "summary.json",
            summary,
        )
