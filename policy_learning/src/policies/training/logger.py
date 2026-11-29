"""Experiment metric logger."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


class ExperimentLogger:
    """
    Logs metrics locally, with optional W&B mirroring.

    Local files:
      - metrics.jsonl: append-only records with all metrics for each log call.
      - metrics.csv: tabular view with dynamically expanded columns.
    """

    def __init__(
        self,
        *,
        enabled: bool,
        out_dir: Path,
        wandb_project: str,
        wandb_entity: str,
        wandb_run_name: str,
        run_config: dict[str, Any],
    ):
        self.enabled: bool = bool(enabled)
        self._wandb: Any = None
        self._run: Any = None
        self.out_dir: Path = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_jsonl_path = self.out_dir / "metrics.jsonl"
        self.metrics_csv_path = self.out_dir / "metrics.csv"
        self._records: list[dict[str, Any]] = []
        self._csv_fields: list[str] = ["step"]
        self._load_existing_metrics()

        if self.enabled:
            try:
                import wandb  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "W&B logging is enabled but `wandb` is not installed. "
                    "Install it (e.g. `pip install wandb`) or disable W&B."
                ) from exc
            self._wandb = wandb
            self._run = wandb.init(
                project=str(wandb_project),
                entity=(None if not wandb_entity else str(wandb_entity)),
                name=(None if not wandb_run_name else str(wandb_run_name)),
                config=run_config,
                dir=str(out_dir),
            )

    def log_metrics(self, metrics: dict[str, float], *, step: int) -> None:
        record: dict[str, Any] = {"step": int(step)}
        record.update({str(k): float(v) for k, v in metrics.items()})
        self._records.append(record)
        with self.metrics_jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
        self._write_metrics_csv(record)

        if self.enabled and self._wandb is not None:
            self._wandb.log(metrics, step=step)

    def save_loss_plot(self, filename: str = "loss_curves.png", *, y_max: float = 0.1) -> Path:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        train_steps: list[int] = []
        train_loss: list[float] = []
        val_steps: list[int] = []
        val_loss: list[float] = []

        for record in self._records:
            step = int(record["step"])
            if "train/loss_window" in record:
                train_steps.append(step)
                train_loss.append(float(record["train/loss_window"]))
            if "val/loss" in record:
                val_steps.append(step)
                val_loss.append(float(record["val/loss"]))

        out_path = self.out_dir / filename
        fig, ax = plt.subplots(figsize=(11, 6), dpi=160)
        if train_steps:
            ax.plot(train_steps, train_loss, label="train/loss_window", linewidth=1.8)
        if val_steps:
            ax.plot(val_steps, val_loss, label="val/loss", marker="o", linewidth=1.8, markersize=4)
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.set_ylim(0.0, float(y_max))
        ax.set_title("Loss Curves")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        return out_path

    def save_action_error_plot(self, filename: str = "action_error_curves.png") -> Path:
        """Plot the open-loop action error (val/mae_raw, val/mse_raw) vs step.

        Companion to save_loss_plot: the flow loss is the training objective,
        while this is the actual generated-action error on the val set (real units).
        """
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        steps: list[int] = []
        mae_raw: list[float] = []
        mse_raw: list[float] = []
        for record in self._records:
            if "val/mae_raw" in record:
                steps.append(int(record["step"]))
                mae_raw.append(float(record["val/mae_raw"]))
                mse_raw.append(float(record.get("val/mse_raw", float("nan"))))

        out_path = self.out_dir / filename
        fig, ax = plt.subplots(figsize=(11, 6), dpi=160)
        handles = []
        if steps:
            handles += ax.plot(steps, mae_raw, color="tab:blue", linewidth=1.8, marker="o",
                               markersize=3, label="val/mae_raw (action error, raw units)")
            ax.set_ylabel("MAE (raw)", color="tab:blue")
            ax.tick_params(axis="y", labelcolor="tab:blue")
            ax2 = ax.twinx()
            handles += ax2.plot(steps, mse_raw, color="tab:red", linewidth=1.2, alpha=0.7, label="val/mse_raw")
            ax2.set_ylabel("MSE (raw)", color="tab:red")
            ax2.tick_params(axis="y", labelcolor="tab:red")
            ax.legend(handles, [h.get_label() for h in handles], loc="upper right")
        ax.set_xlabel("Step")
        ax.set_title("Action Error (open-loop, val set)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        return out_path

    def _write_metrics_csv(self, record: dict[str, Any]) -> None:
        for key in record:
            if key not in self._csv_fields:
                self._csv_fields.append(key)

        # Rewriting keeps the header in sync when validation metrics introduce
        # new columns after earlier train-only rows.
        with self.metrics_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._csv_fields)
            writer.writeheader()
            writer.writerows(self._records)

    def _load_existing_metrics(self) -> None:
        if not self.metrics_jsonl_path.exists():
            return
        for line in self.metrics_jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            self._records.append(record)
            for key in record:
                if key not in self._csv_fields:
                    self._csv_fields.append(key)

    def log_images(self, images: dict[str, Path], *, step: int) -> None:
        if not (self.enabled and self._wandb is not None):
            return
        payload = {k: self._wandb.Image(str(v)) for k, v in images.items()}
        self._wandb.log(payload, step=step)

    def close(self) -> None:
        if self._run is not None:
            self._run.finish()
