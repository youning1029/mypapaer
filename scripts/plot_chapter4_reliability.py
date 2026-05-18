from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DEFAULT_CONFIG, ensure_directory

plt.rcParams["font.sans-serif"] = ["SimSun", "Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def to_float(value: str | None) -> float:
    if value in {None, "", "N/A"}:
        return float("nan")
    return float(value)


def plot_phase_loss(log_rows: list[dict[str, str]], output_path: Path) -> None:
    epochs = np.asarray([int(row["epoch"]) for row in log_rows], dtype=np.int32)
    train_loss = np.asarray([to_float(row["train_total_loss"]) for row in log_rows], dtype=np.float32)
    valid_loss = np.asarray([to_float(row["valid_total_loss"]) for row in log_rows], dtype=np.float32)
    phases = [row.get("phase", "") for row in log_rows]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(epochs, train_loss, color="black", linewidth=1.4, label="Train loss")
    ax.plot(epochs, valid_loss, color="black", linewidth=1.4, linestyle="--", label="Valid loss")

    phase1_epochs = [epoch for epoch, phase in zip(epochs, phases) if phase == "phase1"]
    if phase1_epochs:
        boundary = max(phase1_epochs) + 0.5
        ax.axvline(boundary, color="0.45", linewidth=1.0, linestyle=":")
        ax.text(boundary + 0.3, np.nanmax(valid_loss), "Phase2", fontsize=9, va="top")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle=":", linewidth=0.6, color="0.75")
    ax.legend(frameon=False)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_quality_curve(log_rows: list[dict[str, str]], output_path: Path) -> None:
    epochs = np.asarray([int(row["epoch"]) for row in log_rows], dtype=np.int32)
    q_values = np.asarray([to_float(row.get("quality_score")) for row in log_rows], dtype=np.float32)
    saved = np.asarray([int(row.get("saved_checkpoint", "0") or 0) for row in log_rows], dtype=np.int32)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(epochs, q_values, color="black", linewidth=1.4, label="Validation Q")
    if np.any(saved == 1):
        ax.scatter(epochs[saved == 1], q_values[saved == 1], color="black", marker="o", s=20, label="Saved checkpoint")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Q score")
    ax.grid(True, linestyle=":", linewidth=0.6, color="0.75")
    ax.legend(frameon=False)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_overall_q(metric_rows: list[dict[str, str]], output_path: Path) -> None:
    methods = [row["方法"] for row in metric_rows]
    q_values = [to_float(row.get("Q")) for row in metric_rows]
    x = np.arange(len(methods))

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(x, q_values, color="0.78", edgecolor="black", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=20, ha="right")
    ax.set_ylabel("Q score")
    ax.grid(axis="y", linestyle=":", linewidth=0.6, color="0.75")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_delta(delta_rows: list[dict[str, str]], output_path: Path) -> None:
    rows = [row for row in delta_rows if row.get("场景") == "完整测试集" or to_float(row.get("样本数")) >= 80]
    labels = [row["场景"] for row in rows]
    delta_q = [to_float(row.get("ΔQ")) for row in rows]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.bar(x, delta_q, color="0.78", edgecolor="black", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("DCCRN - CRN (Q)")
    ax.grid(axis="y", linestyle=":", linewidth=0.6, color="0.75")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate chapter 4 reliability and metric figures.")
    parser.add_argument(
        "--training-log",
        type=str,
        default=str(DEFAULT_CONFIG.paths.outputs_root / "training_logs_smoke" / "dccrn_training_log.csv"),
    )
    parser.add_argument(
        "--evaluation-dir",
        type=str,
        default=str(DEFAULT_CONFIG.paths.outputs_root / "evaluation_teacher_target"),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_CONFIG.paths.outputs_root / "evaluation_teacher_target"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = ensure_directory(Path(args.output_dir))
    log_rows = read_rows(Path(args.training_log))
    metric_rows = read_rows(Path(args.evaluation_dir) / "tab_4_1_metrics.csv")
    delta_rows = read_rows(Path(args.evaluation_dir) / "tab_4_3_dccrn_crn_improvement.csv")

    plot_phase_loss(log_rows, output_dir / "fig_4_4_dccrn_phase_loss_curve.png")
    plot_quality_curve(log_rows, output_dir / "fig_4_5_dccrn_quality_score_curve.png")
    plot_overall_q(metric_rows, output_dir / "fig_4_6_overall_q_score.png")
    plot_delta(delta_rows, output_dir / "fig_4_7_dccrn_crn_delta_q.png")
    print(f"Chapter 4 figures saved to {output_dir}")


if __name__ == "__main__":
    main()
