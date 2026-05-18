from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str], dry_run: bool = False) -> None:
    print("\n$ " + " ".join(str(item) for item in command))
    if not dry_run:
        subprocess.run(command, cwd=ROOT, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train, infer, and evaluate one CRN-light candidate against the historical full DCCRN outputs."
    )
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data" / "voicebank_demand")
    parser.add_argument("--base-channels", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=str, default="1e-3")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=str, default="0.0003")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dccrn-output", type=Path, default=ROOT / "outputs" / "dccrn")
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-infer", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    python = sys.executable
    tag = f"{args.base_channels}_{args.hidden_size}"

    checkpoint_dir = ROOT / f"checkpoints_crn_light_{tag}"
    checkpoint_path = checkpoint_dir / "crn_best.pt"
    log_dir = ROOT / "outputs" / f"training_logs_crn_light_{tag}"
    crn_output_dir = ROOT / "outputs" / f"crn_light_{tag}"
    evaluation_dir = ROOT / "outputs" / f"evaluation_crn_light_{tag}_vs_dccrn"

    if not args.dccrn_output.exists():
        raise FileNotFoundError(f"Historical DCCRN output directory does not exist: {args.dccrn_output}")

    if not args.skip_train:
        train_cmd = [
            python,
            "train.py",
            "--model",
            "crn",
            "--dataset-root",
            str(args.dataset_root),
            "--crn-base-channels",
            str(args.base_channels),
            "--crn-hidden-size",
            str(args.hidden_size),
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--learning-rate",
            str(args.learning_rate),
            "--patience",
            str(args.patience),
            "--min-delta",
            str(args.min_delta),
            "--checkpoint-dir",
            str(checkpoint_dir),
            "--log-dir",
            str(log_dir),
        ]
        if args.device:
            train_cmd += ["--device", args.device]
        run(train_cmd, args.dry_run)

    if not args.skip_infer:
        infer_cmd = [
            python,
            "infer.py",
            "--model",
            "crn",
            "--dataset-root",
            str(args.dataset_root),
            "--checkpoint",
            str(checkpoint_path),
            "--output-dir",
            str(crn_output_dir),
        ]
        if args.device:
            infer_cmd += ["--device", args.device]
        if args.max_files is not None:
            infer_cmd += ["--max-files", str(args.max_files)]
        run(infer_cmd, args.dry_run)

    evaluate_cmd = [
        python,
        "evaluate.py",
        "--methods",
        "noisy",
        "ss",
        "wf",
        "crn",
        "dccrn",
        "--outputs-dir",
        str(ROOT / "outputs"),
        "--method-output",
        f"crn={crn_output_dir}",
        "--method-output",
        f"dccrn={args.dccrn_output}",
        "--reference-method",
        "dccrn",
        "--require-all-methods",
        "--output-dir",
        str(evaluation_dir),
        "--no-dnsmos",
    ]
    if args.max_files is not None:
        evaluate_cmd += ["--max-files", str(args.max_files)]
    run(evaluate_cmd, args.dry_run)

    print(f"\n[done] Candidate CRN-light {tag} evaluation directory: {evaluation_dir}")


if __name__ == "__main__":
    main()
