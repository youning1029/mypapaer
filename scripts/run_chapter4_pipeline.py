from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str], dry_run: bool = False) -> None:
    print("\n$ " + " ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, cwd=ROOT, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run chapter 4 training, evaluation, and thesis asset export.")
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data" / "voicebank_demand")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--max-files", type=int, default=None, help="Limit test files for quick debugging only.")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    python = sys.executable
    device_args = ["--device", args.device] if args.device else []
    dataset_args = ["--dataset-root", str(args.dataset_root)]

    run([python, "dataset.py", *dataset_args, "--split", "train", "--check"], dry_run=args.dry_run)

    if not args.skip_train:
        run([python, "train.py", "--model", "crn", *dataset_args, "--epochs", str(args.epochs), *device_args], dry_run=args.dry_run)
        run([python, "train.py", "--model", "dccrn", *dataset_args, "--epochs", str(args.epochs), *device_args], dry_run=args.dry_run)

    eval_cmd = [
        python,
        "evaluate.py",
        *dataset_args,
        "--crn-checkpoint",
        str(ROOT / "checkpoints" / "crn_best.pt"),
        "--dccrn-checkpoint",
        str(ROOT / "checkpoints" / "dccrn_best.pt"),
        *device_args,
    ]
    if args.max_files is not None:
        eval_cmd += ["--max-files", str(args.max_files)]
    run(eval_cmd, dry_run=args.dry_run)
    run([python, "scripts/fill_chapter4_docx.py"], dry_run=args.dry_run)


if __name__ == "__main__":
    main()
