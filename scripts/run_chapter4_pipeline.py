from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path


# 这个脚本应放在 scripts 文件夹下。
# 当前路径为 E:/mypaper/scripts/run_chapter4_pipeline.py 时，
# parents[1] 正好是项目根目录 E:/mypaper。
ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str], dry_run: bool = False) -> None:
    """
    执行一条命令。

    dry_run=True 时只打印命令，不真正执行，
    适合先检查命令是否正确。
    """
    print("\n$ " + " ".join(str(x) for x in cmd))

    if not dry_run:
        subprocess.run(cmd, cwd=ROOT, check=True)


def remove_if_exists(path: Path) -> None:
    """
    如果文件或目录存在，就删除。

    用于清理旧 checkpoint 和旧评估结果，
    防止论文里误用旧实验数据。
    """
    if path.is_file():
        path.unlink()
        print(f"[clean] removed file: {path}")

    elif path.is_dir():
        shutil.rmtree(path)
        print(f"[clean] removed dir: {path}")


def check_exists(path: Path, name: str) -> None:
    """
    检查指定文件是否存在。
    """
    if not path.exists():
        raise FileNotFoundError(f"Missing {name}: {path}")


def print_file_info(path: Path, name: str) -> None:
    """
    打印文件大小和修改时间。

    用于确认 checkpoint 和结果文件是不是新生成的。
    """
    check_exists(path, name)

    stat = path.stat()
    mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime))

    print(f"[ok] {name}: {path}")
    print(f"     size={stat.st_size / 1024 / 1024:.2f} MB, modified={mtime}")


def parse_args() -> argparse.Namespace:
    """
    解析第4章实验流水线参数。

    你也可以不用这个脚本，直接手动运行：
    dataset.py -> train.py -> evaluate.py
    """
    parser = argparse.ArgumentParser(
        description="Run chapter 4 pipeline: dataset check, training, inference, evaluation, and optional docx filling."
    )

    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=ROOT / "data" / "voicebank_demand",
        help="VoiceBank+DEMAND dataset root.",
    )

    parser.add_argument("--device", type=str, default=None)

    # CRN 和 DCCRN 分开设置 epoch。
    parser.add_argument("--crn-epochs", type=int, default=40)
    parser.add_argument("--dccrn-epochs", type=int, default=100)

    # 4GB 显存下的稳妥默认值。
    parser.add_argument("--crn-batch-size", type=int, default=8)
    parser.add_argument("--dccrn-batch-size", type=int, default=2)

    # CRN 和 DCCRN 使用不同学习率。
    parser.add_argument("--crn-lr", type=str, default="1e-3")
    parser.add_argument("--dccrn-lr", type=str, default="1e-4")

    # 早停设置：
    # CRN 相对小，patience=10 足够；
    # DCCRN 更复杂，默认给更长观察窗口。
    parser.add_argument("--crn-patience", type=int, default=10)
    parser.add_argument("--dccrn-patience", type=int, default=18)

    # 最小改善幅度：
    # DCCRN 验证损失波动更细，默认使用较小阈值。
    parser.add_argument("--min-delta", type=str, default="0.0003")

    parser.add_argument("--skip-crn-train", action="store_true")
    parser.add_argument("--skip-dccrn-train", action="store_true")
    parser.add_argument("--skip-fill-docx", action="store_true")

    # 调试用，正式论文不要用 max-files 结果。
    parser.add_argument("--max-files", type=int, default=None)

    # 是否清理旧结果。
    parser.add_argument("--clean", action="store_true")

    # 只打印命令，不真正执行。
    parser.add_argument("--dry-run", action="store_true")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    python = sys.executable

    dataset_root = args.dataset_root

    checkpoints_dir = ROOT / "checkpoints"
    eval_dir = ROOT / "outputs" / "evaluation"
    logs_dir = ROOT / "outputs" / "training_logs"

    crn_ckpt = checkpoints_dir / "crn_best.pt"
    dccrn_ckpt = checkpoints_dir / "dccrn_best.pt"

    # 可选：清理旧模型和旧评估结果。
    if args.clean and not args.dry_run:
        remove_if_exists(crn_ckpt)
        remove_if_exists(dccrn_ckpt)
        remove_if_exists(eval_dir)
        remove_if_exists(logs_dir)
        for method in ["ss", "wf", "crn", "dccrn"]:
            remove_if_exists(ROOT / "outputs" / method)

    print("=" * 80)
    print("[1/6] Dataset check")
    print("=" * 80)

    run(
        [
            python,
            "dataset.py",
            "--dataset-root",
            str(dataset_root),
            "--split",
            "train",
            "--check",
        ],
        dry_run=args.dry_run,
    )

    print("=" * 80)
    print("[2/6] Train CRN")
    print("=" * 80)

    if args.skip_crn_train:
        print("[skip] CRN training skipped.")
    else:
        crn_cmd = [
            python,
            "train.py",
            "--model",
            "crn",
            "--dataset-root",
            str(dataset_root),
            "--epochs",
            str(args.crn_epochs),
            "--learning-rate",
            str(args.crn_lr),
            "--batch-size",
            str(args.crn_batch_size),
            "--patience",
            str(args.crn_patience),
            "--min-delta",
            str(args.min_delta),
        ]

        if args.device:
            crn_cmd += ["--device", args.device]

        run(crn_cmd, dry_run=args.dry_run)

    print("=" * 80)
    print("[3/6] Train DCCRN")
    print("=" * 80)

    if args.skip_dccrn_train:
        print("[skip] DCCRN training skipped.")
    else:
        dccrn_cmd = [
            python,
            "train.py",
            "--model",
            "dccrn",
            "--dataset-root",
            str(dataset_root),
            "--epochs",
            str(args.dccrn_epochs),
            "--learning-rate",
            str(args.dccrn_lr),
            "--batch-size",
            str(args.dccrn_batch_size),
            "--patience",
            str(args.dccrn_patience),
            "--min-delta",
            str(args.min_delta),
        ]

        if args.device:
            dccrn_cmd += ["--device", args.device]

        run(dccrn_cmd, dry_run=args.dry_run)

    print("=" * 80)
    print("[4/6] Check checkpoints and run inference")
    print("=" * 80)

    if not args.dry_run:
        print_file_info(crn_ckpt, "CRN checkpoint")
        print_file_info(dccrn_ckpt, "DCCRN checkpoint")

    for method in ["ss", "wf"]:
        infer_cmd = [
            python,
            "infer.py",
            "--model",
            method,
            "--dataset-root",
            str(dataset_root),
        ]
        if args.device:
            infer_cmd += ["--device", args.device]
        if args.max_files is not None:
            infer_cmd += ["--max-files", str(args.max_files)]
        run(infer_cmd, dry_run=args.dry_run)

    for method, checkpoint in [("crn", crn_ckpt), ("dccrn", dccrn_ckpt)]:
        infer_cmd = [
            python,
            "infer.py",
            "--model",
            method,
            "--dataset-root",
            str(dataset_root),
            "--checkpoint",
            str(checkpoint),
        ]
        if args.device:
            infer_cmd += ["--device", args.device]
        if args.max_files is not None:
            infer_cmd += ["--max-files", str(args.max_files)]
        run(infer_cmd, dry_run=args.dry_run)

    print("=" * 80)
    print("[5/6] Evaluate saved inference outputs")
    print("=" * 80)

    if args.max_files is not None:
        print("[warning] --max-files is enabled. This is only for debugging, not final results.")

    run(
        [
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
            "--output-dir",
            str(eval_dir),
        ],
        dry_run=args.dry_run,
    )

    if not args.dry_run:
        print_file_info(eval_dir / "tab_4_1_metrics.csv", "metric table")
        print_file_info(eval_dir / "tab_4_1_metrics_per_file.csv", "per-file metric table")
        print_file_info(eval_dir / "tab_4_2_scene_metrics.csv", "scene metric table")

    print("=" * 80)
    print("[6/6] Fill Word document")
    print("=" * 80)

    if args.skip_fill_docx:
        print("[skip] Word filling skipped.")
    else:
        run([python, "scripts/fill_chapter4_docx.py"], dry_run=args.dry_run)

    print("=" * 80)
    print("[done] Chapter 4 pipeline finished.")
    print("=" * 80)


if __name__ == "__main__":
    main()
