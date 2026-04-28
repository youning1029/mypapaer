from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import DEFAULT_CONFIG, ensure_directory, resolve_dataset_root
from dataset import discover_split_pairs
from infer import enhance_waveform, load_deep_model, select_device
from utils.audio import load_audio, save_audio


METHODS = [
    ("noisy", "noisy"),
    ("spectral_subtraction", "spectral_subtraction"),
    ("wiener", "wiener"),
    ("crn", "crn"),
    ("dccrn", "dccrn"),
]


def _select_stems(metrics_path: Path, sample_count: int) -> list[str]:
    with metrics_path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("方法") == "Noisy"]
    noisy_rows = sorted(rows, key=lambda row: float(row["SI-SDR"]))
    if not noisy_rows:
        raise ValueError(f"No Noisy rows found in {metrics_path}.")
    positions = [0, len(noisy_rows) // 2, len(noisy_rows) - 1]
    stems: list[str] = []
    for position in positions:
        stem = str(noisy_rows[position]["样本"])
        if stem not in stems:
            stems.append(stem)
        if len(stems) >= sample_count:
            break
    return stems


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export demo audio groups for thesis defense.")
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--metrics-csv", type=str, default=str(DEFAULT_CONFIG.paths.outputs_root / "evaluation" / "tab_4_1_metrics_per_file.csv"))
    parser.add_argument("--crn-checkpoint", type=str, default=str(DEFAULT_CONFIG.paths.checkpoints_root / "crn_best.pt"))
    parser.add_argument("--dccrn-checkpoint", type=str, default=str(DEFAULT_CONFIG.paths.checkpoints_root / "dccrn_best.pt"))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_CONFIG.paths.outputs_root / "demo_audio"))
    parser.add_argument("--sample-count", type=int, default=3)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = resolve_dataset_root(args.dataset_root)
    output_dir = ensure_directory(Path(args.output_dir))
    device = select_device(args.device)

    pair_map = {pair.stem: pair for pair in discover_split_pairs(dataset_root, split="test")}
    selected_stems = _select_stems(Path(args.metrics_csv), args.sample_count)
    crn_model = load_deep_model("crn", Path(args.crn_checkpoint), device)
    dccrn_model = load_deep_model("dccrn", Path(args.dccrn_checkpoint), device)
    model_map = {"crn": crn_model, "dccrn": dccrn_model}

    manifest_rows: list[dict[str, str]] = []
    for index, stem in enumerate(selected_stems, start=1):
        if stem not in pair_map:
            raise KeyError(f"Selected stem {stem} is not present in the test split.")
        pair = pair_map[stem]
        clean_waveform, sample_rate = load_audio(pair.clean_path)
        noisy_waveform, _ = load_audio(pair.noisy_path, sample_rate=sample_rate)

        sample_dir = ensure_directory(output_dir / f"{index:02d}_{stem}")
        clean_path = sample_dir / f"{stem}_clean.wav"
        save_audio(clean_path, clean_waveform, sample_rate)
        manifest_rows.append({"sample": stem, "method": "clean", "path": str(clean_path)})

        for method_name, file_label in METHODS:
            model = model_map.get(method_name)
            enhanced = enhance_waveform(method_name, noisy_waveform, device, model=model)
            out_path = sample_dir / f"{stem}_{file_label}.wav"
            save_audio(out_path, enhanced, sample_rate)
            manifest_rows.append({"sample": stem, "method": file_label, "path": str(out_path)})

    manifest_csv = output_dir / "demo_audio_manifest.csv"
    with manifest_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample", "method", "path"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    manifest_md = output_dir / "demo_audio_manifest.md"
    lines = [
        "# 答辩音频样例清单",
        "",
        "每个样本目录均包含 clean、noisy、谱减法、维纳滤波、CRN 和 DCCRN 六类音频，可用于人工试听和答辩展示。",
        "",
        "| 样本 | 方法 | 文件 |",
        "| --- | --- | --- |",
    ]
    for row in manifest_rows:
        lines.append(f"| {row['sample']} | {row['method']} | `{row['path']}` |")
    manifest_md.write_text("\n".join(lines), encoding="utf-8")

    print(f"Exported {len(selected_stems)} demo audio groups to {output_dir}")


if __name__ == "__main__":
    main()
