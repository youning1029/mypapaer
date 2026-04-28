from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from tqdm import tqdm

from config import DEFAULT_CONFIG, ensure_directory, resolve_dataset_root
from dataset import AudioPair, discover_split_pairs
from infer import enhance_waveform, load_deep_model, select_device
from models import CRNEnhancer, DCCRNEnhancer
from utils.audio import compute_stft, load_audio
from utils.metrics import evaluate_metrics, format_metric, write_csv_table, write_markdown_table
from utils.visualize import plot_difference_spectrogram, plot_four_panel_spectrogram


@dataclass
class MethodBundle:
    name: str
    label: str
    model: nn.Module | None = None


def _estimate_model_macs(model: nn.Module, sample_input: Tensor) -> int:
    macs = 0
    handles = []

    def hook(module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor | tuple[Tensor, ...]) -> None:
        nonlocal macs
        primary_output = output[0] if isinstance(output, tuple) else output
        if isinstance(module, nn.Conv2d):
            batch, out_channels, out_h, out_w = primary_output.shape
            kernel_h, kernel_w = module.kernel_size
            kernel_ops = kernel_h * kernel_w * (module.in_channels // module.groups)
            macs += batch * out_channels * out_h * out_w * kernel_ops
        elif isinstance(module, nn.ConvTranspose2d):
            batch, out_channels, out_h, out_w = primary_output.shape
            kernel_h, kernel_w = module.kernel_size
            kernel_ops = kernel_h * kernel_w * (module.out_channels // module.groups)
            macs += batch * out_channels * out_h * out_w * kernel_ops
        elif isinstance(module, nn.Linear):
            batch = primary_output.shape[0]
            macs += batch * module.in_features * module.out_features
        elif isinstance(module, nn.LSTM):
            x = inputs[0]
            batch, seq_len, _ = x.shape
            hidden = module.hidden_size
            directions = 2 if module.bidirectional else 1
            total = 0
            for layer in range(module.num_layers):
                layer_input = module.input_size if layer == 0 else hidden * directions
                total += batch * seq_len * directions * 4 * (layer_input * hidden + hidden * hidden + hidden)
            macs += total

    for submodule in model.modules():
        if isinstance(submodule, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear, nn.LSTM)):
            handles.append(submodule.register_forward_hook(hook))

    with torch.no_grad():
        model(sample_input)

    for handle in handles:
        handle.remove()
    return macs


def _humanize_count(value: int) -> str:
    thresholds = [(1_000_000_000, "G"), (1_000_000, "M"), (1_000, "K")]
    for threshold, suffix in thresholds:
        if value >= threshold:
            return f"{value / threshold:.2f}{suffix}"
    return str(value)


def export_model_complexity(output_dir: Path, device: torch.device) -> None:
    segment_frames = compute_stft(torch.zeros(1, DEFAULT_CONFIG.audio.segment_samples)).shape[-1]
    crn = CRNEnhancer(freq_bins=DEFAULT_CONFIG.audio.freq_bins).to(device).eval()
    dccrn = DCCRNEnhancer(freq_bins=DEFAULT_CONFIG.audio.freq_bins).to(device).eval()

    crn_input = torch.randn(1, 1, DEFAULT_CONFIG.audio.freq_bins, segment_frames, device=device)
    dccrn_input = torch.randn(1, 2, DEFAULT_CONFIG.audio.freq_bins, segment_frames, device=device)

    rows = [
        {
            "模型": "CRN",
            "参数量": _humanize_count(crn.count_parameters()),
            "近似MACs/2s片段": _humanize_count(_estimate_model_macs(crn, crn_input)),
            "适用场景": "轻量化、低时延、资源受限设备",
        },
        {
            "模型": "DCCRN",
            "参数量": _humanize_count(dccrn.count_parameters()),
            "近似MACs/2s片段": _humanize_count(_estimate_model_macs(dccrn, dccrn_input)),
            "适用场景": "效果优先、相位建模、更高算力条件",
        },
    ]

    csv_path = output_dir / f"{DEFAULT_CONFIG.figures.model_complexity}.csv"
    md_path = output_dir / f"{DEFAULT_CONFIG.figures.model_complexity}.md"
    write_csv_table(csv_path, ["模型", "参数量", "近似MACs/2s片段", "适用场景"], rows)
    write_markdown_table(
        md_path,
        headers=["模型", "参数量", "近似MACs/2s片段", "适用场景"],
        rows=[[str(row[key]) for key in ["模型", "参数量", "近似MACs/2s片段", "适用场景"]] for row in rows],
        title=DEFAULT_CONFIG.figures.titles["tab_3_1"],
    )


def build_methods(args: argparse.Namespace, device: torch.device) -> List[MethodBundle]:
    methods = [
        MethodBundle(name="noisy", label="Noisy"),
        MethodBundle(name="spectral_subtraction", label="谱减法"),
        MethodBundle(name="wiener", label="维纳滤波"),
    ]
    if args.crn_checkpoint:
        methods.append(
            MethodBundle(
                name="crn",
                label="CRN",
                model=load_deep_model("crn", Path(args.crn_checkpoint).resolve(), device),
            )
        )
    if args.dccrn_checkpoint:
        methods.append(
            MethodBundle(
                name="dccrn",
                label="DCCRN",
                model=load_deep_model("dccrn", Path(args.dccrn_checkpoint).resolve(), device),
            )
        )
    return methods


def evaluate_dataset(
    pairs: Sequence[AudioPair],
    methods: Sequence[MethodBundle],
    device: torch.device,
) -> tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    per_file_results: List[Dict[str, object]] = []
    summary_rows: Dict[str, List[Dict[str, float]]] = {method.label: [] for method in methods}

    for pair in tqdm(pairs, desc="evaluate"):
        clean_waveform, sample_rate = load_audio(pair.clean_path)
        noisy_waveform, _ = load_audio(pair.noisy_path, sample_rate=sample_rate)
        file_result: Dict[str, object] = {"stem": pair.stem}

        for method in methods:
            enhanced_waveform = enhance_waveform(method.name, noisy_waveform, device, model=method.model)
            metrics = evaluate_metrics(clean_waveform, enhanced_waveform, sample_rate)
            file_result[method.label] = metrics
            summary_rows[method.label].append(metrics)

        per_file_results.append(file_result)

    table_rows = []
    for method in methods:
        metrics = summary_rows[method.label]
        avg_pesq = np.nanmean([row["PESQ"] for row in metrics])
        avg_stoi = np.nanmean([row["STOI"] for row in metrics])
        avg_sisdr = np.nanmean([row["SI-SDR"] for row in metrics])
        table_rows.append(
            {
                "方法": method.label,
                "PESQ": float(avg_pesq),
                "STOI": float(avg_stoi),
                "SI-SDR": float(avg_sisdr),
            }
        )
    return per_file_results, table_rows


def export_per_file_metrics(output_dir: Path, per_file_results: Sequence[Dict[str, object]], methods: Sequence[MethodBundle]) -> None:
    rows: List[Dict[str, object]] = []
    for result in per_file_results:
        for method in methods:
            metrics = result[method.label]  # type: ignore[index]
            rows.append(
                {
                    "样本": result["stem"],
                    "方法": method.label,
                    "PESQ": metrics["PESQ"],  # type: ignore[index]
                    "STOI": metrics["STOI"],  # type: ignore[index]
                    "SI-SDR": metrics["SI-SDR"],  # type: ignore[index]
                }
            )
    write_csv_table(output_dir / "tab_4_1_metrics_per_file.csv", ["样本", "方法", "PESQ", "STOI", "SI-SDR"], rows)


def export_metric_table(output_dir: Path, summary_rows: Sequence[Dict[str, object]]) -> None:
    csv_path = output_dir / f"{DEFAULT_CONFIG.figures.metrics_table}.csv"
    md_path = output_dir / f"{DEFAULT_CONFIG.figures.metrics_table}.md"
    write_csv_table(csv_path, ["方法", "PESQ", "STOI", "SI-SDR"], list(summary_rows))
    markdown_rows = [
        [str(row["方法"]), format_metric(float(row["PESQ"])), format_metric(float(row["STOI"])), format_metric(float(row["SI-SDR"]))]
        for row in summary_rows
    ]
    write_markdown_table(
        md_path,
        headers=["方法", "PESQ", "STOI", "SI-SDR"],
        rows=markdown_rows,
        title=DEFAULT_CONFIG.figures.titles["tab_4_1"],
    )


def _select_representative_pairs(per_file_results: Sequence[Dict[str, object]], pairs: Sequence[AudioPair]) -> tuple[AudioPair, AudioPair]:
    pair_map = {pair.stem: pair for pair in pairs}
    sorted_by_noisy = sorted(per_file_results, key=lambda item: float(item["Noisy"]["SI-SDR"]))  # type: ignore[index]
    low_pair = pair_map[str(sorted_by_noisy[0]["stem"])]
    mid_high_index = min(len(sorted_by_noisy) - 1, max(0, int(len(sorted_by_noisy) * 0.75)))
    mid_high_pair = pair_map[str(sorted_by_noisy[mid_high_index]["stem"])]
    return low_pair, mid_high_pair


def export_figures(
    output_dir: Path,
    low_pair: AudioPair,
    mid_high_pair: AudioPair,
    methods: Sequence[MethodBundle],
    device: torch.device,
) -> None:
    method_lookup = {method.name: method for method in methods}
    required = {"crn", "dccrn"}
    if not required.issubset(method_lookup):
        print("Skipping figure export because CRN or DCCRN checkpoint was not provided.")
        return

    def render_pair(pair: AudioPair, output_name: str, title: str) -> tuple[np.ndarray, np.ndarray]:
        clean_waveform, sample_rate = load_audio(pair.clean_path)
        noisy_waveform, _ = load_audio(pair.noisy_path, sample_rate=sample_rate)
        crn_waveform = enhance_waveform("crn", noisy_waveform, device, model=method_lookup["crn"].model)
        dccrn_waveform = enhance_waveform("dccrn", noisy_waveform, device, model=method_lookup["dccrn"].model)
        plot_four_panel_spectrogram(
            clean_waveform=clean_waveform,
            noisy_waveform=noisy_waveform,
            crn_waveform=crn_waveform,
            dccrn_waveform=dccrn_waveform,
            sample_rate=sample_rate,
            output_path=output_dir / output_name,
            title_prefix=title,
        )
        return crn_waveform, dccrn_waveform

    low_crn, low_dccrn = render_pair(low_pair, DEFAULT_CONFIG.figures.low_snr_figure, "Low SNR sample")
    render_pair(mid_high_pair, DEFAULT_CONFIG.figures.mid_high_snr_figure, "Mid/High SNR sample")
    plot_difference_spectrogram(
        reference_waveform=low_crn,
        candidate_waveform=low_dccrn,
        sample_rate=DEFAULT_CONFIG.audio.sample_rate,
        output_path=output_dir / DEFAULT_CONFIG.figures.difference_figure,
        title="DCCRN - CRN Difference Spectrogram",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate all enhancement methods and export thesis figures.")
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--split", type=str, default="test", choices=["test"])
    parser.add_argument("--crn-checkpoint", type=str, default=None)
    parser.add_argument("--dccrn-checkpoint", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-files", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    dataset_root = resolve_dataset_root(args.dataset_root)
    output_dir = ensure_directory(
        Path(args.output_dir) if args.output_dir else DEFAULT_CONFIG.paths.outputs_root / "evaluation"
    )
    pairs = discover_split_pairs(dataset_root, split=args.split)
    if args.max_files is not None:
        pairs = pairs[: args.max_files]

    methods = build_methods(args, device)
    per_file_results, summary_rows = evaluate_dataset(pairs, methods, device)

    export_per_file_metrics(output_dir, per_file_results, methods)
    export_metric_table(output_dir, summary_rows)
    export_model_complexity(output_dir, device)

    low_pair, mid_high_pair = _select_representative_pairs(per_file_results, pairs)
    export_figures(output_dir, low_pair, mid_high_pair, methods, device)

    print(f"Evaluation assets saved to {output_dir}")


if __name__ == "__main__":
    main()
