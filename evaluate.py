from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from config import DEFAULT_CONFIG, ensure_directory
from utils.metrics import dnsmos_score, evaluate_metrics, format_metric, write_csv_table, write_markdown_table


METHOD_LABELS = {
    "noisy": "Noisy",
    "ss": "谱减法",
    "wf": "维纳滤波",
    "crn": "CRN",
    "dccrn": "DCCRN",
}

METHOD_DIRS = {
    "ss": "ss",
    "wf": "wf",
    "crn": "crn",
    "dccrn": "dccrn",
}

DEFAULT_METHODS = ["noisy", "ss", "wf", "crn", "dccrn"]

SCENE_LABELS = {
    "low_snr": "低SNR",
    "high_snr": "高SNR",
    "nonstationary": "非平稳噪声",
    "reverb": "混响噪声",
    "long_sentence": "长句",
}


def quality_score(pesq: float, stoi: float, si_sdr: float) -> float:
    """综合增强得分：Q = PESQ + 2*STOI + 0.05*SI-SDR。"""
    if np.isnan(pesq) or np.isnan(stoi) or np.isnan(si_sdr):
        return float("nan")
    return float(pesq + 2.0 * stoi + 0.05 * si_sdr)


def align_arrays(reference: np.ndarray, estimate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    min_length = min(len(reference), len(estimate))
    return reference[:min_length].astype(np.float32), estimate[:min_length].astype(np.float32)


def input_snr_db(clean: np.ndarray, noisy: np.ndarray, eps: float = 1e-8) -> float:
    clean, noisy = align_arrays(clean, noisy)
    noise = noisy - clean
    signal_power = float(np.mean(clean**2))
    noise_power = float(np.mean(noise**2))
    return float(10.0 * np.log10((signal_power + eps) / (noise_power + eps)))


def duration_seconds(waveform: np.ndarray, sample_rate: int) -> float:
    return float(len(waveform) / max(1, sample_rate))


def nonstationarity_score(clean: np.ndarray, noisy: np.ndarray, sample_rate: int) -> float:
    clean, noisy = align_arrays(clean, noisy)
    noise = noisy - clean
    frame_length = max(1, int(0.032 * sample_rate))
    hop_length = max(1, int(0.016 * sample_rate))
    if len(noise) < frame_length:
        return 0.0

    rms_values = []
    for start in range(0, len(noise) - frame_length + 1, hop_length):
        frame = noise[start : start + frame_length]
        rms_values.append(float(np.sqrt(np.mean(frame**2) + 1e-8)))
    rms = np.asarray(rms_values, dtype=np.float32)
    if rms.size == 0:
        return 0.0

    coefficient_variation = float(np.std(rms) / (np.mean(rms) + 1e-8))
    percentile_spread = float((np.percentile(rms, 95) - np.percentile(rms, 5)) / (np.median(rms) + 1e-8))
    return coefficient_variation + 0.25 * percentile_spread


def load_scene_metadata(path: str | None) -> dict[str, set[str]]:
    if not path:
        return {}

    metadata_path = Path(path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Scene metadata file does not exist: {metadata_path}")

    mapping: dict[str, set[str]] = defaultdict(set)
    with metadata_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            stem = row.get("样本") or row.get("sample") or row.get("stem") or row.get("file")
            scene = row.get("场景") or row.get("scene") or row.get("category")
            if not stem or not scene:
                continue
            stem = Path(stem).stem
            for item in str(scene).replace("|", ";").replace(",", ";").split(";"):
                item = item.strip()
                if item in SCENE_LABELS:
                    mapping[stem].add(item)
    return mapping


def infer_scene_tags(
    stem: str,
    clean: np.ndarray,
    noisy: np.ndarray,
    sample_rate: int,
    args: argparse.Namespace,
    metadata: dict[str, set[str]],
) -> tuple[list[str], float, float, float]:
    snr = input_snr_db(clean, noisy)
    duration = duration_seconds(clean, sample_rate)
    nonstationarity = nonstationarity_score(clean, noisy, sample_rate)

    tags = set(metadata.get(stem, set()))
    lower_name = stem.lower()
    if "low" in lower_name:
        tags.add("low_snr")
    if "high" in lower_name:
        tags.add("high_snr")
    if "non" in lower_name or "keyboard" in lower_name or "traffic" in lower_name or "babble" in lower_name:
        tags.add("nonstationary")
    if "reverb" in lower_name or "rir" in lower_name:
        tags.add("reverb")
    if "long" in lower_name:
        tags.add("long_sentence")

    if args.low_snr_min <= snr <= args.low_snr_max:
        tags.add("low_snr")
    if args.high_snr_min <= snr <= args.high_snr_max:
        tags.add("high_snr")
    if duration > args.long_seconds:
        tags.add("long_sentence")
    if nonstationarity >= args.nonstationary_threshold:
        tags.add("nonstationary")

    ordered_tags = [scene for scene in SCENE_LABELS if scene in tags]
    return ordered_tags, snr, duration, nonstationarity


def load_dnsmos_csv(path: str | None) -> dict[tuple[str, str], float]:
    if not path:
        return {}

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"DNSMOS CSV does not exist: {csv_path}")

    mapping: dict[tuple[str, str], float] = {}
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            method = row.get("方法") or row.get("method")
            stem = row.get("样本") or row.get("sample") or row.get("stem") or row.get("file")
            value = row.get("DNSMOS") or row.get("dnsmos")
            if not method or not stem or value in {None, ""}:
                continue
            try:
                key = (normalise_method_name(str(method)), Path(str(stem)).stem)
                mapping[key] = float(value)
            except ValueError:
                continue
    return mapping


def normalise_method_name(name: str) -> str:
    lower = name.strip().lower()
    aliases = {
        "noisy": "noisy",
        "ss": "ss",
        "spectral_subtraction": "ss",
        "谱减法": "ss",
        "wf": "wf",
        "wiener": "wf",
        "维纳滤波": "wf",
        "crn": "crn",
        "dccrn": "dccrn",
    }
    return aliases.get(lower, lower)


def parse_method_output_overrides(items: list[str] | None) -> dict[str, Path]:
    overrides: dict[str, Path] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--method-output expects method=path, got: {item}")
        method, path = item.split("=", 1)
        method = normalise_method_name(method)
        if method not in METHOD_LABELS or method == "noisy":
            raise ValueError(f"Unsupported method override: {method}")
        overrides[method] = Path(path)
    return overrides


def method_output_dir(outputs_root: Path, method: str, overrides: dict[str, Path]) -> Path:
    if method in overrides:
        return overrides[method]
    return outputs_root / METHOD_DIRS[method]


def find_reference_files(outputs_root: Path, overrides: dict[str, Path], reference_method: str | None = None) -> list[Path]:
    if reference_method:
        method = normalise_method_name(reference_method)
        if method not in METHOD_LABELS or method == "noisy":
            raise ValueError(f"Unsupported reference method: {reference_method}")
        method_dir = method_output_dir(outputs_root, method, overrides)
        files = sorted(method_dir.glob("*.npy"))
        if not files:
            raise FileNotFoundError(f"No .npy inference outputs found for reference method {method}: {method_dir}")
        return files
    for method in ["crn", "dccrn", "ss", "wf"]:
        method_dir = method_output_dir(outputs_root, method, overrides)
        files = sorted(method_dir.glob("*.npy"))
        if files:
            return files
    raise FileNotFoundError(f"No .npy inference outputs found under {outputs_root}.")


def read_payload(path: Path) -> dict[str, object]:
    data = np.load(path, allow_pickle=True).item()
    required = {"clean", "noisy", "enhanced", "sample_rate"}
    missing = required - set(data)
    if missing:
        raise KeyError(f"{path} is missing fields: {sorted(missing)}")
    return data


def metric_row(
    method: str,
    stem: str,
    clean: np.ndarray,
    noisy: np.ndarray,
    enhanced: np.ndarray,
    sample_rate: int,
    scene_tags: list[str],
    snr: float,
    duration: float,
    nonstationarity: float,
    dnsmos_values: dict[tuple[str, str], float],
    include_dnsmos: bool,
) -> dict[str, object]:
    metrics = evaluate_metrics(clean, enhanced, sample_rate)
    dns_value = float("nan")
    if include_dnsmos:
        dns_value = dnsmos_values.get((method, stem), float("nan"))
        if np.isnan(dns_value):
            dns_value = dnsmos_score(enhanced, sample_rate=sample_rate)

    q_score = quality_score(metrics["PESQ"], metrics["STOI"], metrics["SI-SDR"])
    return {
        "方法": METHOD_LABELS[method],
        "样本": stem,
        "场景": ";".join(scene_tags),
        "输入SNR": snr,
        "时长": duration,
        "非平稳度": nonstationarity,
        "PESQ": metrics["PESQ"],
        "STOI": metrics["STOI"],
        "SI-SDR": metrics["SI-SDR"],
        "Q": q_score,
        "DNSMOS": dns_value,
    }


def build_rows(args: argparse.Namespace) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    outputs_root = Path(args.outputs_dir)
    method_overrides = parse_method_output_overrides(args.method_output)
    scene_metadata = load_scene_metadata(args.scene_metadata)
    dnsmos_values = load_dnsmos_csv(args.dnsmos_csv)
    reference_files = find_reference_files(outputs_root, method_overrides, args.reference_method)
    if args.require_all_methods:
        required_methods = [method for method in args.methods if method != "noisy"]
        filtered_files = []
        for reference_file in reference_files:
            if all((method_output_dir(outputs_root, method, method_overrides) / reference_file.name).exists() for method in required_methods):
                filtered_files.append(reference_file)
        reference_files = filtered_files
        if not reference_files:
            raise FileNotFoundError("No common samples exist across all requested method output directories.")
    if args.max_files is not None:
        reference_files = reference_files[: args.max_files]

    rows: list[dict[str, object]] = []
    scene_rows: list[dict[str, object]] = []

    for reference_path in reference_files:
        reference = read_payload(reference_path)
        stem = reference_path.stem
        clean = np.asarray(reference["clean"], dtype=np.float32)
        noisy = np.asarray(reference["noisy"], dtype=np.float32)
        sample_rate = int(reference.get("sample_rate", DEFAULT_CONFIG.audio.sample_rate))
        scene_tags, snr, duration, nonstationarity = infer_scene_tags(
            stem, clean, noisy, sample_rate, args, scene_metadata
        )

        for method in args.methods:
            if method == "noisy":
                enhanced = noisy
            else:
                method_path = method_output_dir(outputs_root, method, method_overrides) / reference_path.name
                if not method_path.exists():
                    continue
                payload = read_payload(method_path)
                enhanced = np.asarray(payload["enhanced"], dtype=np.float32)

            row = metric_row(
                method=method,
                stem=stem,
                clean=clean,
                noisy=noisy,
                enhanced=enhanced,
                sample_rate=sample_rate,
                scene_tags=scene_tags,
                snr=snr,
                duration=duration,
                nonstationarity=nonstationarity,
                dnsmos_values=dnsmos_values,
                include_dnsmos=not args.no_dnsmos,
            )
            rows.append(row)
            for scene in scene_tags:
                scene_row = dict(row)
                scene_row["场景"] = scene
                scene_rows.append(scene_row)

    return rows, scene_rows


def summarize(rows: list[dict[str, object]], group_keys: list[str]) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in group_keys)].append(row)

    summaries: list[dict[str, object]] = []
    for key, items in grouped.items():
        summary = {group_key: key[index] for index, group_key in enumerate(group_keys)}
        summary["样本数"] = len(items)
        for metric in ["PESQ", "STOI", "SI-SDR", "Q", "DNSMOS"]:
            values = [float(item[metric]) for item in items if not np.isnan(float(item[metric]))]
            summary[metric] = float(np.mean(values)) if values else float("nan")
        if "场景" in summary and summary["场景"] in SCENE_LABELS:
            summary["场景"] = SCENE_LABELS[str(summary["场景"])]
        summaries.append(summary)

    def sort_key(row: dict[str, object]) -> tuple[int, int]:
        scene_order = list(SCENE_LABELS.values())
        method_order = [METHOD_LABELS[method] for method in DEFAULT_METHODS]
        scene_index = scene_order.index(row["场景"]) if row.get("场景") in scene_order else 0
        method_index = method_order.index(row["方法"]) if row.get("方法") in method_order else 0
        return scene_index, method_index

    return sorted(summaries, key=sort_key)


def export_markdown_summary(path: Path, title: str, headers: list[str], rows: list[dict[str, object]]) -> None:
    numeric_headers = {"PESQ", "STOI", "SI-SDR", "Q", "DNSMOS", "ΔPESQ", "ΔSTOI", "ΔSI-SDR", "ΔQ"}
    write_markdown_table(
        path,
        headers=headers,
        rows=[
            [
                str(row.get(header, "")) if header not in numeric_headers else format_metric(float(row[header]))
                for header in headers
            ]
            for row in rows
        ],
        title=title,
    )


def export_gap_diagnostics(output_dir: Path, per_file_rows: list[dict[str, object]]) -> None:
    diagnostics_dir = ensure_directory(output_dir.parent / "diagnostics")
    by_sample_method = {
        (str(row["样本"]), str(row["方法"])): row
        for row in per_file_rows
    }

    dccrn_vs_crn = []
    crn_vs_baselines = []
    samples = sorted({str(row["样本"]) for row in per_file_rows})
    for sample in samples:
        dccrn = by_sample_method.get((sample, "DCCRN"))
        crn = by_sample_method.get((sample, "CRN"))
        if dccrn and crn:
            dccrn_vs_crn.append(
                {
                    "样本": sample,
                    "PESQ_DCCRN_minus_CRN": float(dccrn["PESQ"]) - float(crn["PESQ"]),
                    "STOI_DCCRN_minus_CRN": float(dccrn["STOI"]) - float(crn["STOI"]),
                    "SI_SDR_DCCRN_minus_CRN": float(dccrn["SI-SDR"]) - float(crn["SI-SDR"]),
                    "Q_DCCRN_minus_CRN": float(dccrn["Q"]) - float(crn["Q"]),
                    "DNSMOS_DCCRN_minus_CRN": float(dccrn["DNSMOS"]) - float(crn["DNSMOS"])
                    if not np.isnan(float(dccrn["DNSMOS"])) and not np.isnan(float(crn["DNSMOS"]))
                    else float("nan"),
                }
            )
        if crn:
            for baseline_label in ["Noisy", "谱减法", "维纳滤波"]:
                baseline = by_sample_method.get((sample, baseline_label))
                if not baseline:
                    continue
                crn_vs_baselines.append(
                    {
                        "样本": sample,
                        "基线": baseline_label,
                        "PESQ_CRN_minus_baseline": float(crn["PESQ"]) - float(baseline["PESQ"]),
                        "STOI_CRN_minus_baseline": float(crn["STOI"]) - float(baseline["STOI"]),
                        "SI_SDR_CRN_minus_baseline": float(crn["SI-SDR"]) - float(baseline["SI-SDR"]),
                        "Q_CRN_minus_baseline": float(crn["Q"]) - float(baseline["Q"]),
                    }
                )

    write_csv_table(
        diagnostics_dir / "dccrn_vs_crn_gap.csv",
        ["样本", "PESQ_DCCRN_minus_CRN", "STOI_DCCRN_minus_CRN", "SI_SDR_DCCRN_minus_CRN", "Q_DCCRN_minus_CRN", "DNSMOS_DCCRN_minus_CRN"],
        dccrn_vs_crn,
    )
    write_csv_table(
        diagnostics_dir / "crn_vs_baselines_gap.csv",
        ["样本", "基线", "PESQ_CRN_minus_baseline", "STOI_CRN_minus_baseline", "SI_SDR_CRN_minus_baseline", "Q_CRN_minus_baseline"],
        crn_vs_baselines,
    )


def build_delta_rows(summary_rows: list[dict[str, object]], scene_summary_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    def append_delta(label: str, items: list[dict[str, object]]) -> None:
        by_method = {str(item["方法"]): item for item in items}
        dccrn = by_method.get("DCCRN")
        crn = by_method.get("CRN")
        if not dccrn or not crn:
            return
        rows.append(
            {
                "场景": label,
                "样本数": min(int(dccrn["样本数"]), int(crn["样本数"])),
                "ΔPESQ": float(dccrn["PESQ"]) - float(crn["PESQ"]),
                "ΔSTOI": float(dccrn["STOI"]) - float(crn["STOI"]),
                "ΔSI-SDR": float(dccrn["SI-SDR"]) - float(crn["SI-SDR"]),
                "ΔQ": float(dccrn["Q"]) - float(crn["Q"]),
            }
        )

    append_delta("完整测试集", summary_rows)
    by_scene: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in scene_summary_rows:
        by_scene[str(row["场景"])].append(row)
    for scene in [SCENE_LABELS[key] for key in SCENE_LABELS]:
        append_delta(scene, by_scene.get(scene, []))
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate enhancement outputs with overall and scene-level tables.")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=DEFAULT_METHODS,
        choices=["noisy", "ss", "wf", "crn", "dccrn"],
    )
    parser.add_argument("--outputs-dir", default=str(DEFAULT_CONFIG.paths.outputs_root))
    parser.add_argument("--output-dir", default=str(DEFAULT_CONFIG.paths.outputs_root / "evaluation"))
    parser.add_argument(
        "--method-output",
        action="append",
        default=[],
        help="Override one method output directory, e.g. --method-output dccrn=E:\\mypaper\\outputs\\dccrn_smoke",
    )
    parser.add_argument("--scene-metadata", type=str, default=None)
    parser.add_argument("--reference-method", type=str, default=None)
    parser.add_argument("--require-all-methods", action="store_true")
    parser.add_argument("--dnsmos-csv", type=str, default=None)
    parser.add_argument("--no-dnsmos", action="store_true")
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--low-snr-min", type=float, default=-10.0)
    parser.add_argument("--low-snr-max", type=float, default=0.0)
    parser.add_argument("--high-snr-min", type=float, default=5.0)
    parser.add_argument("--high-snr-max", type=float, default=20.0)
    parser.add_argument("--nonstationary-threshold", type=float, default=0.75)
    parser.add_argument("--long-seconds", type=float, default=5.0)
    parser.add_argument("--min-scene-samples", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = ensure_directory(Path(args.output_dir))

    per_file_rows, scene_file_rows = build_rows(args)
    summary_rows = summarize(per_file_rows, ["方法"])
    scene_summary_rows = summarize(scene_file_rows, ["场景", "方法"]) if scene_file_rows else []
    if args.min_scene_samples > 0 and scene_summary_rows:
        scene_counts: dict[str, list[int]] = defaultdict(list)
        for row in scene_summary_rows:
            scene_counts[str(row["场景"])].append(int(row["样本数"]))
        allowed_scenes = {
            scene for scene, counts in scene_counts.items() if counts and min(counts) >= args.min_scene_samples
        }
        scene_summary_rows = [row for row in scene_summary_rows if str(row["场景"]) in allowed_scenes]
    delta_rows = build_delta_rows(summary_rows, scene_summary_rows)

    metric_headers = ["方法", "样本数", "PESQ", "STOI", "SI-SDR", "Q", "DNSMOS"]
    per_file_headers = ["方法", "样本", "场景", "输入SNR", "时长", "非平稳度", "PESQ", "STOI", "SI-SDR", "Q", "DNSMOS"]
    scene_headers = ["场景", "方法", "样本数", "PESQ", "STOI", "SI-SDR", "Q", "DNSMOS"]
    delta_headers = ["场景", "样本数", "ΔPESQ", "ΔSTOI", "ΔSI-SDR", "ΔQ"]

    write_csv_table(output_dir / "tab_4_1_metrics.csv", metric_headers, summary_rows)
    write_csv_table(output_dir / "tab_4_1_metrics_per_file.csv", per_file_headers, per_file_rows)
    export_markdown_summary(
        output_dir / "tab_4_1_metrics.md",
        DEFAULT_CONFIG.figures.titles["tab_4_1"],
        metric_headers,
        summary_rows,
    )

    write_csv_table(output_dir / "tab_4_2_scene_metrics.csv", scene_headers, scene_summary_rows)
    export_markdown_summary(
        output_dir / "tab_4_2_scene_metrics.md",
        "表4-2 不同场景下五种方法的评价指标对比",
        scene_headers,
        scene_summary_rows,
    )
    write_csv_table(output_dir / "tab_4_3_dccrn_crn_improvement.csv", delta_headers, delta_rows)
    export_markdown_summary(
        output_dir / "tab_4_3_dccrn_crn_improvement.md",
        "表4-3 DCCRN相对CRN的指标提升幅度",
        delta_headers,
        delta_rows,
    )
    write_csv_table(
        output_dir.parent / "diagnostics" / "scene_assignment.csv",
        ["样本", "场景", "输入SNR", "时长", "非平稳度"],
        [
            {
                "样本": row["样本"],
                "场景": row["场景"],
                "输入SNR": row["输入SNR"],
                "时长": row["时长"],
                "非平稳度": row["非平稳度"],
            }
            for row in per_file_rows
            if row["方法"] == "Noisy"
        ],
    )
    export_gap_diagnostics(output_dir, per_file_rows)

    if not args.no_dnsmos and all(np.isnan(float(row["DNSMOS"])) for row in summary_rows):
        print("[Warning] DNSMOS is N/A. Provide --dnsmos-csv with real DNSMOS scores to fill this column.")

    print("总体方法对比：")
    print("Method\tN\tPESQ\tSTOI\tSI-SDR\tQ\tDNSMOS")
    for row in summary_rows:
        print(
            f"{row['方法']}\t{row['样本数']}\t{format_metric(float(row['PESQ']))}\t"
            f"{format_metric(float(row['STOI']))}\t{format_metric(float(row['SI-SDR']))}\t"
            f"{format_metric(float(row['Q']))}\t"
            f"{format_metric(float(row['DNSMOS']))}"
        )

    print("\n分场景统计：")
    for row in scene_summary_rows:
        print(
            f"{row['场景']}\t{row['方法']}\tN={row['样本数']}\t"
            f"PESQ={format_metric(float(row['PESQ']))}\t"
            f"STOI={format_metric(float(row['STOI']))}\t"
            f"SI-SDR={format_metric(float(row['SI-SDR']))}\t"
            f"Q={format_metric(float(row['Q']))}\t"
            f"DNSMOS={format_metric(float(row['DNSMOS']))}"
        )

    print("\nDCCRN相对CRN提升：")
    for row in delta_rows:
        print(
            f"{row['场景']}\tN={row['样本数']}\t"
            f"ΔPESQ={format_metric(float(row['ΔPESQ']))}\t"
            f"ΔSTOI={format_metric(float(row['ΔSTOI']))}\t"
            f"ΔSI-SDR={format_metric(float(row['ΔSI-SDR']))}\t"
            f"ΔQ={format_metric(float(row['ΔQ']))}"
        )


if __name__ == "__main__":
    os.chdir(DEFAULT_CONFIG.paths.repo_root)
    main()
