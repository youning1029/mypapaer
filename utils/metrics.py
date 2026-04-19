from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np

try:
    from pesq import pesq as pesq_api
except ImportError:  # pragma: no cover
    pesq_api = None

try:
    from pystoi import stoi as stoi_api
except ImportError:  # pragma: no cover
    stoi_api = None


def align_waveforms(reference: np.ndarray, estimate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    min_length = min(len(reference), len(estimate))
    if min_length == 0:
        raise ValueError("Waveform length is zero.")
    return reference[:min_length].astype(np.float32), estimate[:min_length].astype(np.float32)


def si_sdr(reference: np.ndarray, estimate: np.ndarray, eps: float = 1e-8) -> float:
    reference, estimate = align_waveforms(reference, estimate)
    reference = reference - np.mean(reference)
    estimate = estimate - np.mean(estimate)
    target = np.dot(estimate, reference) * reference / (np.dot(reference, reference) + eps)
    noise = estimate - target
    ratio = (np.sum(target**2) + eps) / (np.sum(noise**2) + eps)
    return float(10.0 * np.log10(ratio + eps))


def evaluate_metrics(reference: np.ndarray, estimate: np.ndarray, sample_rate: int) -> Dict[str, float]:
    reference, estimate = align_waveforms(reference, estimate)
    results = {
        "PESQ": float("nan"),
        "STOI": float("nan"),
        "SI-SDR": si_sdr(reference, estimate),
    }
    if pesq_api is not None:
        results["PESQ"] = float(pesq_api(sample_rate, reference, estimate, "wb"))
    if stoi_api is not None:
        results["STOI"] = float(stoi_api(reference, estimate, sample_rate, extended=False))
    return results


def summarize_metric_rows(rows: Iterable[Dict[str, float]]) -> Dict[str, float]:
    materialized = list(rows)
    if not materialized:
        return {}
    summary: Dict[str, float] = {}
    for key in materialized[0].keys():
        values = np.array([row[key] for row in materialized], dtype=np.float32)
        summary[key] = float(np.nanmean(values))
    return summary


def format_metric(value: float) -> str:
    if np.isnan(value):
        return "N/A"
    return f"{value:.4f}"


def write_csv_table(path: str | Path, fieldnames: List[str], rows: List[Dict[str, object]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_table(path: str | Path, headers: List[str], rows: List[List[str]], title: str | None = None) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        if title:
            handle.write(f"# {title}\n\n")
        handle.write("| " + " | ".join(headers) + " |\n")
        handle.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for row in rows:
            handle.write("| " + " | ".join(row) + " |\n")
