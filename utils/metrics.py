from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    from pesq import pesq as pesq_api
except ImportError:  # pragma: no cover
    pesq_api = None

try:
    from pystoi import stoi as stoi_api
except ImportError:  # pragma: no cover
    stoi_api = None

def si_sdr_loss(est, ref, eps=1e-8):
    est_zm = est - est.mean(dim=-1, keepdim=True)
    ref_zm = ref - ref.mean(dim=-1, keepdim=True)
    alpha = torch.sum(ref_zm*est_zm, dim=-1, keepdim=True) / (torch.sum(ref_zm**2, dim=-1, keepdim=True)+eps)
    target = alpha*ref_zm
    noise = est_zm - target
    loss = 10*torch.log10(torch.sum(target**2, dim=-1) / (torch.sum(noise**2, dim=-1)+eps)+eps)
    return -loss.mean()

def pesq_loss(est_waveform, ref_waveform):
    return F.l1_loss(est_waveform, ref_waveform)

def complex_mse_loss(pred, target):
    return torch.mean((pred.real-target.real)**2 + (pred.imag-target.imag)**2)

def dnsmos_score(est_waveform, sample_rate: int = 16000) -> float:
    """
    DNSMOS 需要微软官方模型或等价 ONNX 推理程序。

    这里故意返回 NaN，而不是用随机数或自定义公式冒充 DNSMOS。
    若需要在论文中使用 DNSMOS，请先用真实 DNSMOS 工具批量计算，
    再通过 evaluate.py 的 --dnsmos-csv 参数导入。
    """
    return float("nan")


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


def evaluate_metrics(reference: np.ndarray, estimate: np.ndarray, sample_rate: int) -> dict[str, float]:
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


def format_metric(value: float) -> str:
    if np.isnan(value):
        return "N/A"
    return f"{value:.4f}"


def write_csv_table(path: str | Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_table(
    path: str | Path,
    headers: list[str],
    rows: list[list[str]],
    title: str | None = None,
) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        if title:
            handle.write(f"# {title}\n\n")
        handle.write("| " + " | ".join(headers) + " |\n")
        handle.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for row in rows:
            handle.write("| " + " | ".join(row) + " |\n")
