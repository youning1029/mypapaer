from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import DEFAULT_CONFIG, ensure_directory, resolve_dataset_root
from dataset import SpeechDataset, discover_split_pairs, split_train_validation
from models import CRN, DCCRN
from utils.audio import compute_stft, reconstruct_waveform
from utils.metrics import evaluate_metrics


@dataclass(frozen=True)
class AugmentConfig:
    enabled: bool
    probability: float
    low_snr_probability: float
    snr_min: float
    snr_max: float
    low_snr_max: float
    speed_probability: float
    speed_min: float
    speed_max: float
    volume_probability: float
    volume_min: float
    volume_max: float
    reverb_probability: float


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def select_device(explicit_device: str | None = None) -> torch.device:
    if explicit_device:
        return torch.device(explicit_device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(
    model_name: str,
    dccrn_hidden_size: int = 192,
    dccrn_bottleneck_layers: int = 1,
    crn_hidden_size: int = 128,
    crn_base_channels: int = 16,
) -> nn.Module:
    if model_name == "crn":
        return CRN(
            freq_bins=DEFAULT_CONFIG.audio.freq_bins,
            hidden_size=crn_hidden_size,
            base_channels=crn_base_channels,
        )
    if model_name == "dccrn":
        return DCCRN(
            freq_bins=DEFAULT_CONFIG.audio.freq_bins,
            hidden_size=dccrn_hidden_size,
            bottleneck_layers=dccrn_bottleneck_layers,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def magnitude_from_stacked(stacked_spec: Tensor) -> Tensor:
    return torch.sqrt(stacked_spec[:, 0].pow(2) + stacked_spec[:, 1].pow(2) + 1e-8)


def stacked_from_mag_phase(magnitude: Tensor, phase_source: Tensor) -> Tensor:
    phase = torch.atan2(phase_source[:, 1], phase_source[:, 0])
    return torch.stack([magnitude * torch.cos(phase), magnitude * torch.sin(phase)], dim=1)


def phase_consistency_loss(pred_spec: Tensor, clean_spec: Tensor) -> Tensor:
    pred_phase = torch.atan2(pred_spec[:, 1], pred_spec[:, 0])
    clean_phase = torch.atan2(clean_spec[:, 1], clean_spec[:, 0])
    clean_mag = magnitude_from_stacked(clean_spec).detach()
    phase_error = 1.0 - torch.cos(pred_phase - clean_phase)
    weighted_phase = (phase_error * clean_mag).sum() / (clean_mag.sum() + 1e-8)

    pred_time_delta = pred_phase[..., 1:] - pred_phase[..., :-1]
    clean_time_delta = clean_phase[..., 1:] - clean_phase[..., :-1]
    pred_freq_delta = pred_phase[:, 1:, :] - pred_phase[:, :-1, :]
    clean_freq_delta = clean_phase[:, 1:, :] - clean_phase[:, :-1, :]
    smooth_loss = (1.0 - torch.cos(pred_time_delta - clean_time_delta)).mean()
    smooth_loss = smooth_loss + (1.0 - torch.cos(pred_freq_delta - clean_freq_delta)).mean()
    return weighted_phase + 0.2 * smooth_loss


def multi_resolution_stft_loss(pred_waveform: Tensor, clean_waveform: Tensor) -> Tensor:
    loss = torch.zeros((), device=pred_waveform.device, dtype=pred_waveform.dtype)
    for n_fft, hop_length in [(256, 128), (512, 256), (1024, 512)]:
        window = torch.hann_window(n_fft, device=pred_waveform.device, dtype=pred_waveform.dtype)
        pred_spec = torch.stft(
            pred_waveform,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=n_fft,
            window=window,
            return_complex=True,
        )
        clean_spec = torch.stft(
            clean_waveform,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=n_fft,
            window=window,
            return_complex=True,
        )
        pred_mag = pred_spec.abs()
        clean_mag = clean_spec.abs()
        spectral_convergence = torch.linalg.vector_norm(pred_mag - clean_mag) / (
            torch.linalg.vector_norm(clean_mag) + 1e-8
        )
        loss = loss + 0.2 * spectral_convergence
        loss = loss + F.l1_loss(pred_mag, clean_mag)
        loss = loss + F.l1_loss(torch.log1p(pred_mag), torch.log1p(clean_mag))
    return loss / 3.0


def speech_preservation_loss(pred_spec: Tensor, clean_spec: Tensor) -> Tensor:
    """惩罚语音主体被过度压制，优先改善 PESQ/STOI 的保真问题。"""
    pred_mag = magnitude_from_stacked(pred_spec)
    clean_mag = magnitude_from_stacked(clean_spec)
    clean_weight = clean_mag.detach() / (clean_mag.detach().mean(dim=(-2, -1), keepdim=True) + 1e-8)
    clean_weight = clean_weight.clamp(0.5, 3.0)
    under_recovery = F.relu(clean_mag - pred_mag)
    log_error = torch.abs(torch.log1p(pred_mag) - torch.log1p(clean_mag))
    return (under_recovery * clean_weight).mean() + 0.5 * (log_error * clean_weight).mean()


def noise_suppression_loss(pred_spec: Tensor, clean_spec: Tensor) -> Tensor:
    """在 clean 低能量区域压低残留噪声，补足 DCCRN 的 SI-SDR 短板。"""
    pred_mag = magnitude_from_stacked(pred_spec)
    clean_mag = magnitude_from_stacked(clean_spec).detach()
    mean_clean = clean_mag.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    low_energy_weight = torch.exp(-clean_mag / mean_clean).clamp(0.05, 1.0)
    return (pred_mag * low_energy_weight).mean()


def stable_si_sdr_loss(estimate: Tensor, reference: Tensor, eps: float = 1e-8) -> Tensor:
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    reference = reference - reference.mean(dim=-1, keepdim=True)
    reference_energy = torch.sum(reference.pow(2), dim=-1, keepdim=True).clamp_min(eps)
    scale = torch.sum(estimate * reference, dim=-1, keepdim=True) / reference_energy
    target = scale * reference
    residual = estimate - target
    ratio = torch.sum(target.pow(2), dim=-1) / torch.sum(residual.pow(2), dim=-1).clamp_min(eps)
    ratio = ratio.clamp_min(eps).clamp_max(1e8)
    loss = -10.0 * torch.log10(ratio)
    return torch.nan_to_num(loss, nan=30.0, posinf=30.0, neginf=-30.0).mean()


def _match_length(waveform: Tensor, target_length: int) -> Tensor:
    current_length = waveform.shape[-1]
    if current_length == target_length:
        return waveform
    if current_length > target_length:
        start = (current_length - target_length) // 2
        return waveform[..., start : start + target_length]
    return F.pad(waveform, (0, target_length - current_length))


def _normalize_pair(clean: Tensor, noisy: Tensor, peak: float = 0.99) -> tuple[Tensor, Tensor]:
    max_abs = torch.maximum(
        clean.abs().amax(dim=-1, keepdim=True),
        noisy.abs().amax(dim=-1, keepdim=True),
    ).clamp_min(1e-8)
    scale = torch.clamp(peak / max_abs, max=1.0)
    return clean * scale, noisy * scale


def _speed_perturb_pair(clean: Tensor, noisy: Tensor, speed: float) -> tuple[Tensor, Tensor]:
    target_length = clean.shape[-1]
    clean_resampled = F.interpolate(clean.unsqueeze(1), scale_factor=speed, mode="linear", align_corners=False).squeeze(1)
    noisy_resampled = F.interpolate(noisy.unsqueeze(1), scale_factor=speed, mode="linear", align_corners=False).squeeze(1)
    return _match_length(clean_resampled, target_length), _match_length(noisy_resampled, target_length)


def _apply_simple_reverb(clean: Tensor, noisy: Tensor) -> tuple[Tensor, Tensor]:
    """轻量随机混响，不依赖外部 RIR 文件；默认关闭，按命令行概率启用。"""
    rir_length = int(DEFAULT_CONFIG.audio.sample_rate * random.uniform(0.025, 0.08))
    if rir_length <= 1:
        return clean, noisy
    time = torch.arange(rir_length, device=clean.device, dtype=clean.dtype)
    decay = torch.exp(-time / max(1.0, rir_length * random.uniform(0.25, 0.55)))
    tail = 0.04 * torch.randn(rir_length, device=clean.device, dtype=clean.dtype) * decay
    rir = tail
    rir[0] = 1.0
    rir = rir / rir.abs().sum().clamp_min(1e-8)
    kernel = rir.flip(0).view(1, 1, -1)

    def convolve(waveform: Tensor) -> Tensor:
        reverberant = F.conv1d(waveform.unsqueeze(1), kernel, padding=rir_length - 1).squeeze(1)
        return reverberant[..., : waveform.shape[-1]]

    return convolve(clean), convolve(noisy)


def apply_training_augmentation(clean: Tensor, noisy: Tensor, config: AugmentConfig) -> tuple[Tensor, Tensor]:
    if not config.enabled or random.random() > config.probability:
        return clean, noisy

    if random.random() < config.speed_probability:
        clean, noisy = _speed_perturb_pair(clean, noisy, random.uniform(config.speed_min, config.speed_max))

    if random.random() < config.volume_probability:
        gain = torch.empty(clean.shape[0], 1, device=clean.device, dtype=clean.dtype)
        gain.uniform_(config.volume_min, config.volume_max)
        clean = clean * gain
        noisy = noisy * gain

    noise = noisy - clean
    batch_size = clean.shape[0]
    snr = torch.empty(batch_size, 1, device=clean.device, dtype=clean.dtype)
    low_snr_mask = torch.rand(batch_size, 1, device=clean.device) < config.low_snr_probability
    low_snr = torch.empty_like(snr).uniform_(config.snr_min, config.low_snr_max)
    full_snr = torch.empty_like(snr).uniform_(config.snr_min, config.snr_max)
    snr = torch.where(low_snr_mask, low_snr, full_snr)

    signal_power = clean.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-8)
    noise_power = noise.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-8)
    target_noise_power = signal_power / torch.pow(torch.tensor(10.0, device=clean.device, dtype=clean.dtype), snr / 10.0)
    noise_scale = torch.sqrt(target_noise_power / noise_power)
    noisy = clean + noise * noise_scale

    if random.random() < config.reverb_probability:
        clean, noisy = _apply_simple_reverb(clean, noisy)

    return _normalize_pair(clean, noisy)


def build_loss_weights(args: argparse.Namespace, model_name: str) -> dict[str, float]:
    defaults = {
        "complex": 0.35 if model_name == "dccrn" else 0.0,
        "magnitude": 1.2 if model_name == "dccrn" else 1.0,
        "waveform": 0.45 if model_name == "dccrn" else 0.2,
        "sisdr": 0.25 if model_name == "dccrn" else 0.1,
        "phase": 0.0,
        "mrstft": 0.45 if model_name == "dccrn" else 0.0,
        "preserve": 0.45 if model_name == "dccrn" else 0.0,
        "noise": 0.55 if model_name == "dccrn" else 0.0,
    }
    overrides = {
        "complex": args.complex_weight,
        "magnitude": args.magnitude_weight,
        "waveform": args.waveform_weight,
        "sisdr": args.sisdr_weight,
        "phase": args.phase_weight,
        "mrstft": args.mrstft_weight,
        "preserve": args.preserve_weight,
        "noise": args.noise_weight,
    }
    return {key: defaults[key] if value is None else float(value) for key, value in overrides.items()}


def phase_adjusted_loss_weights(base_weights: dict[str, float], model_name: str, phase_name: str) -> dict[str, float]:
    weights = dict(base_weights)
    if model_name != "dccrn":
        return weights

    if phase_name == "phase1":
        # 先学保真和幅度，不急着强降噪，避免早期把语音主体压坏。
        weights["sisdr"] *= 0.5
        weights["noise"] *= 0.5
        weights["preserve"] *= 1.5
        weights["phase"] = 0.0
    else:
        # 第二阶段增强降噪约束，补 SI-SDR，同时保留 preserve 防止 PESQ/STOI 回落。
        weights["sisdr"] *= 1.5
        weights["noise"] *= 1.5
    return weights


def compute_loss(
    model_name: str,
    prediction: Tensor,
    noisy_spec: Tensor,
    clean_spec: Tensor,
    clean_waveform: Tensor,
    loss_weights: dict[str, float],
) -> tuple[Tensor, dict[str, float]]:
    target_mag = magnitude_from_stacked(clean_spec)

    if model_name == "crn":
        pred_mag = prediction.squeeze(1)
        pred_spec = stacked_from_mag_phase(pred_mag, noisy_spec)
        complex_loss = torch.zeros((), device=prediction.device)
        magnitude_loss = F.mse_loss(pred_mag, target_mag)
    elif model_name == "dccrn":
        pred_spec = prediction
        pred_mag = magnitude_from_stacked(pred_spec)
        complex_loss = F.mse_loss(pred_spec, clean_spec)
        magnitude_loss = F.mse_loss(pred_mag, target_mag)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    pred_waveform = reconstruct_waveform(pred_spec, length=clean_waveform.shape[-1])
    waveform_loss = F.l1_loss(pred_waveform, clean_waveform)
    sisdr = stable_si_sdr_loss(pred_waveform, clean_waveform)
    phase_loss = torch.zeros((), device=prediction.device)
    mrstft_loss = torch.zeros((), device=prediction.device)
    preserve_loss = torch.zeros((), device=prediction.device)
    noise_loss = torch.zeros((), device=prediction.device)

    if model_name == "dccrn":
        if loss_weights["phase"] > 0:
            phase_loss = phase_consistency_loss(pred_spec, clean_spec)
        if loss_weights["mrstft"] > 0:
            mrstft_loss = multi_resolution_stft_loss(pred_waveform, clean_waveform)
        if loss_weights["preserve"] > 0:
            preserve_loss = speech_preservation_loss(pred_spec, clean_spec)
        if loss_weights["noise"] > 0:
            noise_loss = noise_suppression_loss(pred_spec, clean_spec)

    total = (
        loss_weights["complex"] * complex_loss
        + loss_weights["magnitude"] * magnitude_loss
        + loss_weights["waveform"] * waveform_loss
        + loss_weights["sisdr"] * sisdr
        + loss_weights["phase"] * phase_loss
        + loss_weights["mrstft"] * mrstft_loss
        + loss_weights["preserve"] * preserve_loss
        + loss_weights["noise"] * noise_loss
    )

    return total, {
        "total_loss": float(total.detach().cpu()),
        "complex_loss": float(complex_loss.detach().cpu()),
        "magnitude_loss": float(magnitude_loss.detach().cpu()),
        "waveform_l1": float(waveform_loss.detach().cpu()),
        "si_sdr_loss": float(sisdr.detach().cpu()),
        "phase_loss": float(phase_loss.detach().cpu()),
        "mrstft_loss": float(mrstft_loss.detach().cpu()),
        "preserve_loss": float(preserve_loss.detach().cpu()),
        "noise_loss": float(noise_loss.detach().cpu()),
    }


def build_loaders(
    dataset_root: Path,
    batch_size: int,
    segment_samples: int | None,
    subset: int | None,
) -> tuple[DataLoader, DataLoader]:
    train_pairs = discover_split_pairs(dataset_root, split="train")
    if subset is not None:
        train_pairs = train_pairs[:subset]

    train_subset, validation_subset = split_train_validation(train_pairs)
    if len(train_subset) < batch_size:
        train_subset = list(train_pairs)

    train_dataset = SpeechDataset(train_subset, segment_samples=segment_samples, random_chunk=True)
    validation_dataset = SpeechDataset(validation_subset, segment_samples=segment_samples, random_chunk=False)
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": DEFAULT_CONFIG.train.num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    return (
        DataLoader(train_dataset, shuffle=True, drop_last=True, **loader_kwargs),
        DataLoader(validation_dataset, shuffle=False, drop_last=False, **loader_kwargs),
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    model_name: str,
    device: torch.device,
    loss_weights: dict[str, float],
    accumulate_steps: int,
    augment_config: AugmentConfig | None = None,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
) -> dict[str, float]:
    is_training = optimizer is not None
    model.train(is_training)
    totals = {
        "total_loss": 0.0,
        "complex_loss": 0.0,
        "magnitude_loss": 0.0,
        "waveform_l1": 0.0,
        "si_sdr_loss": 0.0,
        "phase_loss": 0.0,
        "mrstft_loss": 0.0,
        "preserve_loss": 0.0,
        "noise_loss": 0.0,
    }
    batches = 0
    if is_training:
        optimizer.zero_grad(set_to_none=True)

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for step, batch in enumerate(tqdm(loader, desc="train" if is_training else "valid", leave=False), start=1):
            clean = batch["clean_waveform"].to(device)
            noisy = batch["noisy_waveform"].to(device)
            if is_training and augment_config is not None:
                clean, noisy = apply_training_augmentation(clean, noisy, augment_config)

            noisy_spec = compute_stft(noisy)
            clean_spec = compute_stft(clean)

            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                if model_name == "crn":
                    prediction = model(magnitude_from_stacked(noisy_spec).unsqueeze(1))
                else:
                    prediction = model(noisy_spec)

            prediction = prediction.float()
            loss, parts = compute_loss(model_name, prediction, noisy_spec, clean_spec, clean, loss_weights)
            if not torch.isfinite(loss):
                print(f"[warning] non-finite loss skipped: {parts}")
                continue
            if is_training:
                scaled_loss = loss / accumulate_steps
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                if step % accumulate_steps == 0 or step == len(loader):
                    if scaler is not None and scaler.is_enabled():
                        scaler.unscale_(optimizer)
                    gradients_are_finite = True
                    for parameter in model.parameters():
                        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                            gradients_are_finite = False
                            break
                    if not gradients_are_finite:
                        print("[warning] non-finite gradients skipped.")
                        optimizer.zero_grad(set_to_none=True)
                        if scaler is not None and scaler.is_enabled():
                            scaler.update()
                        continue
                    clip_grad_norm_(model.parameters(), DEFAULT_CONFIG.train.gradient_clip_norm)
                    if scaler is not None and scaler.is_enabled():
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            for key, value in parts.items():
                totals[key] += value
            batches += 1

    return {key: value / max(1, batches) for key, value in totals.items()}


def evaluate_quality_score(
    model: nn.Module,
    loader: DataLoader,
    model_name: str,
    device: torch.device,
    max_samples: int,
) -> dict[str, float]:
    model.eval()
    pesq_values: list[float] = []
    stoi_values: list[float] = []
    sisdr_values: list[float] = []
    sample_count = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc="quality", leave=False):
            clean = batch["clean_waveform"].to(device)
            noisy = batch["noisy_waveform"].to(device)
            noisy_spec = compute_stft(noisy)

            if model_name == "crn":
                prediction = model(magnitude_from_stacked(noisy_spec).unsqueeze(1)).float()
                pred_spec = stacked_from_mag_phase(prediction.squeeze(1), noisy_spec)
            elif model_name == "dccrn":
                pred_spec = model(noisy_spec).float()
            else:
                raise ValueError(f"Unsupported model: {model_name}")

            enhanced = reconstruct_waveform(pred_spec, length=clean.shape[-1])
            clean_np = clean.detach().cpu().numpy()
            enhanced_np = enhanced.detach().cpu().numpy()

            for reference, estimate in zip(clean_np, enhanced_np):
                metrics = evaluate_metrics(reference, estimate, DEFAULT_CONFIG.audio.sample_rate)
                pesq_values.append(metrics["PESQ"])
                stoi_values.append(metrics["STOI"])
                sisdr_values.append(metrics["SI-SDR"])
                sample_count += 1
                if sample_count >= max_samples:
                    break
            if sample_count >= max_samples:
                break

    pesq = float(np.nanmean(pesq_values)) if pesq_values else float("nan")
    stoi = float(np.nanmean(stoi_values)) if stoi_values else float("nan")
    sisdr = float(np.nanmean(sisdr_values)) if sisdr_values else float("nan")
    score = (0.0 if np.isnan(pesq) else pesq) + 2.0 * (0.0 if np.isnan(stoi) else stoi) + 0.05 * (
        0.0 if np.isnan(sisdr) else sisdr
    )
    return {
        "quality_pesq": pesq,
        "quality_stoi": stoi,
        "quality_si_sdr": sisdr,
        "quality_score": float(score),
        "quality_samples": float(sample_count),
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    valid_loss: float,
    args: argparse.Namespace,
    quality_metrics: dict[str, float] | None = None,
    active_phase_scale: float | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": args.model,
            "epoch": epoch,
            "valid_loss": valid_loss,
            "quality_metrics": quality_metrics or {},
            "model_config": {
                "crn_hidden_size": args.crn_hidden_size,
                "crn_base_channels": args.crn_base_channels,
                "dccrn_hidden_size": args.dccrn_hidden_size,
                "dccrn_bottleneck_layers": args.dccrn_bottleneck_layers,
                "dccrn_phase_scale": active_phase_scale,
            },
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "run_args": vars(args),
        },
        path,
    )


def default_batch_size(model_name: str) -> int:
    return DEFAULT_CONFIG.train.dccrn_batch_size if model_name == "dccrn" else DEFAULT_CONFIG.train.crn_batch_size


def build_augment_config(args: argparse.Namespace) -> AugmentConfig:
    enabled = args.augment if args.augment is not None else args.model == "dccrn"
    return AugmentConfig(
        enabled=bool(enabled),
        probability=args.augment_probability,
        low_snr_probability=args.augment_low_snr_probability,
        snr_min=args.augment_snr_min,
        snr_max=args.augment_snr_max,
        low_snr_max=args.augment_low_snr_max,
        speed_probability=args.speed_perturb_probability,
        speed_min=args.speed_min,
        speed_max=args.speed_max,
        volume_probability=args.volume_perturb_probability,
        volume_min=args.volume_min,
        volume_max=args.volume_max,
        reverb_probability=args.reverb_probability,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CRN/DCCRN. Supports full training and small-scale smoke tests.")
    parser.add_argument("--model", choices=["crn", "dccrn"], default="dccrn")
    parser.add_argument("--dataset-root", "--dataset_root", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--epochs-phase1", "--epochs_phase1", dest="epochs_phase1", type=int, default=None)
    parser.add_argument("--epochs-phase2", "--epochs_phase2", dest="epochs_phase2", type=int, default=None)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=None)
    parser.add_argument("--segment-samples", "--segment_samples", dest="segment_samples", type=int, default=DEFAULT_CONFIG.audio.segment_samples)
    parser.add_argument("--subset", type=int, default=None, help="Only use the first N training pairs for quick tests.")
    parser.add_argument("--learning-rate", "--lr", dest="learning_rate", type=float, default=None)
    parser.add_argument("--weight-decay", "--weight_decay", dest="weight_decay", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--min-delta", "--min_delta", dest="min_delta", type=float, default=None)
    parser.add_argument("--accumulate-steps", "--accumulate_steps", dest="accumulate_steps", type=int, default=None)
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA automatic mixed precision.")
    parser.add_argument("--phase-scale-stage1", "--phase_scale_stage1", dest="phase_scale_stage1", type=float, default=0.0)
    parser.add_argument("--phase-scale-stage2", "--phase_scale_stage2", dest="phase_scale_stage2", type=float, default=0.25)
    parser.add_argument("--checkpoint-dir", "--checkpoint_dir", dest="checkpoint_dir", type=str, default=None)
    parser.add_argument("--log-dir", "--log_dir", dest="log_dir", type=str, default=None)
    parser.add_argument("--quality-checkpoint", dest="quality_checkpoint", action="store_true", default=None)
    parser.add_argument("--no-quality-checkpoint", dest="quality_checkpoint", action="store_false")
    parser.add_argument("--quality-eval-samples", "--quality_eval_samples", dest="quality_eval_samples", type=int, default=12)
    parser.add_argument("--quality-min-delta", "--quality_min_delta", dest="quality_min_delta", type=float, default=0.0005)
    parser.add_argument("--complex-weight", "--complex_weight", dest="complex_weight", type=float, default=None)
    parser.add_argument("--magnitude-weight", "--magnitude_weight", dest="magnitude_weight", type=float, default=None)
    parser.add_argument("--waveform-weight", "--waveform_weight", dest="waveform_weight", type=float, default=None)
    parser.add_argument("--sisdr-weight", "--sisdr_weight", dest="sisdr_weight", type=float, default=None)
    parser.add_argument("--phase-weight", "--phase_weight", dest="phase_weight", type=float, default=None)
    parser.add_argument("--mrstft-weight", "--mrstft_weight", dest="mrstft_weight", type=float, default=None)
    parser.add_argument("--preserve-weight", "--preserve_weight", dest="preserve_weight", type=float, default=None)
    parser.add_argument("--noise-weight", "--noise_weight", dest="noise_weight", type=float, default=None)
    parser.add_argument("--crn-hidden-size", "--crn_hidden_size", dest="crn_hidden_size", type=int, default=128)
    parser.add_argument("--crn-base-channels", "--crn_base_channels", dest="crn_base_channels", type=int, default=16)
    parser.add_argument("--dccrn-hidden-size", "--dccrn_hidden_size", dest="dccrn_hidden_size", type=int, default=192)
    parser.add_argument("--dccrn-bottleneck-layers", "--dccrn_bottleneck_layers", dest="dccrn_bottleneck_layers", type=int, default=1)
    parser.add_argument("--augment", dest="augment", action="store_true", default=None)
    parser.add_argument("--no-augment", dest="augment", action="store_false")
    parser.add_argument("--augment-probability", "--augment_probability", dest="augment_probability", type=float, default=0.9)
    parser.add_argument("--augment-low-snr-probability", "--augment_low_snr_probability", dest="augment_low_snr_probability", type=float, default=0.65)
    parser.add_argument("--augment-snr-min", "--augment_snr_min", dest="augment_snr_min", type=float, default=-10.0)
    parser.add_argument("--augment-snr-max", "--augment_snr_max", dest="augment_snr_max", type=float, default=20.0)
    parser.add_argument("--augment-low-snr-max", "--augment_low_snr_max", dest="augment_low_snr_max", type=float, default=0.0)
    parser.add_argument("--speed-perturb-probability", "--speed_perturb_probability", dest="speed_perturb_probability", type=float, default=0.5)
    parser.add_argument("--speed-min", "--speed_min", dest="speed_min", type=float, default=0.95)
    parser.add_argument("--speed-max", "--speed_max", dest="speed_max", type=float, default=1.05)
    parser.add_argument("--volume-perturb-probability", "--volume_perturb_probability", dest="volume_perturb_probability", type=float, default=0.8)
    parser.add_argument("--volume-min", "--volume_min", dest="volume_min", type=float, default=0.9)
    parser.add_argument("--volume-max", "--volume_max", dest="volume_max", type=float, default=1.1)
    parser.add_argument("--reverb-probability", "--reverb_probability", dest="reverb_probability", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(DEFAULT_CONFIG.train.seed)

    device = select_device(args.device)
    dataset_root = resolve_dataset_root(args.dataset_root)
    batch_size = args.batch_size or default_batch_size(args.model)
    epochs_phase1 = args.epochs_phase1
    epochs_phase2 = args.epochs_phase2
    if epochs_phase1 is None and epochs_phase2 is None:
        epochs_phase1 = 0
        epochs_phase2 = args.epochs if args.epochs is not None else (100 if args.model == "dccrn" else DEFAULT_CONFIG.train.max_epochs)
    else:
        epochs_phase1 = epochs_phase1 or 0
        epochs_phase2 = epochs_phase2 or 0

    total_epochs = epochs_phase1 + epochs_phase2
    patience = args.patience if args.patience is not None else (18 if args.model == "dccrn" else DEFAULT_CONFIG.train.patience)
    min_delta = args.min_delta if args.min_delta is not None else (0.0003 if args.model == "dccrn" else 0.0005)
    learning_rate = args.learning_rate if args.learning_rate is not None else (1e-4 if args.model == "dccrn" else 1e-3)
    weight_decay = args.weight_decay if args.weight_decay is not None else (1e-5 if args.model == "dccrn" else DEFAULT_CONFIG.train.weight_decay)
    accumulate_steps = args.accumulate_steps if args.accumulate_steps is not None else (4 if args.model == "dccrn" else 1)
    loss_weights = build_loss_weights(args, args.model)
    is_smoke = args.subset is not None or total_epochs <= 3
    augment_config = build_augment_config(args)
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    use_quality_checkpoint = args.quality_checkpoint if args.quality_checkpoint is not None else args.model == "dccrn"

    checkpoint_root = Path(args.checkpoint_dir) if args.checkpoint_dir else DEFAULT_CONFIG.paths.repo_root / ("checkpoints_smoke" if is_smoke else "checkpoints")
    log_root = Path(args.log_dir) if args.log_dir else DEFAULT_CONFIG.paths.outputs_root / ("training_logs_smoke" if is_smoke else "training_logs")
    checkpoint_dir = ensure_directory(checkpoint_root)
    log_dir = ensure_directory(log_root)
    checkpoint_path = checkpoint_dir / f"{args.model}_best.pt"
    log_path = log_dir / f"{args.model}_training_log.csv"

    model = build_model(
        args.model,
        dccrn_hidden_size=args.dccrn_hidden_size,
        dccrn_bottleneck_layers=args.dccrn_bottleneck_layers,
        crn_hidden_size=args.crn_hidden_size,
        crn_base_channels=args.crn_base_channels,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6)
    train_loader, valid_loader = build_loaders(dataset_root, batch_size, args.segment_samples, args.subset)

    print(f"Training {args.model} on {dataset_root}")
    print(f"Device={device}, batch_size={batch_size}, segment_samples={args.segment_samples}, subset={args.subset}")
    print(f"Phase1={epochs_phase1}, phase2={epochs_phase2}, lr={learning_rate}, patience={patience}")
    print(
        f"CRN hidden_size={args.crn_hidden_size}, base_channels={args.crn_base_channels}"
    )
    print(
        f"DCCRN hidden_size={args.dccrn_hidden_size}, "
        f"bottleneck_layers={args.dccrn_bottleneck_layers}, base_loss_weights={loss_weights}"
    )
    print(f"AMP={use_amp}, accumulate_steps={accumulate_steps}")
    print(f"Augmentation={augment_config}")
    print(f"Quality checkpoint={use_quality_checkpoint}, quality_eval_samples={args.quality_eval_samples}")
    print(f"Checkpoint={checkpoint_path}")
    print(f"Training log={log_path}")

    fieldnames = [
        "epoch",
        "phase",
        "train_total_loss",
        "valid_total_loss",
        "valid_complex_loss",
        "valid_magnitude_loss",
        "valid_waveform_l1",
        "valid_si_sdr_loss",
        "valid_phase_loss",
        "valid_mrstft_loss",
        "valid_preserve_loss",
        "valid_noise_loss",
        "quality_pesq",
        "quality_stoi",
        "quality_si_sdr",
        "quality_score",
        "best_quality_score",
        "quality_samples",
        "best_valid_loss",
        "saved_checkpoint",
        "selection_metric",
        "patience",
        "learning_rate",
        "batch_size",
        "segment_samples",
        "subset",
        "crn_hidden_size",
        "crn_base_channels",
        "dccrn_hidden_size",
        "dccrn_bottleneck_layers",
    ]
    best_loss = float("inf")
    best_quality_score = -float("inf")
    patience_counter = 0

    with log_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        epoch_index = 0
        phases = [("phase1", epochs_phase1, args.phase_scale_stage1), ("phase2", epochs_phase2, args.phase_scale_stage2)]

        for phase_name, phase_epochs, phase_scale in phases:
            if phase_epochs <= 0:
                continue
            if args.model == "dccrn" and hasattr(model, "phase_scale"):
                model.phase_scale = phase_scale
            print(f"=== {phase_name}: phase_scale={phase_scale} ===")
            patience_counter = 0

            for _ in range(phase_epochs):
                epoch_index += 1
                effective_weights = phase_adjusted_loss_weights(loss_weights, args.model, phase_name)
                train_metrics = run_epoch(
                    model,
                    train_loader,
                    optimizer,
                    args.model,
                    device,
                    effective_weights,
                    accumulate_steps,
                    augment_config=augment_config,
                    scaler=scaler,
                    use_amp=use_amp,
                )
                valid_metrics = run_epoch(
                    model,
                    valid_loader,
                    None,
                    args.model,
                    device,
                    effective_weights,
                    accumulate_steps,
                )
                valid_loss = valid_metrics["total_loss"]
                quality_metrics = {
                    "quality_pesq": float("nan"),
                    "quality_stoi": float("nan"),
                    "quality_si_sdr": float("nan"),
                    "quality_score": float("nan"),
                    "quality_samples": 0.0,
                }
                if use_quality_checkpoint:
                    quality_metrics = evaluate_quality_score(
                        model=model,
                        loader=valid_loader,
                        model_name=args.model,
                        device=device,
                        max_samples=args.quality_eval_samples,
                    )
                saved_by_quality = use_quality_checkpoint and quality_metrics["quality_score"] > (
                    best_quality_score + args.quality_min_delta
                )
                saved_by_loss = (not use_quality_checkpoint) and valid_loss < (best_loss - min_delta)
                saved = saved_by_quality or saved_by_loss
                if saved:
                    best_loss = min(best_loss, valid_loss)
                    if use_quality_checkpoint:
                        best_quality_score = quality_metrics["quality_score"]
                    else:
                        best_quality_score = max(best_quality_score, quality_metrics["quality_score"])
                    patience_counter = 0
                    save_checkpoint(
                        checkpoint_path,
                        model,
                        optimizer,
                        epoch_index,
                        valid_loss,
                        args,
                        quality_metrics,
                        active_phase_scale=phase_scale,
                    )
                else:
                    patience_counter += 1
                    best_loss = min(best_loss, valid_loss)
                scheduler.step(valid_loss)
                current_lr = optimizer.param_groups[0]["lr"]

                writer.writerow(
                    {
                        "epoch": epoch_index,
                        "phase": phase_name,
                        "train_total_loss": f"{train_metrics['total_loss']:.6f}",
                        "valid_total_loss": f"{valid_metrics['total_loss']:.6f}",
                        "valid_complex_loss": f"{valid_metrics['complex_loss']:.6f}",
                        "valid_magnitude_loss": f"{valid_metrics['magnitude_loss']:.6f}",
                        "valid_waveform_l1": f"{valid_metrics['waveform_l1']:.6f}",
                        "valid_si_sdr_loss": f"{valid_metrics['si_sdr_loss']:.6f}",
                        "valid_phase_loss": f"{valid_metrics['phase_loss']:.6f}",
                        "valid_mrstft_loss": f"{valid_metrics['mrstft_loss']:.6f}",
                        "valid_preserve_loss": f"{valid_metrics['preserve_loss']:.6f}",
                        "valid_noise_loss": f"{valid_metrics['noise_loss']:.6f}",
                        "quality_pesq": f"{quality_metrics['quality_pesq']:.6f}",
                        "quality_stoi": f"{quality_metrics['quality_stoi']:.6f}",
                        "quality_si_sdr": f"{quality_metrics['quality_si_sdr']:.6f}",
                        "quality_score": f"{quality_metrics['quality_score']:.6f}",
                        "best_quality_score": f"{best_quality_score:.6f}",
                        "quality_samples": int(quality_metrics["quality_samples"]),
                        "best_valid_loss": f"{best_loss:.6f}",
                        "saved_checkpoint": int(saved),
                        "selection_metric": "quality_score" if use_quality_checkpoint else "valid_total_loss",
                        "patience": patience_counter,
                        "learning_rate": current_lr,
                        "batch_size": batch_size,
                        "segment_samples": args.segment_samples,
                        "subset": args.subset or "",
                        "crn_hidden_size": args.crn_hidden_size,
                        "crn_base_channels": args.crn_base_channels,
                        "dccrn_hidden_size": args.dccrn_hidden_size,
                        "dccrn_bottleneck_layers": args.dccrn_bottleneck_layers,
                    }
                )
                handle.flush()
                print(
                    f"Epoch {epoch_index:03d}/{total_epochs:03d} {phase_name} | "
                    f"train={train_metrics['total_loss']:.6f} | valid={valid_loss:.6f} | "
                    f"quality={quality_metrics['quality_score']:.4f} | saved={int(saved)} | "
                    f"lr={current_lr:.2e} | patience={patience_counter}/{patience}"
                )
                if patience_counter >= patience:
                    print("Early stopping triggered.")
                    print(f"Best validation loss: {best_loss:.6f}")
                    return

    print(f"Best validation loss: {best_loss:.6f}")


if __name__ == "__main__":
    main()
