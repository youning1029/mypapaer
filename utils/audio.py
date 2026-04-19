from __future__ import annotations

from pathlib import Path
from typing import Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
from torch import Tensor

from config import AudioConfig, DEFAULT_CONFIG


def load_audio(path: str | Path, sample_rate: int = DEFAULT_CONFIG.audio.sample_rate) -> Tuple[np.ndarray, int]:
    waveform, sr = sf.read(str(path), always_2d=False)
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    if sr != sample_rate:
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=sample_rate)
        sr = sample_rate
    peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
    if peak > 1.0:
        waveform = waveform / peak
    return waveform.astype(np.float32), sr


def save_audio(path: str | Path, waveform: np.ndarray, sample_rate: int = DEFAULT_CONFIG.audio.sample_rate) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), waveform.astype(np.float32), sample_rate)


def pad_or_trim(waveform: np.ndarray, target_length: int) -> np.ndarray:
    if len(waveform) == target_length:
        return waveform.astype(np.float32)
    if len(waveform) > target_length:
        return waveform[:target_length].astype(np.float32)
    padded = np.zeros(target_length, dtype=np.float32)
    padded[: len(waveform)] = waveform
    return padded


def crop_or_pad(
    waveform: np.ndarray,
    target_length: int,
    random_start: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    if len(waveform) == target_length:
        return waveform.astype(np.float32)
    if len(waveform) < target_length:
        return pad_or_trim(waveform, target_length)
    if random_start:
        rng = rng or np.random.default_rng()
        start = int(rng.integers(0, len(waveform) - target_length + 1))
    else:
        start = 0
    return waveform[start : start + target_length].astype(np.float32)


def _prepare_waveform_tensor(waveform: Tensor | np.ndarray) -> Tensor:
    if isinstance(waveform, np.ndarray):
        tensor = torch.from_numpy(waveform.astype(np.float32))
    else:
        tensor = waveform.float()
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    return tensor


def _hann_window(audio_config: AudioConfig, device: torch.device) -> Tensor:
    return torch.hann_window(audio_config.win_length, device=device)


def compute_stft(waveform: Tensor | np.ndarray, audio_config: AudioConfig = DEFAULT_CONFIG.audio) -> Tensor:
    tensor = _prepare_waveform_tensor(waveform)
    window = _hann_window(audio_config, tensor.device)
    return torch.stft(
        tensor,
        n_fft=audio_config.n_fft,
        hop_length=audio_config.hop_length,
        win_length=audio_config.win_length,
        window=window,
        return_complex=True,
        center=True,
    )


def reconstruct_waveform(spectrogram: Tensor, audio_config: AudioConfig = DEFAULT_CONFIG.audio) -> Tensor:
    if spectrogram.ndim == 2:
        spectrogram = spectrogram.unsqueeze(0)
    window = _hann_window(audio_config, spectrogram.device)
    return torch.istft(
        spectrogram,
        n_fft=audio_config.n_fft,
        hop_length=audio_config.hop_length,
        win_length=audio_config.win_length,
        window=window,
        center=True,
    )


def complex_as_channels(spectrogram: Tensor) -> Tensor:
    return torch.stack([spectrogram.real, spectrogram.imag], dim=1)


def channels_as_complex(tensor: Tensor) -> Tensor:
    if tensor.ndim != 4 or tensor.shape[1] != 2:
        raise ValueError("Expected tensor shaped as [B, 2, F, T].")
    return torch.complex(tensor[:, 0], tensor[:, 1])


def spectral_subtraction_enhance(
    noisy_waveform: np.ndarray,
    audio_config: AudioConfig = DEFAULT_CONFIG.audio,
    noise_frames: int = 6,
    alpha: float = 1.0,
    beta: float = 0.02,
) -> np.ndarray:
    noisy_tensor = torch.from_numpy(noisy_waveform).float()
    noisy_spec = compute_stft(noisy_tensor, audio_config=audio_config)[0]
    magnitude = noisy_spec.abs()
    phase = torch.angle(noisy_spec)

    usable_frames = min(noise_frames, magnitude.shape[-1])
    noise_estimate = magnitude[:, :usable_frames].mean(dim=-1, keepdim=True)
    enhanced_magnitude = torch.clamp(magnitude - alpha * noise_estimate, min=beta * magnitude)
    enhanced_spec = torch.polar(enhanced_magnitude, phase).unsqueeze(0)
    enhanced_wave = reconstruct_waveform(enhanced_spec, audio_config=audio_config)[0]
    return enhanced_wave.cpu().numpy().astype(np.float32)


def wiener_filter_enhance(
    noisy_waveform: np.ndarray,
    audio_config: AudioConfig = DEFAULT_CONFIG.audio,
    noise_frames: int = 6,
    floor_gain: float = 0.05,
) -> np.ndarray:
    noisy_tensor = torch.from_numpy(noisy_waveform).float()
    noisy_spec = compute_stft(noisy_tensor, audio_config=audio_config)[0]
    power = noisy_spec.abs().pow(2)
    usable_frames = min(noise_frames, power.shape[-1])
    noise_power = power[:, :usable_frames].mean(dim=-1, keepdim=True)
    signal_power = torch.clamp(power - noise_power, min=1e-8)
    gain = signal_power / (signal_power + noise_power + 1e-8)
    gain = torch.clamp(gain, min=floor_gain, max=1.0)
    enhanced_spec = (gain * noisy_spec).unsqueeze(0)
    enhanced_wave = reconstruct_waveform(enhanced_spec, audio_config=audio_config)[0]
    return enhanced_wave.cpu().numpy().astype(np.float32)
