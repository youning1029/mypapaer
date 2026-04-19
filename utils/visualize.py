from __future__ import annotations

from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from config import AudioConfig, DEFAULT_CONFIG

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _save_figure(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    return path


def plot_waveform_pair(
    clean_waveform: np.ndarray,
    noisy_waveform: np.ndarray,
    sample_rate: int,
    output_path: str | Path,
    title: str,
) -> Path:
    times_clean = np.arange(len(clean_waveform)) / sample_rate
    times_noisy = np.arange(len(noisy_waveform)) / sample_rate
    figure, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=False)
    axes[0].plot(times_clean, clean_waveform, color="#1565c0")
    axes[0].set_title(f"{title} - Clean")
    axes[0].set_ylabel("Amplitude")
    axes[1].plot(times_noisy, noisy_waveform, color="#ef6c00")
    axes[1].set_title(f"{title} - Noisy")
    axes[1].set_ylabel("Amplitude")
    axes[1].set_xlabel("Time (s)")
    return _save_figure(output_path)


def _draw_spectrogram(
    axis: plt.Axes,
    waveform: np.ndarray,
    sample_rate: int,
    audio_config: AudioConfig,
    title: str,
) -> None:
    spectrogram = librosa.stft(
        waveform,
        n_fft=audio_config.n_fft,
        hop_length=audio_config.hop_length,
        win_length=audio_config.win_length,
        window=audio_config.window,
    )
    magnitude_db = librosa.amplitude_to_db(np.abs(spectrogram) + 1e-8, ref=np.max)
    image = librosa.display.specshow(
        magnitude_db,
        sr=sample_rate,
        hop_length=audio_config.hop_length,
        x_axis="time",
        y_axis="linear",
        cmap="magma",
        ax=axis,
    )
    axis.set_title(title)
    return image


def plot_spectrogram(
    waveform: np.ndarray,
    sample_rate: int,
    output_path: str | Path,
    title: str,
    audio_config: AudioConfig = DEFAULT_CONFIG.audio,
) -> Path:
    figure, axis = plt.subplots(figsize=(10, 4))
    image = _draw_spectrogram(axis, waveform, sample_rate, audio_config, title)
    figure.colorbar(image, ax=axis, format="%+2.0f dB")
    return _save_figure(output_path)


def plot_four_panel_spectrogram(
    clean_waveform: np.ndarray,
    noisy_waveform: np.ndarray,
    crn_waveform: np.ndarray,
    dccrn_waveform: np.ndarray,
    sample_rate: int,
    output_path: str | Path,
    title_prefix: str,
    audio_config: AudioConfig = DEFAULT_CONFIG.audio,
) -> Path:
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()
    image = _draw_spectrogram(axes[0], clean_waveform, sample_rate, audio_config, f"{title_prefix} - Clean")
    _draw_spectrogram(axes[1], noisy_waveform, sample_rate, audio_config, f"{title_prefix} - Noisy")
    _draw_spectrogram(axes[2], crn_waveform, sample_rate, audio_config, f"{title_prefix} - CRN")
    _draw_spectrogram(axes[3], dccrn_waveform, sample_rate, audio_config, f"{title_prefix} - DCCRN")
    figure.colorbar(image, ax=axes, shrink=0.8, format="%+2.0f dB")
    return _save_figure(output_path)


def plot_difference_spectrogram(
    reference_waveform: np.ndarray,
    candidate_waveform: np.ndarray,
    sample_rate: int,
    output_path: str | Path,
    title: str,
    audio_config: AudioConfig = DEFAULT_CONFIG.audio,
) -> Path:
    reference_spec = librosa.stft(
        reference_waveform,
        n_fft=audio_config.n_fft,
        hop_length=audio_config.hop_length,
        win_length=audio_config.win_length,
        window=audio_config.window,
    )
    candidate_spec = librosa.stft(
        candidate_waveform,
        n_fft=audio_config.n_fft,
        hop_length=audio_config.hop_length,
        win_length=audio_config.win_length,
        window=audio_config.window,
    )
    min_frames = min(reference_spec.shape[-1], candidate_spec.shape[-1])
    difference = np.abs(candidate_spec[:, :min_frames]) - np.abs(reference_spec[:, :min_frames])

    figure, axis = plt.subplots(figsize=(10, 4))
    image = librosa.display.specshow(
        difference,
        sr=sample_rate,
        hop_length=audio_config.hop_length,
        x_axis="time",
        y_axis="linear",
        cmap="coolwarm",
        ax=axis,
    )
    axis.set_title(title)
    figure.colorbar(image, ax=axis)
    return _save_figure(output_path)
