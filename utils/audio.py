from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F


def load_audio(path, sample_rate=16000):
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


def save_audio(path, waveform, sample_rate=16000):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), np.asarray(waveform, dtype=np.float32), sample_rate)

def compute_stft(waveform, n_fft=512, hop_length=256, win_length=512):
    B, T = waveform.shape
    window = torch.hann_window(win_length, device=waveform.device)
    stfts = []
    for b in range(B):
        spec = torch.stft(waveform[b], n_fft=n_fft, hop_length=hop_length,
                          win_length=win_length, window=window, return_complex=True, center=True)
        real = spec.real
        imag = spec.imag
        stfts.append(torch.stack([real, imag], dim=0))
    return torch.stack(stfts, dim=0).to(waveform.device)

def reconstruct_waveform(spec, n_fft=512, hop_length=256, win_length=512, length=None):
    B, _, F, T = spec.shape
    window = torch.hann_window(win_length, device=spec.device)
    waveforms = []
    for b in range(B):
        complex_spec = torch.complex(spec[b,0], spec[b,1])
        wav = torch.istft(complex_spec, n_fft=n_fft, hop_length=hop_length,
                          win_length=win_length, window=window, length=length, center=True)
        waveforms.append(wav)
    return torch.stack(waveforms, dim=0)
