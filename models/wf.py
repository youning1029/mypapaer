from __future__ import annotations

import torch
from torch import Tensor, nn


class WF(nn.Module):
    """维纳滤波。"""

    def __init__(
        self,
        n_fft: int = 512,
        hop_length: int = 256,
        win_length: int = 512,
        noise_frames: int = 6,
        floor_gain: float = 0.05,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.noise_frames = noise_frames
        self.floor_gain = floor_gain

    def forward(self, noisy_waveform: Tensor) -> Tensor:
        if noisy_waveform.ndim == 1:
            noisy_waveform = noisy_waveform.unsqueeze(0)

        window = torch.hann_window(self.win_length, device=noisy_waveform.device)
        spec = torch.stft(
            noisy_waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            return_complex=True,
            center=True,
        )

        power = spec.abs().pow(2)
        usable_frames = min(self.noise_frames, power.shape[-1])
        noise_power = power[..., :usable_frames].mean(dim=-1, keepdim=True)
        signal_power = torch.clamp(power - noise_power, min=1e-8)
        gain = signal_power / (signal_power + noise_power + 1e-8)
        gain = torch.clamp(gain, min=self.floor_gain, max=1.0)

        return torch.istft(
            gain * spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            center=True,
            length=noisy_waveform.shape[-1],
        )
