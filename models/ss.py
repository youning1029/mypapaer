from __future__ import annotations

import torch
from torch import Tensor, nn


class SS(nn.Module):
    """谱减法。"""

    def __init__(
        self,
        n_fft: int = 512,
        hop_length: int = 256,
        win_length: int = 512,
        noise_frames: int = 6,
        alpha: float = 4.0,
        beta: float = 0.02,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.noise_frames = noise_frames
        self.alpha = alpha
        self.beta = beta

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

        magnitude = spec.abs()
        phase = torch.angle(spec)
        usable_frames = min(self.noise_frames, magnitude.shape[-1])
        noise_mag = magnitude[..., :usable_frames].mean(dim=-1, keepdim=True)

        enhanced_mag = torch.clamp(
            magnitude - self.alpha * noise_mag,
            min=self.beta * magnitude,
        )
        enhanced_spec = torch.polar(enhanced_mag, phase)

        return torch.istft(
            enhanced_spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            center=True,
            length=noisy_waveform.shape[-1],
        )
