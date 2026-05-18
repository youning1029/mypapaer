from __future__ import annotations

import torch
from torch import Tensor, nn


class CRN(nn.Module):
    """实值 CRN：输入 noisy 幅度谱，输出增强幅度谱。"""

    def __init__(self, freq_bins: int = 257, hidden_size: int = 128, base_channels: int = 16) -> None:
        super().__init__()
        self.freq_bins = freq_bins
        self.hidden_size = hidden_size
        self.base_channels = base_channels
        mid_channels = base_channels * 2

        self.encoder = nn.Sequential(
            nn.Conv2d(1, base_channels, kernel_size=(5, 5), padding=2),
            nn.BatchNorm2d(base_channels),
            nn.PReLU(base_channels),
            nn.Conv2d(base_channels, mid_channels, kernel_size=(5, 5), padding=2),
            nn.BatchNorm2d(mid_channels),
            nn.PReLU(mid_channels),
        )

        self.rnn = nn.LSTM(
            input_size=mid_channels * freq_bins,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.proj = nn.Linear(hidden_size * 2, mid_channels * freq_bins)

        self.decoder = nn.Sequential(
            nn.Conv2d(mid_channels, base_channels, kernel_size=(5, 5), padding=2),
            nn.BatchNorm2d(base_channels),
            nn.PReLU(base_channels),
            nn.Conv2d(base_channels, 1, kernel_size=(5, 5), padding=2),
            nn.Sigmoid(),
        )

    def forward(self, noisy_magnitude: Tensor) -> Tensor:
        if noisy_magnitude.ndim == 3:
            noisy_magnitude = noisy_magnitude.unsqueeze(1)
        if noisy_magnitude.ndim != 4 or noisy_magnitude.shape[1] != 1:
            raise ValueError("CRN expects input shaped as [B, 1, F, T].")

        x = self.encoder(noisy_magnitude)
        batch_size, channels, freq_bins, frames = x.shape
        if freq_bins != self.freq_bins:
            raise ValueError(f"CRN was built for {self.freq_bins} freq bins, got {freq_bins}.")

        x = x.permute(0, 3, 1, 2).contiguous().view(batch_size, frames, channels * freq_bins)
        x, _ = self.rnn(x)
        x = self.proj(x)
        x = x.view(batch_size, frames, channels, freq_bins).permute(0, 2, 3, 1).contiguous()

        mask = self.decoder(x)
        return mask * noisy_magnitude

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
