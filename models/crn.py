from __future__ import annotations

from typing import List, Sequence

import torch
from torch import Tensor, nn


def _downsampled_frequency_bins(freq_bins: int, layers: int) -> int:
    current = freq_bins
    for _ in range(layers):
        current = (current - 1) // 2 + 1
    return current


class CRNEncoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=(5, 3),
                stride=(2, 1),
                padding=(2, 1),
            ),
            nn.BatchNorm2d(out_channels),
            nn.PReLU(out_channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class CRNDecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=(5, 3),
                stride=(2, 1),
                padding=(2, 1),
            ),
            nn.BatchNorm2d(out_channels),
            nn.PReLU(out_channels),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.PReLU(out_channels),
        )

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = x[..., : skip.shape[-2], : skip.shape[-1]]
        x = torch.cat([x, skip], dim=1)
        return self.fuse(x)


class CRNEnhancer(nn.Module):
    def __init__(
        self,
        freq_bins: int = 257,
        encoder_channels: Sequence[int] = (16, 32, 64, 128, 128),
        lstm_hidden_size: int = 256,
        lstm_layers: int = 2,
    ) -> None:
        super().__init__()
        self.freq_bins = freq_bins
        self.encoder_channels = tuple(encoder_channels)

        self.encoders = nn.ModuleList()
        in_channels = 1
        for out_channels in self.encoder_channels:
            self.encoders.append(CRNEncoderBlock(in_channels, out_channels))
            in_channels = out_channels

        reduced_freq_bins = _downsampled_frequency_bins(freq_bins, len(self.encoder_channels))
        bottleneck_size = self.encoder_channels[-1] * reduced_freq_bins

        self.bottleneck = nn.LSTM(
            input_size=bottleneck_size,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
        )
        self.bottleneck_projection = nn.Linear(lstm_hidden_size, bottleneck_size)

        reversed_skips = list(reversed(self.encoder_channels[:-1])) + [1]
        decoder_out_channels = (128, 64, 32, 16, 16)
        self.decoders = nn.ModuleList()
        current_channels = self.encoder_channels[-1]
        for skip_channels, out_channels in zip(reversed_skips, decoder_out_channels):
            self.decoders.append(CRNDecoderBlock(current_channels, skip_channels, out_channels))
            current_channels = out_channels

        self.mask_head = nn.Sequential(
            nn.Conv2d(current_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, noisy_magnitude: Tensor) -> Tensor:
        if noisy_magnitude.ndim == 3:
            noisy_magnitude = noisy_magnitude.unsqueeze(1)

        x = noisy_magnitude
        input_skip = noisy_magnitude
        skips: List[Tensor] = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)

        batch_size, channels, freq_bins, frames = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(batch_size, frames, channels * freq_bins)
        x, _ = self.bottleneck(x)
        x = self.bottleneck_projection(x)
        x = x.view(batch_size, frames, channels, freq_bins).permute(0, 2, 3, 1).contiguous()

        decoder_skips: List[Tensor] = list(reversed(skips[:-1])) + [input_skip]
        for decoder, skip in zip(self.decoders, decoder_skips):
            x = decoder(x, skip)

        mask = self.mask_head(x)
        return mask * noisy_magnitude

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
