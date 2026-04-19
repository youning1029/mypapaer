from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _split_complex_channels(x: Tensor) -> Tuple[Tensor, Tensor]:
    channels = x.shape[1] // 2
    return x[:, :channels], x[:, channels:]


def _merge_complex_channels(real: Tensor, imag: Tensor) -> Tensor:
    return torch.cat([real, imag], dim=1)


def _downsampled_frequency_bins(freq_bins: int, layers: int) -> int:
    current = freq_bins
    for _ in range(layers):
        current = (current - 1) // 2 + 1
    return current


def _match_feature_shape(x: Tensor, ref: Tensor) -> Tensor:
    freq_delta = ref.shape[-2] - x.shape[-2]
    time_delta = ref.shape[-1] - x.shape[-1]
    if freq_delta > 0 or time_delta > 0:
        x = F.pad(x, (0, max(time_delta, 0), 0, max(freq_delta, 0)))
    return x[..., : ref.shape[-2], : ref.shape[-1]]


class ComplexConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, **kwargs) -> None:
        super().__init__()
        self.real_conv = nn.Conv2d(in_channels, out_channels, **kwargs)
        self.imag_conv = nn.Conv2d(in_channels, out_channels, **kwargs)

    def forward(self, x: Tensor) -> Tensor:
        real, imag = _split_complex_channels(x)
        out_real = self.real_conv(real) - self.imag_conv(imag)
        out_imag = self.real_conv(imag) + self.imag_conv(real)
        return _merge_complex_channels(out_real, out_imag)


class ComplexConvTranspose2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, **kwargs) -> None:
        super().__init__()
        self.real_deconv = nn.ConvTranspose2d(in_channels, out_channels, **kwargs)
        self.imag_deconv = nn.ConvTranspose2d(in_channels, out_channels, **kwargs)

    def forward(self, x: Tensor) -> Tensor:
        real, imag = _split_complex_channels(x)
        out_real = self.real_deconv(real) - self.imag_deconv(imag)
        out_imag = self.real_deconv(imag) + self.imag_deconv(real)
        return _merge_complex_channels(out_real, out_imag)


class ComplexBatchNorm2d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.real_bn = nn.BatchNorm2d(channels)
        self.imag_bn = nn.BatchNorm2d(channels)

    def forward(self, x: Tensor) -> Tensor:
        real, imag = _split_complex_channels(x)
        return _merge_complex_channels(self.real_bn(real), self.imag_bn(imag))


class ComplexPReLU(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.real_act = nn.PReLU(channels)
        self.imag_act = nn.PReLU(channels)

    def forward(self, x: Tensor) -> Tensor:
        real, imag = _split_complex_channels(x)
        return _merge_complex_channels(self.real_act(real), self.imag_act(imag))


class ComplexEncoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ComplexConv2d(
                in_channels,
                out_channels,
                kernel_size=(5, 3),
                stride=(2, 1),
                padding=(2, 1),
            ),
            ComplexBatchNorm2d(out_channels),
            ComplexPReLU(out_channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class ComplexDecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.Sequential(
            ComplexConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=(5, 3),
                stride=(2, 1),
                padding=(2, 1),
            ),
            ComplexBatchNorm2d(out_channels),
            ComplexPReLU(out_channels),
        )
        self.fuse = nn.Sequential(
            ComplexConv2d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1),
            ComplexBatchNorm2d(out_channels),
            ComplexPReLU(out_channels),
        )

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = self.up(x)
        x = _match_feature_shape(x, skip)
        x = torch.cat([x, skip], dim=1)
        return self.fuse(x)


class ComplexLSTMBlock(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1) -> None:
        super().__init__()
        self.real_lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.imag_lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.real_projection = nn.Linear(hidden_size, input_size)
        self.imag_projection = nn.Linear(hidden_size, input_size)

    def forward(self, real_seq: Tensor, imag_seq: Tensor) -> Tuple[Tensor, Tensor]:
        rr, _ = self.real_lstm(real_seq)
        ri, _ = self.real_lstm(imag_seq)
        ir, _ = self.imag_lstm(real_seq)
        ii, _ = self.imag_lstm(imag_seq)
        out_real = self.real_projection(rr - ii)
        out_imag = self.imag_projection(ri + ir)
        return out_real, out_imag


class DCCRNEnhancer(nn.Module):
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
        current_channels = 1
        for out_channels in self.encoder_channels:
            self.encoders.append(ComplexEncoderBlock(current_channels, out_channels))
            current_channels = out_channels

        reduced_freq_bins = _downsampled_frequency_bins(freq_bins, len(self.encoder_channels))
        bottleneck_size = self.encoder_channels[-1] * reduced_freq_bins
        self.complex_lstm = ComplexLSTMBlock(
            input_size=bottleneck_size,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_layers,
        )

        reversed_skips = list(reversed(self.encoder_channels[:-1])) + [1]
        decoder_out_channels = (128, 64, 32, 16, 16)
        self.decoders = nn.ModuleList()
        for skip_channels, out_channels in zip(reversed_skips, decoder_out_channels):
            self.decoders.append(ComplexDecoderBlock(current_channels, skip_channels, out_channels))
            current_channels = out_channels

        self.output_head = ComplexConv2d(current_channels, 1, kernel_size=1, padding=0)

    def forward(self, noisy_complex: Tensor) -> Tensor:
        if noisy_complex.ndim != 4 or noisy_complex.shape[1] != 2:
            raise ValueError("DCCRNEnhancer expects input shaped as [B, 2, F, T].")

        x = noisy_complex
        input_skip = noisy_complex
        skips: List[Tensor] = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)

        real, imag = _split_complex_channels(x)
        batch_size, channels, freq_bins, frames = real.shape
        real_seq = real.permute(0, 3, 1, 2).contiguous().view(batch_size, frames, channels * freq_bins)
        imag_seq = imag.permute(0, 3, 1, 2).contiguous().view(batch_size, frames, channels * freq_bins)

        real_seq, imag_seq = self.complex_lstm(real_seq, imag_seq)
        real = real_seq.view(batch_size, frames, channels, freq_bins).permute(0, 2, 3, 1).contiguous()
        imag = imag_seq.view(batch_size, frames, channels, freq_bins).permute(0, 2, 3, 1).contiguous()
        x = _merge_complex_channels(real, imag)

        decoder_skips: List[Tensor] = list(reversed(skips[:-1])) + [input_skip]
        for decoder, skip in zip(self.decoders, decoder_skips):
            x = decoder(x, skip)

        enhanced = self.output_head(x)
        enhanced = _match_feature_shape(enhanced, noisy_complex)
        return enhanced + noisy_complex

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
