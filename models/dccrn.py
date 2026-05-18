from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _split_complex_channels(x: Tensor) -> tuple[Tensor, Tensor]:
    channels = x.shape[1] // 2
    return x[:, :channels], x[:, channels:]


def _merge_complex_channels(real: Tensor, imag: Tensor) -> Tensor:
    return torch.cat([real, imag], dim=1)


def _concat_complex_channels(*tensors: Tensor) -> Tensor:
    real_parts = []
    imag_parts = []
    for tensor in tensors:
        real, imag = _split_complex_channels(tensor)
        real_parts.append(real)
        imag_parts.append(imag)
    return _merge_complex_channels(torch.cat(real_parts, dim=1), torch.cat(imag_parts, dim=1))


def _conv_freq_bins(freq_bins: int) -> int:
    return (freq_bins + 1) // 2


def _match_time_freq(x: Tensor, target: Tensor) -> Tensor:
    target_freq, target_frames = target.shape[-2:]
    freq_pad = max(0, target_freq - x.shape[-2])
    time_pad = max(0, target_frames - x.shape[-1])
    if freq_pad or time_pad:
        x = F.pad(x, (0, time_pad, 0, freq_pad))
    return x[..., :target_freq, :target_frames]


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


class ComplexNorm2d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = 8 if channels % 8 == 0 else 1
        self.real_norm = nn.GroupNorm(groups, channels)
        self.imag_norm = nn.GroupNorm(groups, channels)

    def forward(self, x: Tensor) -> Tensor:
        real, imag = _split_complex_channels(x)
        return _merge_complex_channels(self.real_norm(real), self.imag_norm(imag))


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
            ComplexConv2d(in_channels, out_channels, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
            ComplexNorm2d(out_channels),
            ComplexPReLU(out_channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class ComplexDecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, activate: bool = True) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            ComplexConvTranspose2d(in_channels, out_channels, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1))
        ]
        if activate:
            layers.extend([ComplexNorm2d(out_channels), ComplexPReLU(out_channels)])
        self.block = nn.Sequential(*layers)

    def forward(self, x: Tensor, target: Tensor) -> Tensor:
        return _match_time_freq(self.block(x), target)


class ComplexLSTMBlock(nn.Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.real_lstm = nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
        self.imag_lstm = nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
        self.real_proj = nn.Linear(hidden_size * 2, input_size)
        self.imag_proj = nn.Linear(hidden_size * 2, input_size)

    def forward(self, real_seq: Tensor, imag_seq: Tensor) -> tuple[Tensor, Tensor]:
        rr, _ = self.real_lstm(real_seq)
        ri, _ = self.real_lstm(imag_seq)
        ir, _ = self.imag_lstm(real_seq)
        ii, _ = self.imag_lstm(imag_seq)
        return self.real_proj(rr - ii), self.imag_proj(ri + ir)


class DCCRN(nn.Module):
    def __init__(
        self,
        freq_bins: int = 257,
        hidden_size: int = 192,
        bottleneck_layers: int = 1,
        crm_bound: float = 1.5,
        phase_scale: float = 0.25,
        residual_bound: float = 0.75,
        phase_bound: float = 0.5,
        max_gain: float = 2.5,
        bottleneck_residual_scale: float = 0.5,
    ) -> None:
        super().__init__()
        self.freq_bins = freq_bins
        self.hidden_size = hidden_size
        self.bottleneck_layers = bottleneck_layers
        self.crm_bound = crm_bound
        self.phase_scale = phase_scale
        self.residual_bound = residual_bound
        self.phase_bound = phase_bound
        self.max_gain = max_gain
        self.bottleneck_residual_scale = bottleneck_residual_scale

        channels = (16, 32, 64)
        self.enc1 = ComplexEncoderBlock(1, channels[0])
        self.enc2 = ComplexEncoderBlock(channels[0], channels[1])
        self.enc3 = ComplexEncoderBlock(channels[1], channels[2])

        compressed_bins = _conv_freq_bins(_conv_freq_bins(_conv_freq_bins(freq_bins)))
        bottleneck_input_size = channels[2] * compressed_bins
        self.complex_lstm = ComplexLSTMBlock(input_size=bottleneck_input_size, hidden_size=hidden_size)
        self.extra_complex_lstm = nn.ModuleList(
            [
                ComplexLSTMBlock(input_size=bottleneck_input_size, hidden_size=hidden_size)
                for _ in range(max(0, bottleneck_layers - 1))
            ]
        )

        self.dec1 = ComplexDecoderBlock(channels[2], channels[1])
        self.dec2 = ComplexDecoderBlock(channels[1] + channels[1], channels[0])
        self.mask_head = ComplexDecoderBlock(channels[0] + channels[0], 1, activate=False)
        self._init_identity_mask_head()

    def _init_identity_mask_head(self) -> None:
        """
        让未训练模型接近直接输出 noisy，而不是输出随机复数掩码。

        DCCRN 的优化难点之一是复数掩码初始值若围绕 0 波动，会在训练早期
        直接破坏语音主体。这里把最终掩码头初始化为接近 0 的残差，forward
        中再加到单位实值掩码上，使模型从 identity mapping 起步。
        """
        final_layer = self.mask_head.block[0]
        for module in [final_layer.real_deconv, final_layer.imag_deconv]:
            nn.init.normal_(module.weight, mean=0.0, std=1e-4)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, noisy_complex: Tensor) -> Tensor:
        if noisy_complex.ndim != 4 or noisy_complex.shape[1] != 2:
            raise ValueError("DCCRN expects input shaped as [B, 2, F, T].")
        if noisy_complex.shape[2] != self.freq_bins:
            raise ValueError(f"DCCRN was built for {self.freq_bins} freq bins, got {noisy_complex.shape[2]}.")

        enc1 = self.enc1(noisy_complex)
        enc2 = self.enc2(enc1)
        enc3 = self.enc3(enc2)

        real, imag = _split_complex_channels(enc3)
        batch_size, channels, freq_bins, frames = real.shape
        real_seq = real.permute(0, 3, 1, 2).contiguous().view(batch_size, frames, channels * freq_bins)
        imag_seq = imag.permute(0, 3, 1, 2).contiguous().view(batch_size, frames, channels * freq_bins)
        real_seq, imag_seq = self.complex_lstm(real_seq, imag_seq)
        for layer in self.extra_complex_lstm:
            next_real_seq, next_imag_seq = layer(real_seq, imag_seq)
            real_seq = real_seq + self.bottleneck_residual_scale * next_real_seq
            imag_seq = imag_seq + self.bottleneck_residual_scale * next_imag_seq
        real = real_seq.view(batch_size, frames, channels, freq_bins).permute(0, 2, 3, 1).contiguous()
        imag = imag_seq.view(batch_size, frames, channels, freq_bins).permute(0, 2, 3, 1).contiguous()
        bottleneck = _merge_complex_channels(real, imag)

        dec1 = self.dec1(bottleneck, enc2)
        dec2 = self.dec2(_concat_complex_channels(dec1, enc2), enc1)
        mask_residual = self.mask_head(_concat_complex_channels(dec2, enc1), noisy_complex)
        mask_residual = torch.tanh(mask_residual)

        mask_real_delta, mask_imag_delta = _split_complex_channels(mask_residual)
        noisy_real, noisy_imag = _split_complex_channels(noisy_complex)

        # 残差 CRM：初始接近 noisy，训练只学习必要的幅度/相位修正。
        mask_real = 1.0 + self.residual_bound * mask_real_delta
        mask_imag = self.phase_scale * self.phase_bound * mask_imag_delta
        enhanced_real = mask_real * noisy_real - mask_imag * noisy_imag
        enhanced_imag = mask_real * noisy_imag + mask_imag * noisy_real

        noisy_mag = torch.sqrt(noisy_real.pow(2) + noisy_imag.pow(2) + 1e-8)
        enhanced_mag = torch.sqrt(enhanced_real.pow(2) + enhanced_imag.pow(2) + 1e-8)
        gain_limit = self.max_gain * noisy_mag + 1e-6
        scale = torch.minimum(torch.ones_like(enhanced_mag), gain_limit / (enhanced_mag + 1e-8))
        enhanced = _merge_complex_channels(enhanced_real * scale, enhanced_imag * scale)
        return torch.nan_to_num(enhanced, nan=0.0, posinf=0.0, neginf=0.0)

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
