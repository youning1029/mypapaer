from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16000
    n_fft: int = 512
    win_length: int = 512
    hop_length: int = 256
    window: str = "hann"
    segment_seconds: float = 2.0

    @property
    def segment_samples(self) -> int:
        return int(self.sample_rate * self.segment_seconds)

    @property
    def freq_bins(self) -> int:
        return self.n_fft // 2 + 1


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    validation_ratio: float = 0.1
    learning_rate: float = 1e-3
    weight_decay: float = 1e-6
    max_epochs: int = 30
    patience: int = 5
    crn_batch_size: int = 8
    dccrn_batch_size: int = 4
    gradient_clip_norm: float = 5.0
    num_workers: int = 0


@dataclass(frozen=True)
class FigureConfig:
    model_complexity: str = "tab_3_1_model_complexity"
    metrics_table: str = "tab_4_1_metrics"
    low_snr_figure: str = "fig_4_1_low_snr_spectrogram.png"
    mid_high_snr_figure: str = "fig_4_2_mid_high_snr_spectrogram.png"
    difference_figure: str = "fig_4_3_crn_dccrn_difference.png"

    @property
    def titles(self) -> Dict[str, str]:
        return {
            "tab_3_1": "表3-1 CRN与DCCRN的参数量、计算复杂度与适用场景比较",
            "tab_4_1": "表4-1 五种方法在VoiceBank+DEMAND测试集上的评价指标对比",
            "fig_4_1": "图4-1 低SNR样本的语谱图对比",
            "fig_4_2": "图4-2 中高SNR样本的语谱图对比",
            "fig_4_3": "图4-3 CRN与DCCRN增强结果的差异谱图",
        }


@dataclass(frozen=True)
class PathConfig:
    repo_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent)
    data_dir_name: str = "data"
    default_dataset_dir_name: str = "voicebank_demand"
    checkpoints_dir_name: str = "checkpoints"
    outputs_dir_name: str = "outputs"
    dataset_root_env: str = "VOICEBANK_DEMAND_ROOT"

    @property
    def data_root(self) -> Path:
        return self.repo_root / self.data_dir_name

    @property
    def default_dataset_root(self) -> Path:
        return self.data_root / self.default_dataset_dir_name

    @property
    def checkpoints_root(self) -> Path:
        return self.repo_root / self.checkpoints_dir_name

    @property
    def outputs_root(self) -> Path:
        return self.repo_root / self.outputs_dir_name


@dataclass(frozen=True)
class ExperimentConfig:
    title: str = "基于深度学习的音频信号增强算法研究"
    keywords_cn: Tuple[str, ...] = ("音频信号增强", "深度学习", "语音增强", "DCCRN")
    keywords_en: Tuple[str, ...] = ("audio signal enhancement", "deep learning", "speech enhancement", "DCCRN")
    methods: Tuple[str, ...] = ("Noisy", "谱减法", "维纳滤波", "CRN", "DCCRN")
    metrics: Tuple[str, ...] = ("PESQ", "STOI", "SI-SDR")
    audio: AudioConfig = field(default_factory=AudioConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    figures: FigureConfig = field(default_factory=FigureConfig)
    paths: PathConfig = field(default_factory=PathConfig)


DEFAULT_CONFIG = ExperimentConfig()


def resolve_dataset_root(explicit_path: str | None = None) -> Path:
    if explicit_path:
        return Path(explicit_path).expanduser().resolve()
    env_path = os.environ.get(DEFAULT_CONFIG.paths.dataset_root_env)
    if env_path:
        return Path(env_path).expanduser().resolve()
    return DEFAULT_CONFIG.paths.default_dataset_root.resolve()


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
