from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
from torch import Tensor
from torch.utils.data import Dataset

from config import DEFAULT_CONFIG, ensure_directory, resolve_dataset_root
from utils.audio import load_audio
from utils.visualize import plot_waveform_pair


@dataclass(frozen=True)
class AudioPair:
    """一对 clean/noisy 音频路径。"""

    clean_path: Path
    noisy_path: Path

    @property
    def stem(self) -> str:
        """样本文件名，不含扩展名。"""
        return self.clean_path.stem


def _candidate_directories(dataset_root: Path, split: str) -> List[Tuple[Path, Path]]:
    """
    返回可能的数据集目录组合。
    兼容 16k 目录名和原始目录名两种情况。
    """
    split = split.lower()

    if split == "train":
        candidates = [
            ("clean_trainset_28spk_wav_16k", "noisy_trainset_28spk_wav_16k"),
            ("clean_trainset_28spk_wav", "noisy_trainset_28spk_wav"),
        ]
    elif split == "test":
        candidates = [
            ("clean_testset_wav_16k", "noisy_testset_wav_16k"),
            ("clean_testset_wav", "noisy_testset_wav"),
        ]
    else:
        raise ValueError(f"Unsupported split: {split}")

    return [(dataset_root / clean_dir, dataset_root / noisy_dir) for clean_dir, noisy_dir in candidates]


def discover_split_pairs(dataset_root: str | Path, split: str) -> List[AudioPair]:
    """
    寻找 clean/noisy 成对音频。
    通过文件名 stem 匹配，确保 clean 和 noisy 是同一条语音。
    """
    root = Path(dataset_root)

    for clean_dir, noisy_dir in _candidate_directories(root, split):
        if clean_dir.exists() and noisy_dir.exists():
            clean_files = {path.stem: path for path in sorted(clean_dir.glob("*.wav"))}
            noisy_files = {path.stem: path for path in sorted(noisy_dir.glob("*.wav"))}

            common_stems = sorted(set(clean_files) & set(noisy_files))

            if common_stems:
                return [AudioPair(clean_files[stem], noisy_files[stem]) for stem in common_stems]

    raise FileNotFoundError(
        f"Failed to locate VoiceBank+DEMAND split '{split}' under {root}. "
        "Please verify the dataset directory names."
    )


def split_train_validation(
    train_pairs: Sequence[AudioPair],
    validation_ratio: float = DEFAULT_CONFIG.train.validation_ratio,
    seed: int = DEFAULT_CONFIG.train.seed,
) -> Tuple[List[AudioPair], List[AudioPair]]:
    """
    将训练集划分为训练子集和验证子集。
    默认 90% 训练，10% 验证。
    """
    pairs = list(train_pairs)
    random.Random(seed).shuffle(pairs)

    validation_count = max(1, int(len(pairs) * validation_ratio))

    validation_pairs = sorted(pairs[:validation_count], key=lambda pair: pair.stem)
    train_subset = sorted(pairs[validation_count:], key=lambda pair: pair.stem)

    return train_subset, validation_pairs


def crop_pair_same_start(
    clean_waveform: np.ndarray,
    noisy_waveform: np.ndarray,
    target_length: int,
    random_start: bool,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    对 clean/noisy 使用同一个起点裁剪。

    这个函数非常关键：
    之前如果 clean 和 noisy 分别随机裁剪，会导致两者时间片段错位，
    模型就会学到错误的输入输出对应关系。
    """
    usable_length = min(len(clean_waveform), len(noisy_waveform))

    clean_waveform = clean_waveform[:usable_length]
    noisy_waveform = noisy_waveform[:usable_length]

    if usable_length >= target_length:
        if random_start:
            start = int(rng.integers(0, usable_length - target_length + 1))
        else:
            start = 0

        end = start + target_length

        return (
            clean_waveform[start:end].astype(np.float32),
            noisy_waveform[start:end].astype(np.float32),
        )

    clean_padded = np.zeros(target_length, dtype=np.float32)
    noisy_padded = np.zeros(target_length, dtype=np.float32)

    clean_padded[:usable_length] = clean_waveform[:usable_length]
    noisy_padded[:usable_length] = noisy_waveform[:usable_length]

    return clean_padded, noisy_padded


class SpeechDataset(Dataset[dict[str, Tensor | str]]):
    """
    PyTorch 数据集类。
    每次返回一对 clean/noisy waveform。
    """

    def __init__(
        self,
        pairs: Sequence[AudioPair],
        segment_samples: int | None = DEFAULT_CONFIG.audio.segment_samples,
        sample_rate: int = DEFAULT_CONFIG.audio.sample_rate,
        random_chunk: bool = True,
        seed: int = DEFAULT_CONFIG.train.seed,
    ) -> None:
        self.pairs = list(pairs)
        self.segment_samples = segment_samples
        self.sample_rate = sample_rate
        self.random_chunk = random_chunk
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, Tensor | str]:
        pair = self.pairs[index]

        clean_waveform, clean_sr = load_audio(pair.clean_path, sample_rate=self.sample_rate)
        noisy_waveform, noisy_sr = load_audio(pair.noisy_path, sample_rate=self.sample_rate)

        if clean_sr != self.sample_rate or noisy_sr != self.sample_rate:
            raise ValueError(f"Sample rate mismatch for {pair.stem}.")

        usable_length = min(len(clean_waveform), len(noisy_waveform))

        clean_waveform = clean_waveform[:usable_length]
        noisy_waveform = noisy_waveform[:usable_length]

        if self.segment_samples is not None:
            clean_waveform, noisy_waveform = crop_pair_same_start(
                clean_waveform=clean_waveform,
                noisy_waveform=noisy_waveform,
                target_length=self.segment_samples,
                random_start=self.random_chunk,
                rng=self.rng,
            )

        return {
            "clean_waveform": torch.from_numpy(clean_waveform.astype(np.float32)),
            "noisy_waveform": torch.from_numpy(noisy_waveform.astype(np.float32)),
            "stem": pair.stem,
        }


def validate_dataset_samples(
    dataset_root: str | Path,
    split: str = "train",
    sample_size: int = 5,
    seed: int = DEFAULT_CONFIG.train.seed,
    output_dir: str | Path | None = None,
) -> List[dict[str, object]]:
    """
    随机抽取若干样本，检查路径、采样率、长度和幅度。
    同时保存 clean/noisy 波形对比图。
    """
    root = Path(dataset_root)
    output_dir = ensure_directory(Path(output_dir or DEFAULT_CONFIG.paths.outputs_root / "dataset_check"))

    pairs = discover_split_pairs(root, split=split)
    sample_size = min(sample_size, len(pairs))
    sampled_pairs = random.Random(seed).sample(pairs, sample_size)

    reports: List[dict[str, object]] = []

    for pair in sampled_pairs:
        clean_info = sf.info(str(pair.clean_path))
        noisy_info = sf.info(str(pair.noisy_path))

        clean_waveform, clean_sr = load_audio(pair.clean_path)
        noisy_waveform, noisy_sr = load_audio(pair.noisy_path)

        usable_length = min(len(clean_waveform), len(noisy_waveform))
        clean_waveform = clean_waveform[:usable_length]
        noisy_waveform = noisy_waveform[:usable_length]

        report = {
            "stem": pair.stem,
            "clean_path": str(pair.clean_path),
            "noisy_path": str(pair.noisy_path),
            "clean_sr_raw": clean_info.samplerate,
            "noisy_sr_raw": noisy_info.samplerate,
            "clean_sr": clean_sr,
            "noisy_sr": noisy_sr,
            "clean_len": len(clean_waveform),
            "noisy_len": len(noisy_waveform),
            "clean_max_abs": float(np.max(np.abs(clean_waveform))) if len(clean_waveform) else 0.0,
            "noisy_max_abs": float(np.max(np.abs(noisy_waveform))) if len(noisy_waveform) else 0.0,
        }

        reports.append(report)

        print(f"[CHECK] {pair.stem}")
        print(f"  clean_path: {pair.clean_path}")
        print(f"  noisy_path: {pair.noisy_path}")
        print(f"  clean_sr_raw/noisy_sr_raw: {clean_info.samplerate}/{noisy_info.samplerate}")
        print(f"  clean_sr/noisy_sr: {clean_sr}/{noisy_sr}")
        print(f"  clean_len/noisy_len: {len(clean_waveform)}/{len(noisy_waveform)}")
        print(f"  clean_max_abs/noisy_max_abs: {report['clean_max_abs']:.6f}/{report['noisy_max_abs']:.6f}")

        if clean_sr != DEFAULT_CONFIG.audio.sample_rate or noisy_sr != DEFAULT_CONFIG.audio.sample_rate:
            raise ValueError(f"{pair.stem} sample rate is not 16 kHz.")

        if len(clean_waveform) != len(noisy_waveform):
            raise ValueError(f"{pair.stem} length mismatch between clean and noisy waveforms.")

        if report["clean_max_abs"] > 1.1 or report["noisy_max_abs"] > 1.1:
            raise ValueError(f"{pair.stem} waveform amplitude exceeds expected range.")

        plot_waveform_pair(
            clean_waveform=clean_waveform,
            noisy_waveform=noisy_waveform,
            sample_rate=DEFAULT_CONFIG.audio.sample_rate,
            output_path=output_dir / f"{pair.stem}_waveform_check.png",
            title=f"Dataset Check - {pair.stem}",
        )

    return reports


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VoiceBank+DEMAND dataset utilities.")

    parser.add_argument("--dataset-root", type=str, default=None, help="Dataset root directory.")
    parser.add_argument("--split", type=str, default="train", choices=["train", "test"])
    parser.add_argument("--check", action="store_true", help="Run dataset validation.")
    parser.add_argument("--sample-size", type=int, default=5, help="Number of pairs to validate.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save waveform checks.")

    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    dataset_root = resolve_dataset_root(args.dataset_root)

    if args.check:
        validate_dataset_samples(
            dataset_root=dataset_root,
            split=args.split,
            sample_size=args.sample_size,
            output_dir=args.output_dir,
        )
        print("Dataset validation completed successfully.")
        return

    parser.print_help()


if __name__ == "__main__":
    main()