from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DEFAULT_CONFIG, ensure_directory, resolve_dataset_root
from dataset import discover_split_pairs
from utils.audio import load_audio, save_audio


SCENES = ("low_snr", "nonstationary", "reverb", "long_sentence")


def normalize_pair(clean: np.ndarray, noisy: np.ndarray, peak: float = 0.99) -> tuple[np.ndarray, np.ndarray]:
    max_abs = max(float(np.max(np.abs(clean))) if clean.size else 0.0, float(np.max(np.abs(noisy))) if noisy.size else 0.0)
    if max_abs > peak:
        scale = peak / max_abs
        clean = clean * scale
        noisy = noisy * scale
    return clean.astype(np.float32), noisy.astype(np.float32)


def fit_length(waveform: np.ndarray, length: int, rng: random.Random) -> np.ndarray:
    if len(waveform) == length:
        return waveform.astype(np.float32)
    if len(waveform) > length:
        start = rng.randint(0, len(waveform) - length)
        return waveform[start : start + length].astype(np.float32)
    repeat_count = int(np.ceil(length / max(1, len(waveform))))
    return np.tile(waveform, repeat_count)[:length].astype(np.float32)


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    clean_power = float(np.mean(clean**2)) + 1e-8
    noise_power = float(np.mean(noise**2)) + 1e-8
    target_noise_power = clean_power / (10.0 ** (snr_db / 10.0))
    scale = np.sqrt(target_noise_power / noise_power)
    return (clean + noise * scale).astype(np.float32)


def apply_nonstationary_envelope(noise: np.ndarray, rng: random.Random, sample_rate: int) -> np.ndarray:
    envelope = np.full(len(noise), 0.25, dtype=np.float32)
    burst_count = rng.randint(4, 9)
    for _ in range(burst_count):
        burst_length = rng.randint(int(0.04 * sample_rate), int(0.18 * sample_rate))
        start = rng.randint(0, max(0, len(noise) - burst_length))
        window = np.hanning(burst_length).astype(np.float32)
        envelope[start : start + burst_length] += rng.uniform(0.8, 1.8) * window
    return (noise * envelope).astype(np.float32)


def simple_reverb(waveform: np.ndarray, rng: random.Random, sample_rate: int) -> np.ndarray:
    rir_length = rng.randint(int(0.025 * sample_rate), int(0.08 * sample_rate))
    time = np.arange(rir_length, dtype=np.float32)
    decay = np.exp(-time / max(1.0, rir_length * rng.uniform(0.25, 0.55))).astype(np.float32)
    rir = 0.04 * np.asarray([rng.gauss(0.0, 1.0) for _ in range(rir_length)], dtype=np.float32) * decay
    rir[0] = 1.0
    rir = rir / (np.sum(np.abs(rir)) + 1e-8)
    return np.convolve(waveform, rir, mode="full")[: len(waveform)].astype(np.float32)


def collect_clean_pool(
    dataset_root: Path,
    split: str,
    rng: random.Random,
    limit: int | None = None,
) -> list[tuple[str, np.ndarray]]:
    pool = []
    pairs = discover_split_pairs(dataset_root, split=split)
    rng.shuffle(pairs)
    if limit is not None:
        pairs = pairs[:limit]
    for pair in pairs:
        waveform, _ = load_audio(pair.clean_path, sample_rate=DEFAULT_CONFIG.audio.sample_rate)
        pool.append((pair.stem, waveform))
    return pool


def collect_noise_pool(dataset_root: Path, rng: random.Random, limit: int = 600) -> list[tuple[str, np.ndarray]]:
    pool = []
    pairs = []
    for split in ("train", "test"):
        pairs.extend(discover_split_pairs(dataset_root, split=split))
    rng.shuffle(pairs)
    for pair in pairs[:limit]:
        clean, _ = load_audio(pair.clean_path, sample_rate=DEFAULT_CONFIG.audio.sample_rate)
        noisy, _ = load_audio(pair.noisy_path, sample_rate=DEFAULT_CONFIG.audio.sample_rate)
        length = min(len(clean), len(noisy))
        if length:
            pool.append((pair.stem, (noisy[:length] - clean[:length]).astype(np.float32)))
    if not pool:
        raise ValueError("No noise samples could be derived from clean/noisy pairs.")
    return pool


def build_short_sample(
    scene: str,
    index: int,
    clean_pool: list[tuple[str, np.ndarray]],
    noise_pool: list[tuple[str, np.ndarray]],
    rng: random.Random,
    segment_samples: int,
) -> dict[str, object]:
    clean_stem, clean_raw = clean_pool[index % len(clean_pool)]
    noise_stem, noise_raw = noise_pool[rng.randrange(len(noise_pool))]
    clean = fit_length(clean_raw, segment_samples, rng)
    noise = fit_length(noise_raw, segment_samples, rng)

    if scene == "low_snr":
        snr_db = rng.uniform(-10.0, 0.0)
    elif scene == "nonstationary":
        noise = apply_nonstationary_envelope(noise, rng, DEFAULT_CONFIG.audio.sample_rate)
        snr_db = rng.uniform(-5.0, 5.0)
    elif scene == "reverb":
        clean = simple_reverb(clean, rng, DEFAULT_CONFIG.audio.sample_rate)
        noise = simple_reverb(noise, rng, DEFAULT_CONFIG.audio.sample_rate)
        snr_db = rng.uniform(0.0, 10.0)
    else:
        raise ValueError(f"Unsupported short scene: {scene}")

    noisy = mix_at_snr(clean, noise, snr_db)
    clean, noisy = normalize_pair(clean, noisy)
    return {
        "stem": f"{scene}_{index:03d}",
        "scene": scene,
        "snr_db": snr_db,
        "duration": len(clean) / DEFAULT_CONFIG.audio.sample_rate,
        "clean": clean,
        "noisy": noisy,
        "clean_source": clean_stem,
        "noise_source": noise_stem,
    }


def build_long_sample(
    index: int,
    clean_pool: list[tuple[str, np.ndarray]],
    noise_pool: list[tuple[str, np.ndarray]],
    rng: random.Random,
    target_seconds: float,
) -> dict[str, object]:
    target_samples = int(target_seconds * DEFAULT_CONFIG.audio.sample_rate)
    clean_parts = []
    source_stems = []
    while sum(len(part) for part in clean_parts) < target_samples:
        clean_stem, clean_raw = clean_pool[rng.randrange(len(clean_pool))]
        source_stems.append(clean_stem)
        clean_parts.append(clean_raw)
    clean = np.concatenate(clean_parts)[:target_samples].astype(np.float32)
    noise_stem, noise_raw = noise_pool[rng.randrange(len(noise_pool))]
    noise = fit_length(noise_raw, target_samples, rng)
    snr_db = rng.uniform(0.0, 10.0)
    noisy = mix_at_snr(clean, noise, snr_db)
    clean, noisy = normalize_pair(clean, noisy)
    return {
        "stem": f"long_sentence_{index:03d}",
        "scene": "long_sentence",
        "snr_db": snr_db,
        "duration": len(clean) / DEFAULT_CONFIG.audio.sample_rate,
        "clean": clean,
        "noisy": noisy,
        "clean_source": "+".join(source_stems[:4]),
        "noise_source": noise_stem,
    }


def write_sample(sample: dict[str, object], clean_dir: Path, noisy_dir: Path, rows: list[dict[str, object]]) -> None:
    stem = str(sample["stem"])
    clean_path = clean_dir / f"{stem}.wav"
    noisy_path = noisy_dir / f"{stem}.wav"
    save_audio(clean_path, sample["clean"], sample_rate=DEFAULT_CONFIG.audio.sample_rate)
    save_audio(noisy_path, sample["noisy"], sample_rate=DEFAULT_CONFIG.audio.sample_rate)
    rows.append(
        {
            "sample": stem,
            "scene": sample["scene"],
            "snr_db": f"{float(sample['snr_db']):.4f}",
            "duration": f"{float(sample['duration']):.4f}",
            "clean_source": sample["clean_source"],
            "noise_source": sample["noise_source"],
            "clean_path": str(clean_path),
            "noisy_path": str(noisy_path),
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a fixed-size scene-level evaluation set.")
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--output-root", type=str, default=str(DEFAULT_CONFIG.paths.outputs_root / "scene_eval_dataset"))
    parser.add_argument("--samples-per-scene", type=int, default=100)
    parser.add_argument("--long-samples", type=int, default=80)
    parser.add_argument("--segment-samples", type=int, default=DEFAULT_CONFIG.audio.segment_samples)
    parser.add_argument("--long-seconds", type=float, default=6.0)
    parser.add_argument("--clean-pool-size", type=int, default=300)
    parser.add_argument("--noise-pool-size", type=int, default=600)
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG.train.seed)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    dataset_root = resolve_dataset_root(args.dataset_root)
    output_root = ensure_directory(Path(args.output_root))
    clean_dir = ensure_directory(output_root / "clean_testset_wav")
    noisy_dir = ensure_directory(output_root / "noisy_testset_wav")

    required_clean = args.samples_per_scene * 3 + args.long_samples
    required_noise = args.samples_per_scene * 3 + args.long_samples
    clean_pool = collect_clean_pool(dataset_root, split="test", rng=rng, limit=max(args.clean_pool_size, required_clean))
    noise_pool = collect_noise_pool(dataset_root, rng=rng, limit=max(args.noise_pool_size, required_noise))
    rows: list[dict[str, object]] = []

    for scene in ("low_snr", "nonstationary", "reverb"):
        for index in range(args.samples_per_scene):
            sample = build_short_sample(scene, index, clean_pool, noise_pool, rng, args.segment_samples)
            write_sample(sample, clean_dir, noisy_dir, rows)

    for index in range(args.long_samples):
        sample = build_long_sample(index, clean_pool, noise_pool, rng, args.long_seconds)
        write_sample(sample, clean_dir, noisy_dir, rows)

    manifest_path = output_root / "scene_metadata.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        fieldnames = ["sample", "scene", "snr_db", "duration", "clean_source", "noise_source", "clean_path", "noisy_path"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Scene evaluation dataset saved to {output_root}")
    print(f"Manifest saved to {manifest_path}")
    print(f"Samples: {len(rows)}")


if __name__ == "__main__":
    main()
