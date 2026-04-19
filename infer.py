from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import torch
from tqdm import tqdm

from config import DEFAULT_CONFIG, ensure_directory, resolve_dataset_root
from dataset import AudioPair, discover_split_pairs
from models import CRNEnhancer, DCCRNEnhancer
from utils.audio import (
    channels_as_complex,
    complex_as_channels,
    compute_stft,
    load_audio,
    reconstruct_waveform,
    save_audio,
    spectral_subtraction_enhance,
    wiener_filter_enhance,
)


def select_device(explicit_device: str | None = None) -> torch.device:
    if explicit_device:
        return torch.device(explicit_device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_deep_model(method: str, checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    if method == "crn":
        model = CRNEnhancer(freq_bins=DEFAULT_CONFIG.audio.freq_bins)
    elif method == "dccrn":
        model = DCCRNEnhancer(freq_bins=DEFAULT_CONFIG.audio.freq_bins)
    else:
        raise ValueError(f"Unsupported model method: {method}")

    payload = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def enhance_with_deep_model(method: str, model: torch.nn.Module, noisy_waveform: np.ndarray, device: torch.device) -> np.ndarray:
    noisy_tensor = torch.from_numpy(noisy_waveform).float().unsqueeze(0).to(device)
    noisy_spec = compute_stft(noisy_tensor)

    if method == "crn":
        enhanced_mag = model(noisy_spec.abs().unsqueeze(1)).squeeze(1)
        enhanced_spec = torch.polar(enhanced_mag, torch.angle(noisy_spec))
    elif method == "dccrn":
        enhanced_channels = model(complex_as_channels(noisy_spec))
        enhanced_spec = channels_as_complex(enhanced_channels)
    else:
        raise ValueError(f"Unsupported deep method: {method}")

    enhanced_waveform = reconstruct_waveform(enhanced_spec)[0].detach().cpu().numpy()
    return enhanced_waveform.astype(np.float32)


def enhance_waveform(
    method: str,
    noisy_waveform: np.ndarray,
    device: torch.device,
    model: torch.nn.Module | None = None,
) -> np.ndarray:
    if method == "noisy":
        return noisy_waveform
    if method == "spectral_subtraction":
        return spectral_subtraction_enhance(noisy_waveform)
    if method == "wiener":
        return wiener_filter_enhance(noisy_waveform)
    if method in {"crn", "dccrn"}:
        if model is None:
            raise ValueError(f"Method '{method}' requires a loaded checkpoint.")
        return enhance_with_deep_model(method, model, noisy_waveform, device)
    raise ValueError(f"Unsupported method: {method}")


def collect_pairs(args: argparse.Namespace) -> List[AudioPair]:
    if args.input:
        input_path = Path(args.input).resolve()
        pseudo_pair = AudioPair(clean_path=input_path, noisy_path=input_path)
        return [pseudo_pair]
    dataset_root = resolve_dataset_root(args.dataset_root)
    pairs = discover_split_pairs(dataset_root, split=args.split)
    if args.max_files is not None:
        pairs = pairs[: args.max_files]
    return pairs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference for traditional and deep speech enhancement methods.")
    parser.add_argument("--method", type=str, required=True, choices=["noisy", "spectral_subtraction", "wiener", "crn", "dccrn"])
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"])
    parser.add_argument("--input", type=str, default=None, help="Optional single input wav path.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Required for CRN/DCCRN.")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-files", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    output_dir = ensure_directory(
        Path(args.output_dir) if args.output_dir else DEFAULT_CONFIG.paths.outputs_root / "inference" / args.method
    )
    pairs = collect_pairs(args)

    model = None
    if args.method in {"crn", "dccrn"}:
        if not args.checkpoint:
            raise ValueError("CRN and DCCRN inference require --checkpoint.")
        model = load_deep_model(args.method, Path(args.checkpoint).resolve(), device)

    for pair in tqdm(pairs, desc=f"infer-{args.method}"):
        noisy_waveform, _ = load_audio(pair.noisy_path)
        enhanced_waveform = enhance_waveform(args.method, noisy_waveform, device, model=model)
        output_path = output_dir / f"{pair.noisy_path.stem}_{args.method}.wav"
        save_audio(output_path, enhanced_waveform)

    print(f"Inference outputs saved to {output_dir}")


if __name__ == "__main__":
    main()
