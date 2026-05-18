from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import DEFAULT_CONFIG, ensure_directory, resolve_dataset_root
from dataset import SpeechDataset, discover_split_pairs
from models import CRN, DCCRN, SS, WF
from utils.audio import compute_stft, reconstruct_waveform


MODEL_LABELS = {
    "ss": "谱减法",
    "wf": "维纳滤波",
    "crn": "CRN",
    "dccrn": "DCCRN",
}


def select_device(explicit_device: str | None = None) -> torch.device:
    if explicit_device:
        return torch.device(explicit_device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_checkpoint_path(name: str, checkpoint: str | None) -> Path | None:
    if name in {"ss", "wf"}:
        return None
    return Path(checkpoint) if checkpoint else Path("checkpoints") / f"{name}_best.pt"


def load_checkpoint_payload(name: str, checkpoint: str | None, device: torch.device) -> dict[str, object] | None:
    checkpoint_path = resolve_checkpoint_path(name, checkpoint)
    if checkpoint_path is None:
        return None
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint for {name}: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location=device)
    return payload if isinstance(payload, dict) else {"model_state_dict": payload}


def _checkpoint_value(payload: dict[str, object] | None, key: str, default: int | float) -> int | float:
    if not payload:
        return default
    model_config = payload.get("model_config", {})
    if isinstance(model_config, dict) and model_config.get(key) is not None:
        return model_config[key]
    run_args = payload.get("run_args", {})
    if isinstance(run_args, dict) and run_args.get(key) is not None:
        return run_args[key]
    return default


def _checkpoint_has_value(payload: dict[str, object] | None, key: str) -> bool:
    if not payload:
        return False
    model_config = payload.get("model_config", {})
    if isinstance(model_config, dict) and model_config.get(key) is not None:
        return True
    run_args = payload.get("run_args", {})
    return isinstance(run_args, dict) and run_args.get(key) is not None


def build_model(
    name: str,
    checkpoint_payload: dict[str, object] | None = None,
    crn_hidden_size: int | None = None,
    crn_base_channels: int | None = None,
    dccrn_hidden_size: int | None = None,
    dccrn_bottleneck_layers: int | None = None,
    dccrn_phase_scale: float | None = None,
) -> torch.nn.Module:
    if name == "ss":
        return SS()
    if name == "wf":
        return WF()
    if name == "crn":
        hidden_size = int(
            crn_hidden_size
            if crn_hidden_size is not None
            else _checkpoint_value(checkpoint_payload, "crn_hidden_size", 128)
        )
        base_channels = int(
            crn_base_channels
            if crn_base_channels is not None
            else _checkpoint_value(checkpoint_payload, "crn_base_channels", 16)
        )
        return CRN(
            freq_bins=DEFAULT_CONFIG.audio.freq_bins,
            hidden_size=hidden_size,
            base_channels=base_channels,
        )
    if name == "dccrn":
        hidden_size = int(
            dccrn_hidden_size
            if dccrn_hidden_size is not None
            else _checkpoint_value(checkpoint_payload, "dccrn_hidden_size", 192)
        )
        default_layers = 1
        if checkpoint_payload is not None and not _checkpoint_has_value(checkpoint_payload, "dccrn_bottleneck_layers"):
            default_layers = 1
        bottleneck_layers = int(
            dccrn_bottleneck_layers
            if dccrn_bottleneck_layers is not None
            else _checkpoint_value(checkpoint_payload, "dccrn_bottleneck_layers", default_layers)
        )
        phase_scale = float(
            dccrn_phase_scale
            if dccrn_phase_scale is not None
            else _checkpoint_value(checkpoint_payload, "dccrn_phase_scale", 0.25)
        )
        return DCCRN(
            freq_bins=DEFAULT_CONFIG.audio.freq_bins,
            hidden_size=hidden_size,
            bottleneck_layers=bottleneck_layers,
            phase_scale=phase_scale,
        )
    raise ValueError(f"Unsupported model: {name}")


def load_checkpoint_if_needed(
    model: torch.nn.Module,
    name: str,
    checkpoint_payload: dict[str, object] | None,
) -> None:
    if name in {"ss", "wf"}:
        return

    if checkpoint_payload is None:
        raise ValueError(f"Missing checkpoint payload for {name}.")
    state_dict = checkpoint_payload.get("model_state_dict", checkpoint_payload)
    model.load_state_dict(state_dict)


def magnitude_from_stacked(stacked_spec: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(stacked_spec[:, 0].pow(2) + stacked_spec[:, 1].pow(2) + 1e-8)


@torch.no_grad()
def enhance(name: str, model: torch.nn.Module, noisy: torch.Tensor) -> torch.Tensor:
    if name in {"ss", "wf"}:
        return model(noisy)

    noisy_spec = compute_stft(noisy)
    if name == "crn":
        noisy_complex = torch.complex(noisy_spec[:, 0], noisy_spec[:, 1])
        enhanced_mag = model(magnitude_from_stacked(noisy_spec).unsqueeze(1)).squeeze(1).abs()
        enhanced_complex = torch.polar(enhanced_mag, torch.angle(noisy_complex))
        enhanced_spec = torch.stack([enhanced_complex.real, enhanced_complex.imag], dim=1)
        return reconstruct_waveform(enhanced_spec, length=noisy.shape[-1])

    if name == "dccrn":
        enhanced_spec = model(noisy_spec)
        return reconstruct_waveform(enhanced_spec, length=noisy.shape[-1])

    raise ValueError(f"Unsupported model: {name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference for enhancement models.")
    parser.add_argument("--model", choices=["crn", "dccrn", "ss", "wf"], required=True)
    parser.add_argument("--dataset-root", "--dataset_root", type=str, default=None)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--output-dir", "--output_dir", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-files", "--max_files", dest="max_files", type=int, default=None)
    parser.add_argument("--crn-hidden-size", "--crn_hidden_size", dest="crn_hidden_size", type=int, default=None)
    parser.add_argument("--crn-base-channels", "--crn_base_channels", dest="crn_base_channels", type=int, default=None)
    parser.add_argument("--dccrn-hidden-size", "--dccrn_hidden_size", dest="dccrn_hidden_size", type=int, default=None)
    parser.add_argument("--dccrn-bottleneck-layers", "--dccrn_bottleneck_layers", dest="dccrn_bottleneck_layers", type=int, default=None)
    parser.add_argument("--dccrn-phase-scale", "--dccrn_phase_scale", dest="dccrn_phase_scale", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    dataset_root = resolve_dataset_root(args.dataset_root)
    pairs = discover_split_pairs(dataset_root, split=args.split)
    if args.max_files is not None:
        pairs = pairs[: args.max_files]

    dataset = SpeechDataset(pairs, segment_samples=None, random_chunk=False)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    output_dir = ensure_directory(
        Path(args.output_dir) if args.output_dir else DEFAULT_CONFIG.paths.outputs_root / args.model
    )

    checkpoint_payload = load_checkpoint_payload(args.model, args.checkpoint, device)
    model = build_model(
        args.model,
        checkpoint_payload=checkpoint_payload,
        crn_hidden_size=args.crn_hidden_size,
        crn_base_channels=args.crn_base_channels,
        dccrn_hidden_size=args.dccrn_hidden_size,
        dccrn_bottleneck_layers=args.dccrn_bottleneck_layers,
        dccrn_phase_scale=args.dccrn_phase_scale,
    ).to(device)
    load_checkpoint_if_needed(model, args.model, checkpoint_payload)
    model.eval()

    for batch in tqdm(loader, desc=f"infer-{args.model}"):
        clean = batch["clean_waveform"].to(device)
        noisy = batch["noisy_waveform"].to(device)
        stems = batch["stem"]
        enhanced = enhance(args.model, model, noisy)

        for index, stem in enumerate(stems):
            np.save(
                output_dir / f"{stem}.npy",
                {
                    "method": args.model,
                    "label": MODEL_LABELS[args.model],
                    "clean": clean[index].detach().cpu().numpy().astype(np.float32),
                    "noisy": noisy[index].detach().cpu().numpy().astype(np.float32),
                    "enhanced": enhanced[index].detach().cpu().numpy().astype(np.float32),
                    "sample_rate": DEFAULT_CONFIG.audio.sample_rate,
                },
            )

    print(f"Inference outputs saved to {output_dir}")


if __name__ == "__main__":
    main()
