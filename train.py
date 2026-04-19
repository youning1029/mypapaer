from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import DEFAULT_CONFIG, ensure_directory, resolve_dataset_root
from dataset import SpeechDataset, discover_split_pairs, split_train_validation
from models import CRNEnhancer, DCCRNEnhancer
from utils.audio import complex_as_channels, compute_stft


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def select_device(explicit_device: str | None = None) -> torch.device:
    if explicit_device:
        return torch.device(explicit_device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(model_name: str) -> nn.Module:
    if model_name == "crn":
        return CRNEnhancer(freq_bins=DEFAULT_CONFIG.audio.freq_bins)
    if model_name == "dccrn":
        return DCCRNEnhancer(freq_bins=DEFAULT_CONFIG.audio.freq_bins)
    raise ValueError(f"Unsupported model: {model_name}")


def default_batch_size(model_name: str) -> int:
    if model_name == "crn":
        return DEFAULT_CONFIG.train.crn_batch_size
    if model_name == "dccrn":
        return DEFAULT_CONFIG.train.dccrn_batch_size
    raise ValueError(f"Unsupported model: {model_name}")


def _prepare_inputs(
    model_name: str,
    noisy_waveform: Tensor,
    clean_waveform: Tensor,
    device: torch.device,
) -> Tuple[Tensor, Tensor]:
    noisy_waveform = noisy_waveform.to(device)
    clean_waveform = clean_waveform.to(device)
    noisy_spec = compute_stft(noisy_waveform)
    clean_spec = compute_stft(clean_waveform)

    if model_name == "crn":
        noisy_input = noisy_spec.abs().unsqueeze(1)
        target = clean_spec.abs().unsqueeze(1)
    else:
        noisy_input = complex_as_channels(noisy_spec)
        target = complex_as_channels(clean_spec)
    return noisy_input, target


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    model_name: str,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0
    progress = tqdm(data_loader, desc="train", leave=False)
    for batch in progress:
        noisy_input, target = _prepare_inputs(
            model_name=model_name,
            noisy_waveform=batch["noisy_waveform"],
            clean_waveform=batch["clean_waveform"],
            device=device,
        )
        optimizer.zero_grad(set_to_none=True)
        prediction = model(noisy_input)
        loss = criterion(prediction, target)
        loss.backward()
        clip_grad_norm_(model.parameters(), max_norm=DEFAULT_CONFIG.train.gradient_clip_norm)
        optimizer.step()

        running_loss += loss.item()
        progress.set_postfix(loss=f"{loss.item():.4f}")

    return running_loss / max(1, len(data_loader))


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    model_name: str,
    device: torch.device,
) -> float:
    model.eval()
    running_loss = 0.0
    progress = tqdm(data_loader, desc="valid", leave=False)
    for batch in progress:
        noisy_input, target = _prepare_inputs(
            model_name=model_name,
            noisy_waveform=batch["noisy_waveform"],
            clean_waveform=batch["clean_waveform"],
            device=device,
        )
        prediction = model(noisy_input)
        loss = criterion(prediction, target)
        running_loss += loss.item()
        progress.set_postfix(loss=f"{loss.item():.4f}")
    return running_loss / max(1, len(data_loader))


def save_checkpoint(
    output_path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    valid_loss: float,
    model_name: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": model_name,
            "epoch": epoch,
            "valid_loss": valid_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "audio_config": DEFAULT_CONFIG.audio.__dict__,
            "train_config": DEFAULT_CONFIG.train.__dict__,
        },
        output_path,
    )


def build_data_loaders(dataset_root: Path, batch_size: int) -> Tuple[DataLoader, DataLoader]:
    train_pairs = discover_split_pairs(dataset_root, split="train")
    train_subset, validation_subset = split_train_validation(train_pairs)

    train_dataset = SpeechDataset(
        train_subset,
        segment_samples=DEFAULT_CONFIG.audio.segment_samples,
        random_chunk=True,
    )
    validation_dataset = SpeechDataset(
        validation_subset,
        segment_samples=DEFAULT_CONFIG.audio.segment_samples,
        random_chunk=False,
    )

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": DEFAULT_CONFIG.train.num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_kwargs)
    return train_loader, validation_loader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CRN or DCCRN on VoiceBank+DEMAND.")
    parser.add_argument("--model", type=str, required=True, choices=["crn", "dccrn"])
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG.train.max_epochs)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_CONFIG.train.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_CONFIG.train.weight_decay)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(DEFAULT_CONFIG.train.seed)
    device = select_device(args.device)
    dataset_root = resolve_dataset_root(args.dataset_root)
    batch_size = args.batch_size or default_batch_size(args.model)
    checkpoint_dir = ensure_directory(
        Path(args.checkpoint_dir) if args.checkpoint_dir else DEFAULT_CONFIG.paths.checkpoints_root
    )

    model = build_model(args.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    criterion = nn.MSELoss()

    train_loader, validation_loader = build_data_loaders(dataset_root, batch_size)

    best_loss = float("inf")
    patience = 0
    checkpoint_path = checkpoint_dir / f"{args.model}_best.pt"

    print(f"Training {args.model} on {dataset_root}")
    print(f"Device: {device}")
    print(f"Batch size: {batch_size}")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, args.model, device)
        valid_loss = validate_one_epoch(model, validation_loader, criterion, args.model, device)
        print(f"Epoch {epoch:02d} | train_loss={train_loss:.6f} | valid_loss={valid_loss:.6f}")

        if valid_loss < best_loss:
            best_loss = valid_loss
            patience = 0
            save_checkpoint(checkpoint_path, model, optimizer, epoch, valid_loss, args.model)
            print(f"Saved checkpoint to {checkpoint_path}")
        else:
            patience += 1
            if patience >= DEFAULT_CONFIG.train.patience:
                print("Early stopping triggered.")
                break


if __name__ == "__main__":
    main()
