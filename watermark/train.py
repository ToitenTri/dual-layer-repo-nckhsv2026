"""Train HiDDeN and save resumable checkpoints plus GitHub-ready inference weights."""

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model.hidden import Hidden
from noise_layer.noiser import Noiser
from options import HiDDenConfiguration


PROJECT_ROOT = Path(__file__)   .resolve().parents[1]


def build_config(image_size: int, message_length: int) -> HiDDenConfiguration:
    return HiDDenConfiguration(
        H=image_size,
        W=image_size,
        message_length=message_length,
        encoder_blocks=4,
        encoder_channels=64,
        decoder_blocks=7,
        decoder_channels=64,
        use_discriminator=True,
        use_vgg=False,
        discriminator_blocks=3,
        discriminator_channels=64,
        decoder_loss=1.0,
        encoder_loss=0.7,
        adversarial_loss=1e-3,
    )


def make_loader(folder: Path, image_size: int, batch_size: int, workers: int, training: bool):
    crop = (
        transforms.RandomCrop((image_size, image_size), pad_if_needed=True)
        if training
        else transforms.CenterCrop((image_size, image_size))
    )
    dataset = datasets.ImageFolder(
        str(folder),
        transform=transforms.Compose([
            crop,
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ]),
    )
    if not dataset:
        raise ValueError(f"No images found under {folder}")
    return dataset, DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )


def run_epoch(model, loader, device, message_length: int, training: bool):
    totals = {}
    seen = 0
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        messages = torch.randint(
            0, 2, (images.shape[0], message_length), device=device, dtype=images.dtype
        )
        if training:
            losses, _ = model.train_on_batch([images, messages])
        else:
            losses, _ = model.validate_on_batch([images, messages])
        batch_size = images.shape[0]
        for name, value in losses.items():
            totals[name] = totals.get(name, 0.0) + value * batch_size
        seen += batch_size
    if seen == 0:
        raise ValueError("DataLoader produced no batches")
    return {name: value / seen for name, value in totals.items()}


def atomic_save(payload, destination: Path):
    temporary = destination.with_name(destination.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def write_metrics(csv_path: Path, epoch: int, train_metrics: dict, val_metrics: dict, duration: float):
    new_file = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(
                ["epoch"]
                + [f"train_{name}" for name in train_metrics]
                + [f"val_{name}" for name in val_metrics]
                + ["duration_sec"]
            )
        writer.writerow(
            [epoch]
            + [f"{value:.6f}" for value in train_metrics.values()]
            + [f"{value:.6f}" for value in val_metrics.values()]
            + [f"{duration:.2f}"]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--train-dir", type=Path)
    parser.add_argument("--val-dir", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument(
        "--weights-output",
        type=Path,
        default=PROJECT_ROOT / "watermark" / "weights" / "hidden_64bit.pyt",
    )
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--message-length", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.train_dir = args.train_dir or args.data_dir / "train"
    args.val_dir = args.val_dir or args.data_dir / "val"
    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 8 or args.message_length < 1:
        parser.error("epochs, batch-size, message-length must be positive; image-size must be at least 8")
    if args.workers < 0:
        parser.error("workers cannot be negative")
    if not args.train_dir.is_dir() or not args.val_dir.is_dir():
        parser.error(f"Train/validation folders must exist: {args.train_dir}, {args.val_dir}")
    if args.resume_from is not None and not args.resume_from.is_file():
        parser.error(f"Resume checkpoint does not exist: {args.resume_from}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; image size: {args.image_size}; payload: {args.message_length} bits")

    train_dataset, train_loader = make_loader(
        args.train_dir, args.image_size, args.batch_size, args.workers, True
    )
    val_dataset, val_loader = make_loader(
        args.val_dir, args.image_size, args.batch_size, args.workers, False
    )
    if train_dataset.classes != val_dataset.classes:
        raise ValueError(
            f"Train classes {train_dataset.classes} do not match validation classes {val_dataset.classes}"
        )
    print(f"Train: {len(train_dataset)} images; validation: {len(val_dataset)} images")

    config = build_config(args.image_size, args.message_length)
    model = Hidden(config, device, Noiser([], device), tb_logger=None)
    start_epoch = 1
    best_val_error = float("inf")
    if args.resume_from is not None:
        try:
            state = torch.load(args.resume_from, map_location=device, weights_only=False)
        except TypeError:
            state = torch.load(args.resume_from, map_location=device)
        model.encoder_decoder.load_state_dict(state["enc-dec-model"])
        if "discrim-model" in state:
            model.discriminator.load_state_dict(state["discrim-model"])
        if "enc-dec-optim" in state:
            model.optimizer_enc_dec.load_state_dict(state["enc-dec-optim"])
        if "discrim-optim" in state:
            model.optimizer_discrim.load_state_dict(state["discrim-optim"])
        start_epoch = int(state.get("epoch", 0)) + 1
        best_val_error = float(state.get("best_validation_bit_error", best_val_error))
        print(f"Resuming at epoch {start_epoch} from {args.resume_from}")

    if args.checkpoint_dir is None:
        run_name = time.strftime("%Y.%m.%d--%H-%M-%S")
        args.checkpoint_dir = PROJECT_ROOT / "watermark" / "Checkpoint" / run_name
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.weights_output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, start_epoch + args.epochs):
        started = time.time()
        train_metrics = run_epoch(model, train_loader, device, args.message_length, training=True)
        val_metrics = run_epoch(model, val_loader, device, args.message_length, training=False)
        duration = time.time() - started
        val_error = val_metrics["bitwise-error"]
        print(
            f"Epoch {epoch}: train_loss={train_metrics['loss']:.4f}, "
            f"val_loss={val_metrics['loss']:.4f}, val_bit_error={val_error:.4f}, "
            f"time={duration:.1f}s"
        )

        improved = val_error < best_val_error
        if improved:
            best_val_error = val_error
            inference_state = {
                name: tensor.detach().cpu()
                for name, tensor in model.encoder_decoder.state_dict().items()
            }
            atomic_save(
                {
                    "enc-dec-model": inference_state,
                    "epoch": epoch,
                    "message_length": args.message_length,
                    "image_size": args.image_size,
                    "validation_bitwise_error": best_val_error,
                },
                args.weights_output,
            )
            print(f"Saved best inference weights: {args.weights_output}")

        atomic_save(
            {
                "enc-dec-model": model.encoder_decoder.state_dict(),
                "enc-dec-optim": model.optimizer_enc_dec.state_dict(),
                "discrim-model": model.discriminator.state_dict(),
                "discrim-optim": model.optimizer_discrim.state_dict(),
                "epoch": epoch,
                "message_length": args.message_length,
                "image_size": args.image_size,
                "best_validation_bit_error": best_val_error,
            },
            args.checkpoint_dir / "latest.pyt",
        )
        write_metrics(args.checkpoint_dir / "metrics.csv", epoch, train_metrics, val_metrics, duration)

    print(f"Best validation bit error: {best_val_error:.4f}")
    print(f"Inference weights saved to: {args.weights_output}")


if __name__ == "__main__":
    main()
