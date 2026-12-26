"""Fine-tune a trained EfficientNet-B0 or Swin-Tiny checkpoint.

Runs the 14 controlled interventions, or continued training with extra data:

    python -m deepfake_audit.finetune --arm class_jpeg --checkpoint checkpoints/efficientnet_best.pt
    python -m deepfake_audit.finetune --arm finetune --extra data/df40_train.csv --checkpoint ...
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .config import DEFAULT_CONFIG, load_config
from .data import PairedDataset, load_manifest, make_loader
from .models import default_device, load_checkpoint
from .perturbations import FAMILIES
from .train import save_atomic

# arm: (sampler, degradation families, supervise clean and degraded views, KL weight)
ARMS = {
    "finetune": (None, (), False, 0),
    "class": ("class", (), False, 0),
    "source": ("source", (), False, 0),
    "quality": (None, FAMILIES, False, 0),
    "class_quality": ("class", FAMILIES, False, 0),
    "source_quality": ("source", FAMILIES, False, 0),
    "class_quality_pair": ("class", FAMILIES, True, 0),
    "source_quality_pair": ("source", FAMILIES, True, 0),
    "class_quality_consistency": ("class", FAMILIES, True, 0.1),
    "full": ("source", FAMILIES, True, 0.1),
    **{f"class_{family}": ("class", (family,), False, 0) for family in FAMILIES},
}


def arm_loss(model, clean, degraded, labels, pair, kl_weight):
    """Cross-entropy, plus KL(clean || degraded) with the clean prediction detached."""
    degraded_logits = model(degraded)
    loss = F.cross_entropy(degraded_logits, labels)
    if pair:
        clean_logits = model(clean)
        loss = (loss + F.cross_entropy(clean_logits, labels)) / 2
        if kl_weight:
            loss = loss + kl_weight * F.kl_div(
                F.log_softmax(degraded_logits, 1), F.softmax(clean_logits.detach(), 1), reduction="batchmean")
    return loss


def finetune(model, frame, arm, output, epochs=1, batch_size=64, workers=0, lr=1e-5,
             weight_decay=1e-4, seed=42, size=224, device=None):
    """Train for a fixed number of epochs and save one checkpoint per epoch."""
    device = device or default_device()
    torch.manual_seed(seed)
    np.random.seed(seed)
    balance, families, pair, kl_weight = ARMS[arm]
    frame = frame.reset_index(drop=True)
    loader = make_loader(PairedDataset(frame, size, families), batch_size, workers,
                         shuffle=True, balance=balance, frame=frame, drop_last=True)
    if not len(loader):
        raise ValueError("The training split is smaller than one batch.")
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for clean, degraded, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                loss = arm_loss(model, clean.to(device), degraded.to(device), labels.to(device), pair, kl_weight)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()
        print(f"{arm} epoch {epoch}: loss {total / len(loader):.4f}", flush=True)
        paths.append(output / f"{arm}_epoch{epoch}.pt")
        save_atomic({"model": model.state_dict(), "epoch": epoch, "arm": arm}, paths[-1])
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model", choices=["efficientnet", "swin"], default="efficientnet")
    parser.add_argument("--extra", type=Path, help="manifest whose training rows are added to the internal ones")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    frame = load_manifest(config["index_path"])
    frame = frame[frame.split == "train"]
    label = "internal"
    if args.extra:
        extra = load_manifest(args.extra)
        frame = pd.concat([frame, extra[extra.split == "train"]], ignore_index=True)
        label = args.extra.stem
    model = load_checkpoint(args.model, args.checkpoint)
    settings = config["training"]
    finetune(model, frame, args.arm, config["output_dir"] / "finetune" / f"{args.model}_{label}_seed{args.seed}",
             args.epochs, settings["batch_size"], settings["num_workers"], seed=args.seed)


if __name__ == "__main__":
    main()
