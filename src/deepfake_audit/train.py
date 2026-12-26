"""Train a baseline detector.

    python -m deepfake_audit.train --model efficientnet --seed 42
"""

import argparse
import json
import math
import time

import numpy as np
import torch
from torch import nn

from .config import DEFAULT_CONFIG, load_config
from .data import FaceDataset, load_manifest, make_loader
from .metrics import calculate_metrics
from .models import create_model, default_device, predict_loader


def warmup_cosine(step, warmup, total):
    if step < warmup:
        return step / max(warmup, 1)
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))


def save_atomic(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(name, frame, settings, output, seed=42, pretrained=True, device=None, max_hours=None):
    """Train with early stopping on validation AUROC and return the best checkpoint path.

    An interrupted run continues from the last completed epoch. With `max_hours`, training
    pauses after an epoch when another one is unlikely to fit in the time left.
    """
    run_started = time.time()
    device = device or default_device()
    torch.manual_seed(seed)
    np.random.seed(seed)
    output.mkdir(parents=True, exist_ok=True)
    size, batch, workers = settings["image_size"], settings["batch_size"], settings["num_workers"]
    train_loader = make_loader(FaceDataset(frame[frame.split == "train"], size, train=True),
                               batch, workers, shuffle=True, drop_last=True)
    val_loader = make_loader(FaceDataset(frame[frame.split == "val"], size), batch, workers)
    if not len(train_loader):
        raise ValueError("The training split is smaller than one batch.")

    model = create_model(name, pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    total = len(train_loader) * settings["max_epochs"]
    warmup = min(settings["warmup_steps"], max(total // 10, 1))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: warmup_cosine(step + 1, warmup, total))
    amp = settings["use_amp"] and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = nn.CrossEntropyLoss()

    best_path, last_path = output / f"{name}_best.pt", output / f"{name}_last.pt"
    run = {"model": name, "seed": seed, **{k: v for k, v in settings.items() if k != "num_workers"}}
    first_epoch, best_auc, stale, history = 1, -1.0, 0, []
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state["run"] != run:
            raise ValueError(f"{last_path} was made with different settings. Use another output folder.")
        for part, key in ((model, "model"), (optimizer, "optimizer"), (scheduler, "scheduler"), (scaler, "scaler")):
            part.load_state_dict(state[key])
        first_epoch, best_auc = state["epoch"] + 1, state["best_auc"]
        stale, history = state["stale"], state["history"]

    for epoch in range(first_epoch, settings["max_epochs"] + 1):
        if stale >= settings["early_stopping_patience"]:
            break
        model.train()
        started, loss_sum, seen = time.time(), 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=amp):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip_norm"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * len(labels)
            seen += len(labels)

        auc = calculate_metrics(*predict_loader(model, val_loader, device))["auc"]
        if auc is None:
            raise ValueError("The validation split needs both real and fake images.")
        history.append({"epoch": epoch, "train_loss": loss_sum / seen, "validation_auc": auc,
                        "seconds": round(time.time() - started, 1)})
        print(json.dumps(history[-1]), flush=True)
        stale += 1
        if auc > best_auc:
            best_auc, stale = auc, 0
            save_atomic({"model": model.state_dict(), "epoch": epoch, "best_auc": auc}, best_path)
        save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "run": run,
                     "epoch": epoch, "best_auc": best_auc, "stale": stale, "history": history}, last_path)
        (output / f"{name}_history.json").write_text(json.dumps(history, indent=2))
        done = stale >= settings["early_stopping_patience"] or epoch == settings["max_epochs"]
        if max_hours and not done:
            elapsed, last_epoch = time.time() - run_started, time.time() - started
            if elapsed + 1.15 * last_epoch > max_hours * 3600:
                print("Paused: time limit reached. Run the same command again to continue.", flush=True)
                break
    return best_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["efficientnet", "swin"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--max-hours", type=float, help="pause before this many hours have passed")
    args = parser.parse_args()
    config = load_config(args.config)
    best = train(args.model, load_manifest(config["index_path"]), config["training"],
                 config["output_dir"] / f"seed{args.seed}", args.seed, max_hours=args.max_hours)
    print("Best checkpoint:", best)


if __name__ == "__main__":
    main()
