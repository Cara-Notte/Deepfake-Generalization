"""Score a checkpoint on clean images and across the Gaussian-noise grid.

    python -m deepfake_audit.evaluate --model swin --checkpoint checkpoints/swin_best.pt \\
        --manifest data/df40.csv --split external --noise
"""

import argparse
from functools import partial
from pathlib import Path

import pandas as pd

from .config import ROOT
from .data import FaceDataset, load_manifest, make_loader
from .metrics import calculate_metrics
from .models import default_device, load_checkpoint, predict_loader
from .perturbations import noise

NOISE_LEVELS, NOISE_SEEDS = (0.01, 0.02, 0.03, 0.05), (7, 42, 123)


def add_noise(image, index, sigma, seed):
    # Seeding by image keeps results identical across batch sizes and worker counts.
    return noise(image, sigma, seed=(seed, index))


def evaluate(model, frame, device, noise_levels=(), noise_seeds=NOISE_SEEDS, batch_size=64, workers=0, size=224):
    """Return one metrics row per condition, plus the clean predictions."""
    def score(perturb=None):
        return predict_loader(model, make_loader(FaceDataset(frame, size, perturb=perturb), batch_size, workers), device)

    labels, clean = score()
    rows = [{"noise": 0.0, "noise_seed": None, **calculate_metrics(labels, clean)}]
    for sigma in noise_levels:
        for seed in noise_seeds:
            labels, scores = score(partial(add_noise, sigma=sigma, seed=seed))
            rows.append({"noise": sigma, "noise_seed": seed, **calculate_metrics(labels, scores)})
    return pd.DataFrame(rows), frame.assign(probability_fake=clean)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["efficientnet", "swin"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--noise", action="store_true", help="also run the noise grid")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "evaluation")
    args = parser.parse_args()
    device = default_device()
    frame = load_manifest(args.manifest)
    frame = frame[frame.split == args.split].reset_index(drop=True)
    if frame.empty:
        parser.error(f"no rows with split '{args.split}' in {args.manifest}")
    table, predictions = evaluate(load_checkpoint(args.model, args.checkpoint, device), frame, device,
                                  NOISE_LEVELS if args.noise else (), workers=args.workers)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = f"{args.checkpoint.stem}_{args.manifest.stem}_{args.split}"
    table.to_csv(args.output / f"{stem}_metrics.csv", index=False)
    predictions.to_csv(args.output / f"{stem}_predictions.csv", index=False)
    print(table.groupby("noise")[["auc", "accuracy", "fake_recall", "real_recall"]].mean().round(4))


if __name__ == "__main__":
    main()
