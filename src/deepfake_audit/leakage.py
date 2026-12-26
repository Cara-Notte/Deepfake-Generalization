"""Find exact and near-duplicate images shared by two manifests.

    python -m deepfake_audit.leakage --reference data/index.csv --external data/df40.csv
"""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import ROOT
from .data import load_manifest


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dhash(path):
    """64-bit difference hash: does each pixel exceed its left neighbour on a 9x8 thumbnail?"""
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    return int.from_bytes(np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes(), "big")


def similarity(first, second):
    """SSIM (global, single window) and mean absolute error on 64x64 grayscale copies."""
    arrays = []
    for path in (first, second):
        with Image.open(path) as image:
            arrays.append(np.asarray(image.convert("L").resize((64, 64)), dtype=np.float64) / 255)
    a, b = arrays
    c1, c2 = 0.01**2, 0.03**2
    covariance = ((a - a.mean()) * (b - b.mean())).mean()
    ssim = ((2 * a.mean() * b.mean() + c1) * (2 * covariance + c2)
            / ((a.mean() ** 2 + b.mean() ** 2 + c1) * (a.var() + b.var() + c2)))
    return float(ssim), float(np.abs(a - b).mean())


def find_duplicates(reference_paths, external_paths, max_distance=5):
    """List candidate pairs.

    Splitting the hash into eight bytes means any pair within distance 7 shares at
    least one byte, so only those buckets need a full comparison.
    """
    buckets, reference_sha = defaultdict(set), defaultdict(list)
    hashes = {}
    for path in reference_paths:
        hashes[path] = dhash(path)
        reference_sha[sha256(path)].append(path)
        for band in range(8):
            buckets[band, hashes[path] >> (8 * band) & 0xFF].add(path)
    rows = []
    for path in external_paths:
        value, exact = dhash(path), set(reference_sha.get(sha256(path), ()))
        candidates = set().union(*(buckets.get((band, value >> (8 * band) & 0xFF), set()) for band in range(8)))
        for candidate in sorted(candidates | exact):
            distance = (value ^ hashes[candidate]).bit_count()
            if distance <= max_distance:
                ssim, mae = similarity(path, candidate)
                rows.append({"external": path, "reference": candidate, "distance": distance, "ssim": ssim,
                             "mae": mae, "exact": candidate in exact,
                             "high_confidence": distance <= 1 and ssim >= 0.8})
    return pd.DataFrame(rows, columns=["external", "reference", "distance", "ssim", "mae", "exact", "high_confidence"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "duplicates.csv")
    args = parser.parse_args()
    pairs = find_duplicates(load_manifest(args.reference).path, load_manifest(args.external).path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(args.output, index=False)
    print(f"{len(pairs)} candidate pairs, {int(pairs.exact.sum())} exact, "
          f"{int(pairs.high_confidence.sum())} high confidence -> {args.output}")


if __name__ == "__main__":
    main()
