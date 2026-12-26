"""Manifests, datasets and samplers.

A manifest is a CSV with the columns `path`, `label` (0 real, 1 fake), `source`,
`identity` and `split`. Relative paths are resolved against the manifest's folder.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from .perturbations import random_degradation

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
REQUIRED_COLUMNS = {"path", "label", "source", "identity", "split"}


def load_manifest(path):
    """Load a manifest and stop early on duplicate paths or identity leakage."""
    path = Path(path)
    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    if not set(frame.label) <= {0, 1}:
        raise ValueError("Labels must be 0 (real) or 1 (fake).")
    if frame.path.duplicated().any():
        raise ValueError("The manifest lists the same path more than once.")
    known = frame.dropna(subset=["identity"])
    # DeepFakeFace variants of one person share an identity across sources.
    family = known.source.str.replace(r"^dff_.*", "dff", regex=True)
    if (known.groupby([family, known.identity.astype(str)]).split.nunique() > 1).any():
        raise ValueError("At least one identity appears in more than one split.")
    frame["path"] = [str(path.parent / p) for p in frame.path]
    return frame


def evaluation_transform(size=224):
    return transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def training_transform(size=224):
    return transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.1),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


class FaceDataset(Dataset):
    """Images and labels from a manifest. Unreadable files raise instead of being skipped."""

    def __init__(self, frame, size=224, train=False, perturb=None):
        self.paths = frame.path.astype(str).tolist()
        self.labels = frame.label.astype(int).tolist()
        self.transform = training_transform(size) if train else evaluation_transform(size)
        self.perturb = perturb

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB")
        if self.perturb:
            image = self.perturb(image, index)
        return self.transform(image), self.labels[index]


class PairedDataset(FaceDataset):
    """Returns (clean, degraded, label). Without degradation families, both views match."""

    def __init__(self, frame, size=224, families=()):
        super().__init__(frame, size)
        self.families = families

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB")
        if torch.rand(1).item() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        clean = self.transform(image)
        if not self.families:
            return clean, clean, self.labels[index]
        rng = np.random.default_rng(int(torch.randint(2**31, (1,)).item()))
        degraded = self.transform(random_degradation(image, self.families, rng))
        return clean, degraded, self.labels[index]


def balancing_weights(frame, mode):
    """Per-image weights: equal labels, or equal labels and then equal sources within a label."""
    if mode == "class":
        return (1 / frame.groupby("label").path.transform("size")).to_numpy(copy=True)
    if mode == "source":
        per_cell = frame.groupby(["label", "source"]).path.transform("size")
        sources = frame.groupby("label").source.transform("nunique")
        return (1 / (per_cell * sources)).to_numpy(copy=True)
    raise ValueError(f"Unknown balancing mode: {mode}")


def make_loader(dataset, batch_size, workers=0, shuffle=False, balance=None, frame=None, drop_last=False):
    sampler = None
    if balance:
        weights = torch.as_tensor(balancing_weights(frame, balance), dtype=torch.double)
        sampler = WeightedRandomSampler(weights, len(dataset))
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle and sampler is None, sampler=sampler,
        num_workers=workers, pin_memory=torch.cuda.is_available(), drop_last=drop_last,
    )
