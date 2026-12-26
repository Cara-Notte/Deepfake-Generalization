import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from deepfake_audit.config import ROOT
from deepfake_audit.data import balancing_weights, load_manifest
from deepfake_audit.leakage import find_duplicates
from deepfake_audit.metrics import calculate_metrics
from deepfake_audit.perturbations import STRESS_CONDITIONS, noise
from deepfake_audit.weights import fetch_checkpoints
from deepfake_audit.stacking import dual_domain_stack, logits


@pytest.fixture
def photo():
    return Image.fromarray(np.random.default_rng(1).integers(0, 255, (80, 60, 3), dtype="uint8"))


def test_perturbations_keep_size_and_noise_is_repeatable(photo):
    assert all(apply(photo).size == photo.size for apply in STRESS_CONDITIONS.values())
    assert np.array_equal(noise(photo, 0.05, 3), noise(photo, 0.05, 3))
    assert not np.array_equal(noise(photo, 0.05, 3), noise(photo, 0.05, 4))


def test_metrics_by_hand():
    result = calculate_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
    assert (result["accuracy"], result["fake_recall"], result["real_recall"], result["auc"]) == (0.5, 0.5, 0.5, 0.75)
    assert calculate_metrics([1, 1], [0.2, 0.8])["auc"] is None


def test_manifest_rejects_identity_leakage(manifest):
    frame = pd.read_csv(manifest)
    frame.loc[23, ["source", "identity"]] = frame.loc[0, ["source", "identity"]].tolist()
    frame.to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="identity"):
        load_manifest(manifest)


def test_balancing(manifest):
    frame = load_manifest(manifest).iloc[:21]
    frame = frame.assign(weight=balancing_weights(frame, "class"))
    assert np.allclose(frame.groupby("label").weight.sum(), 1)
    frame["weight"] = balancing_weights(frame, "source")
    for _, group in frame.groupby("label"):
        assert np.allclose(group.groupby("source").weight.sum(), 1 / group.source.nunique())


def test_duplicates(tmp_path, photo):
    other = Image.fromarray(np.random.default_rng(9).integers(0, 255, (80, 60, 3), dtype="uint8"))
    names = {"a.png": photo, "b.png": other, "copy.png": photo, "resaved.jpg": photo}
    for name, image in names.items():
        image.save(tmp_path / name, quality=95)
    pairs = find_duplicates([tmp_path / "a.png", tmp_path / "b.png"], [tmp_path / "copy.png", tmp_path / "resaved.jpg"])
    assert set(pairs.reference) == {tmp_path / "a.png"}
    assert pairs.exact.tolist() == [True, False]
    assert pairs.high_confidence.all()


def test_stacking_learns_and_keeps_groups_apart():
    rng = np.random.default_rng(0)

    def frame(n):
        label = rng.integers(0, 2, n)
        return pd.DataFrame({"label": label, "group": np.arange(n) // 2, "good": np.clip(label * 0.5 + rng.random(n) * 0.5, 0, 1), "weak": rng.random(n)})

    _, rows = dual_domain_stack(frame(300), frame(300), frame(200), ["good", "weak"], trees=30)
    assert all(row["auc"] > 0.9 for row in rows)
    assert np.isfinite(logits([0, 1])).all()


def test_saved_results_are_complete():
    for name in ("internal_test", "df40"):
        saved = pd.read_csv(ROOT / "results" / f"{name}.csv")
        assert set(saved.model) == {"efficientnet", "swin"}
        assert set(saved.noise) == {0, 0.01, 0.02, 0.03, 0.05}
        assert saved.auc.between(0, 1).all()


def test_download_keeps_only_matching_files(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    for name in ("good.pt", "changed.pt"):
        (source / name).write_bytes(name.encode())
    manifest = tmp_path / "weights.json"
    manifest.write_text(json.dumps({"base_url": source.as_uri() + "/", "files": {
        "good.pt": hashlib.sha256(b"good.pt").hexdigest(), "changed.pt": "0" * 64, "missing.pt": "0" * 64}}))
    assert set(fetch_checkpoints(target, manifest)) == {"changed.pt", "missing.pt"}
    assert [path.name for path in target.iterdir()] == ["good.pt"]
