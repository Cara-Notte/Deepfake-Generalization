import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from deepfake_audit import predictor as predictor_module
from deepfake_audit.config import ROOT
from deepfake_audit.data import load_manifest
from deepfake_audit.evaluate import evaluate
from deepfake_audit.explain import overlay
from deepfake_audit.finetune import finetune
from deepfake_audit.models import create_model, load_checkpoint
from deepfake_audit.predictor import Predictor
from deepfake_audit.train import train
from deepfake_audit import weights

SETTINGS = json.loads((ROOT / "configs" / "experiment.json").read_text())["training"] | {
    "image_size": 64, "batch_size": 4, "num_workers": 0, "max_epochs": 1}


def test_train_resume_finetune_evaluate(manifest, tmp_path):
    frame = load_manifest(manifest)
    best = train("efficientnet", frame, SETTINGS, tmp_path / "run", pretrained=False, device="cpu")
    train("efficientnet", frame, SETTINGS, tmp_path / "run", pretrained=False, device="cpu")
    assert len(json.loads((tmp_path / "run" / "efficientnet_history.json").read_text())) == 1

    before = torch.load(best, weights_only=True)["model"]["classifier.weight"]
    training = frame[frame.split == "train"]
    path = finetune(load_checkpoint("efficientnet", best), training, "full", tmp_path / "ft", batch_size=4, size=64, device="cpu")[0]
    assert not torch.equal(before, torch.load(path, weights_only=True)["model"]["classifier.weight"])

    test = frame[frame.split == "test"].reset_index(drop=True)
    model = load_checkpoint("efficientnet", path)
    table, predictions = evaluate(model, test, "cpu", (0.05,), (7, 42), size=64)
    assert len(table) == 3 and predictions.probability_fake.between(0, 1).all()
    again, _ = evaluate(model, test, "cpu", (0.05,), (7, 42), size=64)
    assert table.equals(again)


def test_training_pauses_and_continues(manifest, tmp_path):
    frame, settings = load_manifest(manifest), SETTINGS | {"max_epochs": 2}
    for epochs in (1, 2):
        train("efficientnet", frame, settings, tmp_path, pretrained=False, device="cpu", max_hours=1e-9)
        assert len(json.loads((tmp_path / "efficientnet_history.json").read_text())) == epochs


@pytest.fixture
def checkpoints(tmp_path):
    for name in ("efficientnet", "swin"):
        torch.manual_seed(0)
        torch.save({"model": create_model(name).state_dict()}, tmp_path / f"{name}_best.pt")
    return tmp_path


def test_predictor_and_heatmaps(checkpoints):
    predictor = Predictor.from_directory(checkpoints)
    photo = Image.fromarray(np.random.default_rng(2).integers(0, 255, (90, 70, 3), dtype="uint8"))
    labels, views, scores = predictor.stress_test(photo)
    assert set(scores) == {"efficientnet", "swin"}
    assert len(labels) == len(views) == len(scores["swin"])
    for name in scores:
        heatmap = predictor.heatmap(name, photo)
        assert heatmap.shape == (7, 7) and 0 <= heatmap.min() <= heatmap.max() <= 1
        assert overlay(photo, heatmap).size == photo.size


def test_app_opens_without_models(monkeypatch, tmp_path):
    monkeypatch.setattr(predictor_module, "CHECKPOINT_DIR", tmp_path)
    monkeypatch.setattr(weights, "fetch_checkpoints", lambda folder: {"swin_best.pt": "offline"})
    monkeypatch.syspath_prepend(str(ROOT / "app"))
    app = AppTest.from_file(str(Path(ROOT) / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not app.exception
    assert "not available" in app.subheader[0].value
