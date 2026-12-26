"""Experiment configuration shared by the notebooks, command-line tools and demo."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "experiment.json"


def load_config(path=DEFAULT_CONFIG):
    """Read the experiment file and resolve its paths against the repository root."""
    config = json.loads(Path(path).read_text())
    for key in ("index_path", "df40_manifest", "output_dir"):
        config[key] = ROOT / config[key]
    return config
