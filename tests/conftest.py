import numpy as np
import pandas as pd
import pytest
from PIL import Image


@pytest.fixture
def manifest(tmp_path):
    """24 tiny images. Fakes are brighter, so a model could learn the difference."""
    rng, rows = np.random.default_rng(0), []
    for i in range(24):
        label = i % 2
        pixels = rng.integers(0, 120, (40, 40, 3)) + 120 * label
        Image.fromarray(pixels.astype("uint8")).save(tmp_path / f"{i}.png")
        source = "a" if i % 6 < 4 else "b"
        rows.append({"path": f"{i}.png", "label": label, "source": source, "identity": f"p{i}",
                     "split": "train" if i < 12 else "val" if i < 18 else "test"})
    path = tmp_path / "index.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
