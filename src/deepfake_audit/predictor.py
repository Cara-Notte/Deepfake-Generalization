"""Single-image inference, used by the demo and the command line.

    python -m deepfake_audit.predictor face.jpg
"""

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps

from .config import ROOT
from .data import evaluation_transform
from .explain import grad_cam
from .models import DISPLAY_NAMES, MODEL_IDS, default_device, load_checkpoint
from .perturbations import STRESS_CONDITIONS

CHECKPOINT_DIR = ROOT / "checkpoints"


class Predictor:
    def __init__(self, models, device="cpu"):
        self.models, self.device = models, device
        self.transform = evaluation_transform()

    @classmethod
    def from_directory(cls, directory=CHECKPOINT_DIR):
        """Load whichever `{model}_best.pt` files exist."""
        device = default_device()
        paths = {name: Path(directory) / f"{name}_best.pt" for name in MODEL_IDS}
        return cls({name: load_checkpoint(name, path, device) for name, path in paths.items() if path.exists()}, device)

    @torch.no_grad()
    def score(self, images):
        """Return {model: [P(fake), ...]} for a list of PIL images."""
        batch = torch.stack([self.transform(image) for image in images]).to(self.device)
        return {name: torch.softmax(model(batch).float(), 1)[:, 1].tolist() for name, model in self.models.items()}

    def heatmap(self, name, image):
        return grad_cam(name, self.models[name], self.transform(image).unsqueeze(0).to(self.device))

    def stress_test(self, image):
        """Score the image under each fixed degradation. Returns (labels, images, scores)."""
        views = [apply(image) for apply in STRESS_CONDITIONS.values()]
        return list(STRESS_CONDITIONS), views, self.score(views)


def open_image(source):
    """Open an upload or path, honouring camera rotation."""
    return ImageOps.exif_transpose(Image.open(source)).convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoints", type=Path, default=CHECKPOINT_DIR)
    args = parser.parse_args()
    predictor = Predictor.from_directory(args.checkpoints)
    if not predictor.models:
        parser.error(f"no *_best.pt files in {args.checkpoints}")
    for name, scores in predictor.score([open_image(args.image)]).items():
        print(f"{DISPLAY_NAMES[name]}: {scores[0]:.1%} fake")


if __name__ == "__main__":
    main()
