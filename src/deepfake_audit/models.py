"""Model construction and checkpoint loading."""

import timm
import torch

MODEL_IDS = {"efficientnet": "efficientnet_b0", "swin": "swin_tiny_patch4_window7_224"}
DISPLAY_NAMES = {"efficientnet": "EfficientNet-B0", "swin": "Swin-Tiny"}


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def create_model(name, pretrained=False):
    return timm.create_model(MODEL_IDS[name], pretrained=pretrained, num_classes=2)


def load_checkpoint(name, path, device="cpu"):
    """Load a `{name}_best.pt` file. `weights_only` prevents code execution from the file."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = create_model(name)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


@torch.no_grad()
def predict_loader(model, loader, device):
    """Return labels and P(fake) for every image in a loader."""
    model.eval()
    labels, scores = [], []
    for images, target in loader:
        with torch.autocast(device_type="cuda", enabled=device == "cuda"):
            logits = model(images.to(device, non_blocking=True))
        scores.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu())
        labels.append(target)
    return torch.cat(labels).numpy(), torch.cat(scores).numpy()
