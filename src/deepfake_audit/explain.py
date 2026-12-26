"""Heatmaps of the regions that raise a model's fake score.

They describe model behaviour. They do not locate manipulated pixels.
"""

import numpy as np
import torch
from PIL import Image


def _target_layer(name, model):
    return model.conv_head if name == "efficientnet" else model.layers[-1].blocks[-1]


def grad_cam(name, model, batch):
    """Grad-CAM for the fake logit, scaled to 0-1, for a batch of one image."""
    captured = {}
    handle = _target_layer(name, model).register_forward_hook(
        lambda _module, _inputs, output: captured.update(activation=output))
    try:
        with torch.enable_grad():
            logits = model(batch.detach().clone().requires_grad_(True))
            gradient = torch.autograd.grad(logits[0, 1], captured["activation"])[0]
    finally:
        handle.remove()
    activation = captured["activation"].detach()
    if name == "swin":  # Swin keeps channels last
        activation, gradient = activation.permute(0, 3, 1, 2), gradient.permute(0, 3, 1, 2)
    cam = (activation * gradient.mean((2, 3), keepdim=True)).sum(1)[0].clamp(min=0).cpu().numpy()
    return cam / cam.max() if cam.max() > 0 else cam


def overlay(image, heatmap, color=(180, 35, 90), strength=0.8):
    """Tint an image in one hue, with opacity following the heatmap."""
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    resized = Image.fromarray(np.uint8(np.clip(heatmap, 0, 1) * 255)).resize(image.size, Image.Resampling.BICUBIC)
    alpha = np.asarray(resized, dtype=np.float32)[..., None] / 255 * strength
    return Image.fromarray(np.uint8(base * (1 - alpha) + np.array(color, dtype=np.float32) * alpha))
