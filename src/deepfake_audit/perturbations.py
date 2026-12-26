"""Image degradations used for training arms and robustness checks.

Every function takes and returns an RGB PIL image. Noise strength is expressed on
a 0-1 pixel scale.
"""

import io

import numpy as np
from PIL import Image, ImageFilter

FAMILIES = ("jpeg", "downscale", "blur", "noise")


def jpeg(image, quality):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=int(quality))
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def downscale(image, short_side):
    """Shrink the short side to `short_side` pixels, then restore the original size."""
    width, height = image.size
    scale = short_side / min(width, height)
    if scale >= 1:
        return image
    small = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(small, Image.Resampling.BILINEAR).resize(
        (width, height), Image.Resampling.BILINEAR
    )


def blur(image, radius):
    return image.filter(ImageFilter.GaussianBlur(radius))


def noise(image, sigma, seed=0):
    rng = np.random.default_rng(seed)
    pixels = np.asarray(image, dtype=np.float32) / 255
    pixels = np.clip(pixels + rng.normal(0, sigma, pixels.shape), 0, 1)
    return Image.fromarray((pixels * 255).round().astype(np.uint8))


def random_degradation(image, families, rng):
    """Apply each requested family once, with strength drawn from the study's ranges."""
    if "downscale" in families:
        image = downscale(image, int(rng.integers(64, 225)))
    if "blur" in families:
        image = blur(image, rng.uniform(0.1, 1.5))
    if "noise" in families:
        image = noise(image, rng.uniform(0.01, 0.05), int(rng.integers(2**31)))
    if "jpeg" in families:
        image = jpeg(image, int(rng.integers(30, 101)))
    return image


# Fixed conditions from the quality-shift and noise audits, shown in the demo.
STRESS_CONDITIONS = {
    "Original": lambda image: image,
    "JPEG quality 40": lambda image: jpeg(image, 40),
    "Downscaled to 96 px": lambda image: downscale(image, 96),
    "Blur 1.5": lambda image: blur(image, 1.5),
    "Noise 0.03": lambda image: noise(image, 0.03),
    "Noise 0.05": lambda image: noise(image, 0.05),
}
