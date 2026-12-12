"""Task 6: perturbations. Every function takes a PIL image and returns a PIL image of the
SAME size (200x70) and mode, so the OCR and the demo can use them interchangeably.

strength is a number from 0 (no change) to 1 (maximum) so that all attacks can be
compared on one axis in the trade-off plot.
"""
import numpy as np
from PIL import Image


def _bilinear_remap(arr, map_x, map_y, fill=255.0):
    """Sample arr (H,W) or (H,W,C) at float coordinates; outside the image -> `fill` (white)."""
    h, w = arr.shape[:2]
    x0 = np.floor(map_x).astype(int)
    y0 = np.floor(map_y).astype(int)
    fx, fy = map_x - x0, map_y - y0
    outside = (map_x < 0) | (map_x > w - 1) | (map_y < 0) | (map_y > h - 1)
    x0c, x1c = np.clip(x0, 0, w - 1), np.clip(x0 + 1, 0, w - 1)
    y0c, y1c = np.clip(y0, 0, h - 1), np.clip(y0 + 1, 0, h - 1)
    if arr.ndim == 3:
        fx, fy, outside = fx[..., None], fy[..., None], outside[..., None]
    a = arr.astype(np.float32)
    top = a[y0c, x0c] * (1 - fx) + a[y0c, x1c] * fx
    bot = a[y1c, x0c] * (1 - fx) + a[y1c, x1c] * fx
    out = top * (1 - fy) + bot * fy
    return np.where(outside, fill, out)


def distort(img, strength=0.5, seed=None):
    """Elastic/wave distortion: the letters are bent up and down along the word,
    shifted sideways along the height, and wobbled locally.

    strength 0 -> unchanged; 0.5 -> clearly wavy but readable; 1 -> very strong.
    """
    rng = np.random.default_rng(seed)
    arr = np.array(img)
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # 1) vertical wave along the word (letters go up and down)
    dy = strength * 5.0 * np.sin(2 * np.pi * xx / rng.uniform(45, 80) + rng.uniform(0, 2 * np.pi))
    # 2) horizontal wave along the height (letters lean and shear)
    dx = strength * 3.0 * np.sin(2 * np.pi * yy / rng.uniform(30, 50) + rng.uniform(0, 2 * np.pi))

    # 3) smooth random wobble (low-resolution noise stretched to full size)
    def smooth_field(amp):
        small = rng.uniform(-1, 1, (5, 14)).astype(np.float32)
        return amp * np.array(Image.fromarray(small, mode="F").resize((w, h), Image.BILINEAR))

    dx += smooth_field(strength * 2.0)
    dy += smooth_field(strength * 2.0)

    out = _bilinear_remap(arr, xx + dx, yy + dy)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode=img.mode)


def add_gaussian_noise(img, sigma=0.1, seed=None):
    """Real Gaussian noise. sigma is on the 0-1 pixel scale (0.1 = about 25 grey levels)."""
    rng = np.random.default_rng(seed)
    arr = np.array(img).astype(np.float32) / 255.0
    arr = arr + rng.normal(0, sigma, arr.shape)
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), mode=img.mode)


def rotate(img, angle=15):
    """Rotate by `angle` degrees on a white background; size stays 200x70 (no expand)."""
    fill = 255 if img.mode == "L" else (255, 255, 255)
    return img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=fill)


def perturb(img, kind, strength, seed=None):
    """One entry point for the experiments: strength 0..1 for every attack."""
    rng = np.random.default_rng(seed)
    if strength <= 0:
        return img.copy()
    if kind == "distortion":
        return distort(img, strength, seed)
    if kind == "noise":                       # sigma 0..0.25  (0.1 at strength 0.4)
        return add_gaussian_noise(img, 0.25 * strength, seed)
    if kind == "rotation":                    # up to +-30 degrees, random direction
        return rotate(img, 30 * strength * rng.choice([-1, 1]))
    raise ValueError(f"unknown attack: {kind}")
