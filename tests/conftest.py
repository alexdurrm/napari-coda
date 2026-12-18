import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_tissue_rgb(rng, n=260, seed_shift=(0, 0)):
    """Synthetic H&E-like RGB section: pink/purple blobs on a white background."""
    yy, xx = np.mgrid[0:n, 0:n]
    dens = np.zeros((n, n))
    for _ in range(35):
        cx, cy = rng.uniform(50, n - 50, 2)
        r = rng.uniform(8, 25)
        dens += np.exp(-((xx - cx - seed_shift[0]) ** 2 + (yy - cy - seed_shift[1]) ** 2) / (2 * r**2)) * rng.uniform(0.4, 1)
    inside = (xx - n / 2) ** 2 / (0.38 * n) ** 2 + (yy - n / 2) ** 2 / (0.28 * n) ** 2 <= 1
    dens = dens / dens.max()
    im = np.ones((n, n, 3)) * 245
    im[..., 0] = 245 - 110 * dens * inside
    im[..., 1] = 245 - 170 * dens * inside
    im[..., 2] = 245 - 60 * dens * inside
    im[inside & (dens < 0.05)] = [230, 200, 215]
    return np.clip(im, 0, 255).astype(np.uint8)


@pytest.fixture
def rng():
    return np.random.default_rng(42)
