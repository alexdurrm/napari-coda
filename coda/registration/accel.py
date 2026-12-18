"""GPU versions (PyTorch / CUDA) of the two costly parts of the global registration: the Radon
transforms and the FFT cross-correlations.

The registration calls :func:`configure` with the ``[registration] device`` setting:
``""`` (auto) uses the GPU when PyTorch sees one, ``"cuda"`` requires it, ``"cpu"`` never uses it.
Until then (e.g. when the functions are used on their own) everything runs on the CPU.
The GPU results match the CPU ones to rounding (bilinear interpolation in float32, as OpenCV;
FFTs in float64).
"""
from __future__ import annotations

import logging
import math

import numpy as np

log = logging.getLogger(__name__)

_device = None  # torch.device when the GPU is used, else None
MIN_GPU_FFT = 512 * 512  # smaller cross-correlations stay on the CPU (copying to the GPU costs more)


def configure(device: str | None = "") -> str:
    """Choose where the registration computes: returns ``"cuda"`` or ``"cpu"``."""
    global _device
    _device = None
    device = (device or "").strip().lower()
    if device == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError:
        if device == "cuda":
            raise RuntimeError("[registration] device = 'cuda' needs PyTorch with CUDA (see pytorch.org)")
        log.debug("PyTorch not installed: registration on the CPU")
        return "cpu"
    if not torch.cuda.is_available():
        if device == "cuda":
            raise RuntimeError("[registration] device = 'cuda' but PyTorch sees no GPU (CPU-only build?)")
        log.debug("PyTorch sees no GPU: registration on the CPU")
        return "cpu"
    _device = torch.device("cuda")
    log.info(f"registration on the GPU: {torch.cuda.get_device_name(_device)}")
    return "cuda"


def use_gpu() -> bool:
    return _device is not None


def _chunk(n: int, per_item_bytes: int, budget: int = 1 << 30) -> int:
    return max(1, min(n, budget // max(per_item_bytes, 1)))


def radon_gpu(image, theta) -> np.ndarray:
    """Same as :func:`coda.registration.global_reg.radon`, on the GPU (all angles at once)."""
    import cv2
    import torch
    import torch.nn.functional as F

    image = np.asarray(image, np.float64)
    diag = int(math.ceil(math.sqrt(2) * max(image.shape)))
    pad = []
    for s in image.shape:
        before = int(math.ceil((diag - s) / 2))
        pad.append((before, diag - s - before))
    padded = np.pad(image, pad, mode="constant")
    n = max(padded.shape)
    padded = np.pad(padded, [(0, n - padded.shape[0]), (0, n - padded.shape[1])])
    src = torch.from_numpy(padded.astype(np.float32)).to(_device)[None, None]
    center = ((n - 1) / 2.0, (n - 1) / 2.0)

    # inverse maps of the OpenCV rotations (dst -> src pixel coordinates), converted to the normalised
    # coordinates of affine_grid / grid_sample (align_corners: u = 2 x / (n - 1) - 1)
    inv = np.stack([cv2.invertAffineTransform(cv2.getRotationMatrix2D(center, -float(a), 1.0)) for a in theta])
    A, t = inv[:, :, :2], inv[:, :, 2]
    tn = A.sum(axis=2) + 2.0 * t / (n - 1) - 1.0
    norm = torch.from_numpy(np.concatenate([A, tn[:, :, None]], axis=2).astype(np.float32)).to(_device)
    u = torch.linspace(-1.0, 1.0, n, device=_device)
    U, V = u[None, None, :], u[None, :, None]  # x along columns, y along rows
    out = torch.empty((n, len(theta)), dtype=torch.float64, device=_device)
    step = _chunk(len(theta), n * n * 4 * 3, budget=2 << 30)  # grid (2 floats) + sampled image, per angle
    for i in range(0, len(theta), step):
        m = norm[i: i + step, :, :, None, None]  # a x 2 x 3 x 1 x 1
        g = torch.stack([m[:, 0, 0] * U + m[:, 0, 1] * V + m[:, 0, 2],
                         m[:, 1, 0] * U + m[:, 1, 1] * V + m[:, 1, 2]], dim=-1)  # a x n x n x 2
        rot = F.grid_sample(src.expand(len(m), -1, -1, -1), g, mode="bilinear", padding_mode="zeros",
                            align_corners=True)
        out[:, i: i + len(m)] = rot[:, 0].sum(dim=1).T.double()
    return out.cpu().numpy()


def xcorr_gpu(a, b_flipped, size) -> np.ndarray:
    """Full cross-correlation of real images by FFT on the GPU: ``b_flipped`` is ``b[::-1, ::-1]``."""
    import torch

    ta = torch.from_numpy(np.ascontiguousarray(a, np.float64)).to(_device)
    tb = torch.from_numpy(np.ascontiguousarray(b_flipped, np.float64)).to(_device)
    c = torch.fft.irfft2(torch.fft.rfft2(tb, s=size) * torch.fft.rfft2(ta, s=size), s=size)
    return c.cpu().numpy()
