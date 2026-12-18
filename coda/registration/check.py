"""Where the registration moves each point of a section (for checking the registration).

The registration of a section is: centre padding to a common size, optional vertical flip, a global
rigid transform (``T`` about ``cent``), then an elastic displacement field ``D``. This module maps
points of the *original* section through these steps, so the displacement can be drawn as vectors
on the section before registration.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from ..io import image_size, imread, load_mat


@dataclass
class SectionDisplacement:
    """Displacement of one section, in pixels of the original (unregistered) image, as (x, y)."""
    points: np.ndarray            # (N, 2) grid points on the tissue
    total: np.ndarray             # (N, 2) displacement by the whole registration
    elastic: np.ndarray           # (N, 2) part of ``total`` due to the elastic registration
    tiles: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # (M, 2) elastic tile centres
    tile_size: int = 0
    flipped: bool = False


def _offset(shape, szz, padall) -> np.ndarray:
    """(x, y) shift added by :func:`coda.registration.preprocess.pad_im_both2`."""
    sz_a = np.maximum(np.floor((np.asarray(szz) - np.asarray(shape[:2])) / 2).astype(int) + int(padall), 0)
    return np.array([sz_a[1], sz_a[0]], np.float64)


def _forward_global(xy, T, cent, flip, height) -> np.ndarray:
    xy = np.array(xy, np.float64)
    if flip:
        xy[:, 1] = height - 1 - xy[:, 1]
    T = np.asarray(T, np.float64)
    cent = np.asarray(cent, np.float64).ravel()
    return (xy - cent) @ T[:2, :2] + T[2, :2] + cent


def _inverse_global(xy, T, cent, flip, height) -> np.ndarray:
    T = np.asarray(T, np.float64)
    cent = np.asarray(cent, np.float64).ravel()
    out = (np.asarray(xy, np.float64) - cent - T[2, :2]) @ np.linalg.inv(T[:2, :2]) + cent
    if flip:
        out[:, 1] = height - 1 - out[:, 1]
    return out


def _sample_field(D, xy, shape) -> np.ndarray:
    """Displacement (dx, dy) of field ``D`` (stored at any size) at points ``xy`` of an image ``shape``."""
    sy, sx = D.shape[0] / shape[0], D.shape[1] / shape[1]
    rows = (xy[:, 1] + 0.5) * sy - 0.5
    cols = (xy[:, 0] + 0.5) * sx - 0.5
    return np.column_stack([ndi.map_coordinates(D[..., c], [rows, cols], order=1, mode="nearest")
                            for c in range(2)])


def _invert_pull(D, g, shape, iterations: int = 10) -> np.ndarray:
    """Points ``q`` with ``q + D(q) = g``: where a pull field sends the content found at ``g``."""
    q = g - _sample_field(D, g, shape)
    for _ in range(iterations - 1):
        q = g - _sample_field(D, q, shape)
    return q


def section_displacement(image, warps, step: int | None = None, tissue=None) -> SectionDisplacement | None:
    """Displacement of the section ``image`` (an image of the registered folder, e.g. ``1x/S 1.tif``).

    ``warps``: the ``save_warps`` folder; ``step``: grid spacing in pixels (default: ~40 points across
    the image); ``tissue``: tissue mask to keep the grid points on (default: ``TA/<name>.tif`` next to
    the image, if any). Returns None for the reference section or a section not registered.
    """
    image, warps = Path(image), Path(warps)
    mfile, dfile = warps / f"{image.stem}.mat", warps / "D" / f"{image.stem}.mat"
    if not (mfile.exists() and dfile.exists()):
        return None
    m = load_mat(mfile)
    if "T" not in m:
        return None
    d = load_mat(dfile)
    T, cent, flip = np.asarray(m["T"]), np.asarray(m["cent"]), bool(int(np.asarray(m["f"]).ravel()[0]))
    szz, padall = np.asarray(m["szz"]).astype(int).ravel(), int(np.asarray(m["padall"]).ravel()[0])
    D = np.asarray(d["D"], np.float64)
    h, w = image_size(image)
    padded = (int(szz[0]) + 2 * padall, int(szz[1]) + 2 * padall)
    off = _offset((h, w), szz, padall)

    step = step or max(4, int(round(max(h, w) / 40)))
    ys, xs = np.mgrid[step // 2:h:step, step // 2:w:step]
    pts = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    if tissue is None:
        ta = image.parent / "TA" / f"{image.stem}.tif"
        tissue = imread(ta) if ta.exists() else None
    if tissue is not None:
        tissue = np.asarray(tissue)
        if tissue.ndim == 3:
            tissue = tissue[..., 0]
        r = np.clip(pts[:, 1].astype(int), 0, tissue.shape[0] - 1)
        c = np.clip(pts[:, 0].astype(int), 0, tissue.shape[1] - 1)
        pts = pts[tissue[r, c] > 0]

    g = _forward_global(pts + off, T, cent, flip, padded[0])
    q = _invert_pull(D, g, padded)
    out = SectionDisplacement(points=pts, total=q - off - pts, elastic=q - g, flipped=flip)

    tiles = np.asarray(d.get("tiles", np.zeros((0, 4))), np.float64).reshape(-1, 4)
    if tiles.size:
        # tile windows of the globally registered image, brought back onto the original section
        out.tiles = _inverse_global(tiles[:, :2], T, cent, flip, padded[0]) - off
        out.tile_size = int(np.asarray(d.get("tile_size", 0)).ravel()[0])
    return out
