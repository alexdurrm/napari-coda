"""Frozen copy of the original image warps (before the speed-up), for equivalence tests. Do not optimise."""
import math

import cv2
import numpy as np
from scipy import ndimage as ndi

from coda.imutils import _CV_MAX_DIM, imresize

_BLOCK_ROWS = 2048


def _border_value(fill, nchan: int):
    f = np.atleast_1d(np.asarray(fill, np.float64))
    if f.size == 1:
        f = np.repeat(f, max(nchan, 1))
    return [float(v) for v in f[:4]] if nchan > 1 else float(f[0])


def _remap(im: np.ndarray, map_x: np.ndarray, map_y: np.ndarray, order: int, fill) -> np.ndarray:
    """out[y,x] = im[map_y[y,x], map_x[y,x]] (nearest or linear, constant fill)."""
    nchan = im.shape[2] if im.ndim == 3 else 1
    dtype = im.dtype
    src = im
    if src.dtype == bool:
        src = src.astype(np.uint8)
    if max(src.shape[0], src.shape[1]) < _CV_MAX_DIM and src.dtype in (np.uint8, np.uint16, np.int16, np.float32, np.float64) and nchan <= 4:
        interp = cv2.INTER_NEAREST if order == 0 else cv2.INTER_LINEAR
        out = cv2.remap(src, map_x.astype(np.float32), map_y.astype(np.float32), interp,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=_border_value(fill, nchan))
    else:
        f = np.atleast_1d(np.asarray(fill, np.float64))
        if f.size == 1:
            f = np.repeat(f, nchan)
        coords = np.stack([map_y, map_x])
        if im.ndim == 3:
            out = np.stack([ndi.map_coordinates(src[..., c], coords, order=order, mode="constant", cval=f[c])
                            for c in range(nchan)], axis=2)
        else:
            out = ndi.map_coordinates(src, coords, order=order, mode="constant", cval=f[0])
    if out.ndim == 2 and im.ndim == 3:
        out = out[..., None]
    if dtype == bool:
        return out.astype(bool)
    return out.astype(dtype, copy=False)


def _warp_blocks(im, out_shape, coord_fn, order, fill):
    """Run ``_remap`` in horizontal bands to bound memory on whole-slide images."""
    H, W = out_shape
    nchan = im.shape[2] if im.ndim == 3 else None
    out = np.empty((H, W) if nchan is None else (H, W, nchan), dtype=im.dtype)
    xs = np.arange(W, dtype=np.float64)
    for r0 in range(0, H, _BLOCK_ROWS):
        r1 = min(H, r0 + _BLOCK_ROWS)
        ys = np.arange(r0, r1, dtype=np.float64)
        xx, yy = np.meshgrid(xs, ys)
        mx, my = coord_fn(xx, yy)
        out[r0:r1] = _remap(im, mx, my, order, fill)
    return out


def warp_affine(im, T, cent=None, fill=0, order: int = 0, out_shape=None) -> np.ndarray:
    """MATLAB ``imwarp(im, Rin, affine2d(T), 'OutputView', Rin)`` with ``Rin`` shifted by ``-cent``.

    ``T`` is 3x3 (row-vector convention).  ``cent`` = (cx, cy); defaults to the image centre.
    ``order`` 0 = nearest, 1 = linear.
    """
    im = np.asarray(im)
    H, W = im.shape[:2]
    if out_shape is None:
        out_shape = (H, W)
    T = np.asarray(T, np.float64)
    A = T[:2, :2]
    t = T[2, :2]
    if cent is None:
        cent = np.array([(W - 1) / 2.0, (H - 1) / 2.0])
    cent = np.asarray(cent, np.float64)
    Ainv = np.linalg.inv(A)

    def coord_fn(xx, yy):
        px = xx - cent[0] - t[0]
        py = yy - cent[1] - t[1]
        # p = (p' - c - t) @ Ainv + c
        mx = px * Ainv[0, 0] + py * Ainv[1, 0] + cent[0]
        my = px * Ainv[0, 1] + py * Ainv[1, 1] + cent[1]
        return mx, my

    return _warp_blocks(im, out_shape, coord_fn, order, fill)


def warp_displacement(im, D, fill=0, order: int = 0) -> np.ndarray:
    """MATLAB ``imwarp(im, D, 'nearest', 'FillValues', fill)`` with a pull displacement field."""
    im = np.asarray(im)
    D = np.asarray(D, np.float64)
    if D.shape[:2] != im.shape[:2]:
        D = imresize(D, size=im.shape[:2])

    def coord_fn(xx, yy):
        r0 = int(yy[0, 0])
        r1 = r0 + yy.shape[0]
        return xx + D[r0:r1, :, 0], yy + D[r0:r1, :, 1]

    return _warp_blocks(im, im.shape[:2], coord_fn, order, fill)


def make_tform(deg: float, tx: float = 0.0, ty: float = 0.0) -> np.ndarray:
    """``affine2d([cosd -sind 0; sind cosd 0; tx ty 1])``."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [tx, ty, 1.0]])


def apply_one(IM, T, cent, f, D, scale, pn):
    """What apply_image_registration did to one padded image."""
    if f == 1:
        IM = IM[::-1]
    cent = np.asarray(cent, np.float64) * scale
    T = np.asarray(T, np.float64).copy()
    T[2, :2] *= scale
    IMG = warp_affine(IM, T, cent, fill=pn, order=0)
    D2 = imresize(D, size=IM.shape[:2]) * scale
    return warp_displacement(IMG, D2, fill=pn)
