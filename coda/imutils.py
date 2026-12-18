"""numpy / scipy / skimage / OpenCV equivalents of the MATLAB Image Processing Toolbox
functions used by CODA.

Geometry conventions
--------------------
* Pixel centres sit on integer coordinates, 0-based, x = column and y = row.
* An affine transform ``T`` is a 3x3 matrix in MATLAB's row-vector convention
  (``[x y 1] @ T = [x' y' 1]``).  It is applied *about* a centre point ``cent``:
  ``p' = (p - cent) @ T[:2,:2] + T[2,:2] + cent``.  This reproduces MATLAB's
  ``imwarp(im, imref2d shifted by -cent, affine2d(T), 'OutputView', same)``.
* A displacement field ``D`` (H x W x 2, ``D[...,0]`` = x, ``D[...,1]`` = y) is a *pull*
  field exactly like MATLAB's ``imwarp(im, D)``: ``out[y, x] = im[y + D[y,x,1], x + D[y,x,0]]``.
"""
from __future__ import annotations

import math
import os
from typing import Sequence

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology

# OpenCV's remap/warp use 16-bit fixed point source coordinates.
_CV_MAX_DIM = 32000
_BLOCK_ROWS = 2048


# ---------------------------------------------------------------------------
# dtype helpers
# ---------------------------------------------------------------------------
def to_uint8(x) -> np.ndarray:
    """MATLAB ``uint8(x)``: round and saturate."""
    x = np.asarray(x)
    if x.dtype == np.uint8:
        return x
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def im2double(im) -> np.ndarray:
    """MATLAB ``im2double``: integer images are scaled to [0, 1]."""
    im = np.asarray(im)
    if np.issubdtype(im.dtype, np.integer) or im.dtype == bool:
        return im.astype(np.float64) / np.iinfo(im.dtype).max if im.dtype != bool else im.astype(np.float64)
    return im.astype(np.float64)


def im2uint8(im) -> np.ndarray:
    """MATLAB ``im2uint8``: doubles in [0,1] -> [0,255], uint16 -> /257."""
    im = np.asarray(im)
    if im.dtype == np.uint8:
        return im
    if im.dtype == np.uint16:
        return to_uint8(im / 257.0)
    if im.dtype == bool:
        return im.astype(np.uint8) * 255
    return to_uint8(np.asarray(im, float) * 255.0)


def ensure_rgb(im) -> np.ndarray:
    """Grey -> 3-channel copy (MATLAB ``cat(3,im,im,im)``)."""
    im = np.asarray(im)
    if im.ndim == 2:
        return np.repeat(im[..., None], 3, axis=2)
    return im


def rgb2gray(im) -> np.ndarray:
    """MATLAB ``rgb2gray`` (0.2989, 0.5870, 0.1140); integer input returns the same dtype."""
    im = np.asarray(im)
    if im.ndim == 2:
        return im
    g = 0.2989 * im[..., 0].astype(np.float64) + 0.5870 * im[..., 1] + 0.1140 * im[..., 2]
    if np.issubdtype(im.dtype, np.integer):
        return np.clip(np.round(g), 0, np.iinfo(im.dtype).max).astype(im.dtype)
    return g


def imcomplement(im) -> np.ndarray:
    im = np.asarray(im)
    if im.dtype == bool:
        return ~im
    if np.issubdtype(im.dtype, np.integer):
        return (np.iinfo(im.dtype).max - im).astype(im.dtype)
    return 1.0 - im


def mode1d(values) -> float:
    """Most frequent value (smallest on ties, like MATLAB ``mode``). NaNs ignored."""
    v = np.asarray(values).ravel()
    if np.issubdtype(v.dtype, np.floating):
        v = v[~np.isnan(v)]
    if v.size == 0:
        return float("nan")
    if v.dtype == np.uint8:
        if v.size < MIN_BANDED:
            return int(np.argmax(np.bincount(v, minlength=256)))
        step = -(-v.size // 64)  # histogram of large images in parts, on several threads (same counts)
        counts = sum(run_bands(lambda a, b: np.bincount(v[a * step: b * step], minlength=256), 64, rows=1))
        return int(np.argmax(counts))
    vals, counts = np.unique(v, return_counts=True)
    return vals[np.argmax(counts)]


def channel_mode(im, exclude=None) -> np.ndarray:
    """Per-channel mode, MATLAB ``squeeze(mode(mode(im,2),1))``.

    ``exclude`` is an optional boolean mask of pixels to ignore.  Returns a
    length-C float array (C = 1 for grey images).
    """
    im = np.asarray(im)
    if im.ndim == 2:
        im = im[..., None]
    out = []
    for c in range(im.shape[2]):
        ch = im[..., c]
        if exclude is not None:
            ch = ch[~exclude]
        out.append(mode1d(ch))
    return np.array(out, dtype=np.float64)


def corr2(a, b) -> float:
    """MATLAB ``corr2``: Pearson correlation of two equally sized arrays."""
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt((a * a).sum() * (b * b).sum())
    if den == 0:
        return 0.0
    return float((a * b).sum() / den)


def histcounts(x, nbins: int) -> np.ndarray:
    """``histcounts(x, 0:nbins)`` for non-negative integer data: counts of 0..nbins-1."""
    x = np.asarray(x).ravel().astype(np.int64)
    x = x[(x >= 0) & (x < nbins)]
    return np.bincount(x, minlength=nbins)[:nbins]


# ---------------------------------------------------------------------------
# filtering
# ---------------------------------------------------------------------------
def fspecial_gaussian(n: int, sigma: float) -> np.ndarray:
    ax = np.arange(n) - (n - 1) / 2.0
    xx, yy = np.meshgrid(ax, ax)
    h = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return h / h.sum()


def fspecial_average(n: int) -> np.ndarray:
    return np.ones((n, n)) / float(n * n)


def imfilter(im, h, mode: str = "constant", conv: bool = False) -> np.ndarray:
    """MATLAB ``imfilter`` (correlation by default, zero padding by default).

    ``mode='reflect'`` corresponds to MATLAB ``'symmetric'``, ``'nearest'`` to ``'replicate'``.
    """
    im = np.asarray(im, np.float64)
    h = np.asarray(h, np.float64)
    if conv:
        return ndi.convolve(im, h, mode=mode, cval=0.0)
    return ndi.correlate(im, h, mode=mode, cval=0.0)


BAND_ROWS = 1024           # rows per band of the threaded whole-image filters
MIN_BANDED = 4_000_000     # pixels: smaller images are filtered in one go


def row_bands(H: int, rows: int = BAND_ROWS) -> list[tuple[int, int]]:
    """``(r0, r1)`` bands of ``rows`` rows covering ``H`` rows."""
    return [(r0, min(r0 + rows, H)) for r0 in range(0, H, rows)]


def run_bands(fn, H: int, rows: int = BAND_ROWS, max_workers: int | None = None) -> list:
    """``[fn(r0, r1) for each band]`` on several threads (NumPy/SciPy/OpenCV release the GIL), in band
    order."""
    from concurrent.futures import ThreadPoolExecutor

    bands = row_bands(H, rows)
    if len(bands) == 1:
        return [fn(*bands[0])]
    workers = min(len(bands), os.cpu_count() or 1, max_workers or len(bands))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda b: fn(*b), bands))


def _gauss2d(x2d, sigma: float, dtype) -> np.ndarray:
    """``imgaussfilt`` of one 2-D plane; large planes in bands of rows with a margin of the kernel radius
    (identical result: every output pixel sees the same input pixels, in the same order)."""
    H = x2d.shape[0]
    integer = np.issubdtype(dtype, np.integer)

    def filt(a):
        out = ndi.gaussian_filter(np.asarray(a, np.float64), sigma, truncate=2.0, mode="nearest")
        if integer:
            return np.clip(np.round(out), np.iinfo(dtype).min, np.iinfo(dtype).max).astype(dtype)
        return out

    if x2d.size < MIN_BANDED:
        return filt(x2d)
    radius = int(2.0 * float(sigma) + 0.5)  # gaussian_filter's kernel radius for truncate=2
    out = np.empty(x2d.shape, dtype if integer else np.float64)

    def band(r0, r1):
        lo, hi = max(r0 - radius, 0), min(r1 + radius, H)
        out[r0:r1] = filt(x2d[lo:hi])[r0 - lo: r0 - lo + (r1 - r0)]

    run_bands(band, H)
    return out


def imgaussfilt(im, sigma: float) -> np.ndarray:
    """MATLAB ``imgaussfilt``: kernel 2*ceil(2*sigma)+1, replicate padding, same dtype out.

    Large images are filtered in bands of rows on several threads (same result)."""
    im = np.asarray(im)
    dtype = im.dtype
    if im.ndim == 3:
        planes = [_gauss2d(im[..., c], sigma, dtype) for c in range(im.shape[2])]
        return np.stack(planes, axis=2)
    return _gauss2d(im, sigma, dtype)


def stretchlim(im, tol: Sequence[float] = (0.01, 0.99)) -> tuple[float, float]:
    x = np.asarray(im, np.float64).ravel()
    lo, hi = np.percentile(x, [tol[0] * 100, tol[1] * 100])
    if hi <= lo:
        lo, hi = float(x.min()), float(x.max())
    return float(lo), float(hi)


def imadjust(im) -> np.ndarray:
    """MATLAB ``imadjust(I)``: saturate 1 % at both ends and stretch to full range."""
    im = np.asarray(im)
    lo, hi = stretchlim(im)
    x = (im.astype(np.float64) - lo) / max(hi - lo, 1e-12)
    x = np.clip(x, 0, 1)
    if np.issubdtype(im.dtype, np.integer):
        return np.round(x * np.iinfo(im.dtype).max).astype(im.dtype)
    return x


# ---------------------------------------------------------------------------
# resizing
# ---------------------------------------------------------------------------
def imresize(im, scale: float | None = None, size: Sequence[int] | None = None,
             method: str = "bicubic") -> np.ndarray:
    """MATLAB ``imresize``. ``size`` is (H, W). ``method`` in {'nearest', 'bilinear', 'bicubic'}.

    Output size for a scale factor is ``ceil(scale * size)`` like MATLAB. For the
    default method OpenCV's INTER_AREA is used when shrinking (MATLAB anti-aliases).
    """
    im = np.asarray(im)
    h, w = im.shape[:2]
    if size is None:
        if scale is None:
            raise ValueError("give scale or size")
        if np.isscalar(scale):
            scale = (scale, scale)
        size = (int(math.ceil(h * scale[0])), int(math.ceil(w * scale[1])))
    oh, ow = int(size[0]), int(size[1])
    if (oh, ow) == (h, w):
        return im.copy()
    if method == "nearest":
        interp = cv2.INTER_NEAREST
    elif method == "bilinear":
        interp = cv2.INTER_LINEAR
    else:
        interp = cv2.INTER_AREA if (oh < h or ow < w) else cv2.INTER_CUBIC
    src = im
    cast_back = None
    if src.dtype == bool:
        src = src.astype(np.uint8)
        cast_back = bool
    elif src.dtype not in (np.uint8, np.uint16, np.int16, np.float32, np.float64):
        cast_back = src.dtype
        src = src.astype(np.float64)
    if src.ndim == 3 and src.shape[2] > 4 and interp != cv2.INTER_NEAREST:
        out = np.stack([cv2.resize(src[..., c], (ow, oh), interpolation=interp) for c in range(src.shape[2])], axis=2)
    else:
        out = cv2.resize(src, (ow, oh), interpolation=interp)
    if out.ndim == 2 and im.ndim == 3:
        out = out[..., None]
    if cast_back is bool:
        return out.astype(bool)
    if cast_back is not None:
        if np.issubdtype(cast_back, np.integer):
            out = np.round(out)
        return out.astype(cast_back)
    return out


# ---------------------------------------------------------------------------
# geometric warps
# ---------------------------------------------------------------------------


def _cubic_taps(src_len: int, dst_len: int, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV ``INTER_CUBIC`` source taps (clamped to the image) and weights of output positions ``idx``,
    computed in single precision as OpenCV does."""
    f = ((np.asarray(idx, np.float64) + 0.5) * (np.float64(src_len) / np.float64(dst_len)) - 0.5).astype(np.float32)
    s = np.floor(f).astype(np.int64)
    x = (f - s.astype(np.float32)).astype(np.float32)
    A, one = np.float32(-0.75), np.float32(1)
    x1, x2 = x + one, one - x
    c0 = ((A * x1 - np.float32(5) * A) * x1 + np.float32(8) * A) * x1 - np.float32(4) * A
    c1 = ((A + np.float32(2)) * x - (A + np.float32(3))) * x * x + one
    c2 = ((A + np.float32(2)) * x2 - (A + np.float32(3))) * x2 * x2 + one
    c3 = one - c0 - c1 - c2
    taps = np.clip(s[:, None] + np.arange(-1, 3)[None, :], 0, src_len - 1)
    return taps, np.stack([c0, c1, c2, c3], axis=1).astype(np.float64)


def imresize_at(im, size: Sequence[int], rows, cols) -> np.ndarray:
    """``imresize(im, size=size)[rows, cols]`` (default method) without making the resized image.

    For an enlargement of a float image the values are computed only at the requested pixels, with
    OpenCV's bicubic arithmetic (identical results); otherwise the image is resized.
    """
    im = np.asarray(im)
    rows = np.asarray(rows, np.int64).ravel()
    cols = np.asarray(cols, np.int64).ravel()
    h, w = im.shape[:2]
    oh, ow = int(size[0]), int(size[1])
    if im.dtype != np.float64 or oh < h or ow < w or (oh, ow) == (h, w):
        return imresize(im, size=size)[rows, cols]
    ty, wy = _cubic_taps(h, oh, rows)
    tx, wx = _cubic_taps(w, ow, cols)
    if im.ndim == 3:
        wx, wy = wx[:, :, None], wy[:, :, None]
    out = None
    for k in range(4):  # horizontal pass on each of the 4 source rows, then the vertical one (OpenCV order)
        v = im[ty[:, k], tx[:, 0]] * wx[:, 0]
        for j in range(1, 4):
            v = v + im[ty[:, k], tx[:, j]] * wx[:, j]
        out = v * wy[:, k] if out is None else out + v * wy[:, k]
    return out


class _RowResizer:
    """Rows of ``imresize(im, size=size)`` computed band by band (identical values), for an enlargement
    of a float image too large to make at once; other cases resize the whole image once."""

    def __init__(self, im, size):
        self.im = np.asarray(im)
        h, w = self.im.shape[:2]
        self.size = (int(size[0]), int(size[1]))
        oh, ow = self.size
        self.full = None
        if self.im.dtype != np.float64 or oh < h or ow < w:
            self.full = imresize(self.im, size=self.size)
        elif (oh, ow) == (h, w):
            self.full = self.im
        else:
            tx, wx = _cubic_taps(w, ow, np.arange(ow))
            if self.im.ndim == 3:
                wx = wx[:, :, None]
            # horizontal pass of every source row, once (OpenCV order: tap 0 first)
            hp = self.im[:, tx[:, 0]] * wx[:, 0]
            for j in range(1, 4):
                hp += self.im[:, tx[:, j]] * wx[:, j]
            self.hp = hp

    def rows(self, r0: int, r1: int) -> np.ndarray:
        if self.full is not None:
            return self.full[r0:r1]
        ty, wy = _cubic_taps(self.im.shape[0], self.size[0], np.arange(r0, r1))
        hp = self.hp
        out = np.empty((r1 - r0,) + hp.shape[1:])
        tmp = np.empty(hp.shape[1:])
        for i in range(r1 - r0):  # vertical pass, row by row (small buffers, same arithmetic)
            o = out[i]
            np.multiply(hp[ty[i, 0]], wy[i, 0], out=o)
            for k in range(1, 4):
                np.multiply(hp[ty[i, k]], wy[i, k], out=tmp)
                o += tmp
        return out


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


_WARP_ROWS = 256      # output rows per band of a warp
_WARP_THREADS = 8     # bands warped at once


def _warp_blocks(im, out_shape, coords, order, fill):
    """Run ``_remap`` in horizontal bands of output rows, several at once: ``coords(r0, r1)`` gives the
    source (x, y) of rows ``r0:r1``. Bounded memory on whole-slide images; each pixel is computed as in one
    go."""
    H, W = out_shape
    nchan = im.shape[2] if im.ndim == 3 else None
    out = np.empty((H, W) if nchan is None else (H, W, nchan), dtype=im.dtype)

    def band(r0, r1):
        mx, my = coords(r0, r1)
        out[r0:r1] = _remap(im, mx, my, order, fill)

    if H * W < MIN_BANDED:
        band(0, H)
    else:
        run_bands(band, H, rows=_WARP_ROWS, max_workers=_WARP_THREADS)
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
    # p = (p' - c - t) @ Ainv + c, from a row vector of x and a column vector of y (same arithmetic as on
    # full coordinate grids)
    px = np.arange(out_shape[1], dtype=np.float64) - cent[0] - t[0]
    pxx, pxy = px * Ainv[0, 0], px * Ainv[0, 1]

    def coords(r0, r1):
        py = (np.arange(r0, r1, dtype=np.float64) - cent[1] - t[1])[:, None]
        return pxx + py * Ainv[1, 0] + cent[0], pxy + py * Ainv[1, 1] + cent[1]

    return _warp_blocks(im, out_shape, coords, order, fill)


def warp_displacement(im, D, fill=0, order: int = 0, scale: float = 1.0) -> np.ndarray:
    """MATLAB ``imwarp(im, D, 'nearest', 'FillValues', fill)`` with a pull displacement field.

    A field smaller than the image is enlarged (``imresize``) and multiplied by ``scale`` (the field of a
    lower resolution) band by band, never as a whole: at 10x it would take several GB.
    """
    im = np.asarray(im)
    H, W = im.shape[:2]
    rs = _RowResizer(np.asarray(D, np.float64), (H, W))
    xs = np.arange(W, dtype=np.float64)

    def coords(r0, r1):
        d = rs.rows(r0, r1)
        if scale != 1:
            d = d * scale
        return xs + d[..., 0], np.arange(r0, r1, dtype=np.float64)[:, None] + d[..., 1]

    return _warp_blocks(im, (H, W), coords, order, fill)


def make_tform(deg: float, tx: float = 0.0, ty: float = 0.0) -> np.ndarray:
    """``affine2d([cosd -sind 0; sind cosd 0; tx ty 1])``."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [tx, ty, 1.0]])


def transform_points(xy, T, cent=(0.0, 0.0)) -> np.ndarray:
    """``transformPointsForward(tform, xy - cent) + cent``."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    T = np.asarray(T, np.float64)
    cent = np.asarray(cent, np.float64)
    return (xy - cent) @ T[:2, :2] + T[2, :2] + cent


def imrotate(im, deg: float, crop: bool = False, order: int = 0, fill=0) -> np.ndarray:
    """MATLAB ``imrotate`` (counter-clockwise, nearest neighbour by default).

    ``crop=True`` is MATLAB's ``'crop'`` bounding box; otherwise ``'loose'``.
    """
    im = np.asarray(im)
    if deg % 360 == 0:
        return im.copy()
    k = int(round(deg / 90)) % 4
    if deg % 90 == 0 and (not crop or k == 2 or im.shape[0] == im.shape[1]):
        return np.ascontiguousarray(np.rot90(im, k=k))
    if crop:  # 'crop' keeps the input size, also for 90 and 270 degrees on a non-square image
        return warp_affine(im, make_tform(deg), fill=fill, order=order)
    dtype = im.dtype
    src = im.astype(np.float64) if dtype == bool else im
    axes = (1, 0)
    out = ndi.rotate(src, deg, axes=axes, reshape=True, order=order, mode="constant", cval=fill)
    if dtype == bool:
        return out > 0.5
    return out.astype(dtype, copy=False)


def imtranslate(im, shift, order: int = 1, fill=0) -> np.ndarray:
    """MATLAB ``imtranslate(im, [tx ty], 'OutputView', 'same')`` (linear interpolation)."""
    T = np.eye(3)
    T[2, 0] = shift[0]
    T[2, 1] = shift[1]
    return warp_affine(im, T, cent=(0.0, 0.0), fill=fill, order=order)


def padarray(im, pad, value=0, where: str = "both") -> np.ndarray:
    """MATLAB ``padarray`` with constant value. ``pad`` = (rows, cols)."""
    im = np.asarray(im)
    pr, pc = int(pad[0]), int(pad[1])
    if where == "both":
        spec = [(pr, pr), (pc, pc)]
    elif where == "pre":
        spec = [(pr, 0), (pc, 0)]
    else:
        spec = [(0, pr), (0, pc)]
    if im.ndim == 3:
        spec.append((0, 0))
    return np.pad(im, spec, mode="constant", constant_values=value)


def imcrop(im, rect) -> np.ndarray:
    """MATLAB ``imcrop(im, [x y w h])`` (0-based x, y)."""
    x, y, w, h = [int(round(v)) for v in rect]
    return im[max(y, 0):y + h + 1, max(x, 0):x + w + 1]


# ---------------------------------------------------------------------------
# binary morphology
# ---------------------------------------------------------------------------
def disk(r: int) -> np.ndarray:
    return morphology.disk(int(r)).astype(bool)


# Binary morphology with OpenCV: the same pixels as skimage.morphology (mode "reflect" borders) and
# scipy's binary_fill_holes, but tens of times faster on whole-slide images (a closing with disk(10)
# on a 16000 x 21000 image took more than 4 minutes with skimage). The skimage versions are kept as
# ``_sk_*`` (references for the tests, and used for even-sized footprints).

def _cv_morph(bw, footprint, op) -> np.ndarray | None:
    fp = np.asarray(footprint, bool)
    if (fp.ndim != 2 or fp.shape[0] % 2 == 0 or fp.shape[1] % 2 == 0
            or not np.array_equal(fp, fp[::-1, ::-1])):
        return None  # only odd, symmetric footprints (disks): no centring or mirroring differences
    src = np.asarray(bw, bool)
    if src.ndim != 2 or src.size == 0 or fp.shape[0] // 2 >= src.shape[0] or fp.shape[1] // 2 >= src.shape[1]:
        return None  # footprint larger than the image: the reflected borders are repeated differently
    src = np.ascontiguousarray(src, dtype=np.uint8)
    kernel = np.ascontiguousarray(fp, dtype=np.uint8)
    steps = {cv2.MORPH_CLOSE: (cv2.dilate, cv2.erode), cv2.MORPH_OPEN: (cv2.erode, cv2.dilate),
             cv2.MORPH_DILATE: (cv2.dilate,), cv2.MORPH_ERODE: (cv2.erode,)}[op]
    for fn in steps:
        src = fn(src, kernel, borderType=cv2.BORDER_REFLECT)
    return src.astype(bool)


def _sk_imclose(bw, footprint) -> np.ndarray:
    return morphology.closing(np.asarray(bw, bool), footprint).astype(bool)


def _sk_imopen(bw, footprint) -> np.ndarray:
    return morphology.opening(np.asarray(bw, bool), footprint).astype(bool)


def _sk_imdilate(bw, footprint) -> np.ndarray:
    return morphology.dilation(np.asarray(bw, bool), footprint).astype(bool)


def _sk_imerode(bw, footprint) -> np.ndarray:
    return morphology.erosion(np.asarray(bw, bool), footprint).astype(bool)


def imclose(bw, footprint) -> np.ndarray:
    out = _cv_morph(bw, footprint, cv2.MORPH_CLOSE)
    return _sk_imclose(bw, footprint) if out is None else out


def imopen(bw, footprint) -> np.ndarray:
    out = _cv_morph(bw, footprint, cv2.MORPH_OPEN)
    return _sk_imopen(bw, footprint) if out is None else out


def imdilate(bw, footprint) -> np.ndarray:
    out = _cv_morph(bw, footprint, cv2.MORPH_DILATE)
    return _sk_imdilate(bw, footprint) if out is None else out


def imerode(bw, footprint) -> np.ndarray:
    out = _cv_morph(bw, footprint, cv2.MORPH_ERODE)
    return _sk_imerode(bw, footprint) if out is None else out


def _ndi_fill_holes(bw) -> np.ndarray:
    return ndi.binary_fill_holes(np.asarray(bw, bool))


def imfill_holes(bw) -> np.ndarray:
    """Fill the holes: background not 4-connected to the image border (as scipy's binary_fill_holes)."""
    bw = np.asarray(bw, bool)
    if bw.ndim != 2 or bw.size == 0:
        return _ndi_fill_holes(bw)
    bg = np.zeros((bw.shape[0] + 2, bw.shape[1] + 2), np.uint8)
    bg[1:-1, 1:-1] = ~bw
    bg[0, :] = bg[-1, :] = 1
    bg[:, 0] = bg[:, -1] = 1
    cv2.floodFill(bg, None, (0, 0), 0, flags=4)  # the background reached from the border
    return bw | (bg[1:-1, 1:-1] > 0)


def _sk_bwareaopen(bw, min_size: int) -> np.ndarray:
    bw = np.asarray(bw, bool)
    if min_size <= 1:
        return bw.copy()
    try:  # skimage >= 0.26: max_size removes components with <= max_size pixels
        return morphology.remove_small_objects(bw, max_size=int(min_size) - 1, connectivity=2)
    except TypeError:
        return morphology.remove_small_objects(bw, min_size=int(min_size), connectivity=2)


def bwareaopen(bw, min_size: int) -> np.ndarray:
    """Remove 8-connected components smaller than ``min_size`` pixels."""
    bw = np.asarray(bw, bool)
    if min_size <= 1 or bw.ndim != 2 or not bw.any():
        return bw.copy()
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S)
    keep = stats[:, cv2.CC_STAT_AREA] >= int(min_size)
    keep[0] = False
    return keep[lab]


def bwlabel(bw) -> tuple[np.ndarray, int]:
    """8-connected labelling, returns (labels, n)."""
    lab, n = ndi.label(np.asarray(bw, bool), structure=np.ones((3, 3), bool))
    return lab, int(n)


def bwareafilt_largest(bw, n: int = 1) -> np.ndarray:
    """``bwareafilt(bw, n)``: keep the ``n`` largest components."""
    lab, num = bwlabel(bw)
    if num == 0:
        return np.zeros_like(np.asarray(bw, bool))
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    keep = np.argsort(counts)[::-1][:n]
    return np.isin(lab, keep)


def keep_large_components(bw, fraction: float) -> np.ndarray:
    """Keep components whose area >= (largest area) / fraction (CODA idiom)."""
    lab, num = bwlabel(bw)
    if num == 0:
        return np.zeros_like(np.asarray(bw, bool))
    N = np.bincount(lab.ravel()).astype(np.float64)
    N[0] = 0
    N[N < N.max() / fraction] = 0
    return N[lab] > 0


def bwdist(bw) -> np.ndarray:
    """Euclidean distance to the nearest non-zero pixel."""
    return ndi.distance_transform_edt(~np.asarray(bw, bool))


def regionprops_centroids(bw) -> np.ndarray:
    """``cat(1, regionprops(bw,'Centroid').Centroid)`` as an N x 2 (x, y) array."""
    lab, _ = bwlabel(bw)
    props = measure.regionprops(lab)
    if not props:
        return np.zeros((0, 2))
    return np.array([[p.centroid[1], p.centroid[0]] for p in props])


# ---------------------------------------------------------------------------
# small interactive helpers (matplotlib)
# ---------------------------------------------------------------------------
def select_rectangle(im, title: str = "drag a rectangle, then close the window") -> tuple[int, int, int, int]:
    """Interactive replacement of MATLAB ``imcrop``: returns (x, y, w, h), 0-based."""
    import matplotlib.pyplot as plt
    from matplotlib.widgets import RectangleSelector

    rect = {}
    fig, ax = plt.subplots()
    ax.imshow(im, cmap="gray" if np.ndim(im) == 2 else None)
    ax.set_title(title)

    def onselect(eclick, erelease):
        x0, x1 = sorted([eclick.xdata, erelease.xdata])
        y0, y1 = sorted([eclick.ydata, erelease.ydata])
        rect.update(x=int(round(x0)), y=int(round(y0)), w=int(round(x1 - x0)), h=int(round(y1 - y0)))

    selector = RectangleSelector(ax, onselect, useblit=True, interactive=True)
    plt.show(block=True)
    del selector
    if not rect:
        raise RuntimeError("no rectangle selected")
    return rect["x"], rect["y"], rect["w"], rect["h"]


def ginput(im, n: int = 1, title: str = "") -> np.ndarray:
    """Show an image and collect ``n`` clicks; returns n x 2 (x, y)."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.imshow(im, cmap="gray" if np.ndim(im) == 2 else None)
    ax.set_title(title)
    pts = plt.ginput(n, timeout=0)
    plt.close(fig)
    return np.array(pts, dtype=np.float64).reshape(-1, 2)
