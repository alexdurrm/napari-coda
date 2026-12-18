"""Cross-correlation based displacement estimation (ports of bpassW, xcorrf2,
mskcircle2_rect, gcnt and calculate_transform; originally by Pei-Hsun Wu, JHU)."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import scipy.fft as sfft
from scipy import ndimage as ndi

from . import accel

from ..imutils import fspecial_average, fspecial_gaussian


def bpassW(arr, lnoise: float, lobject: float) -> np.ndarray:
    """Band-pass filter: gaussian(lnoise*sqrt(2)) minus box average, clipped at 0.

    Equivalent to ``imfilter`` with ``fspecial('gaussian', N, b*sqrt(2))`` and
    ``fspecial('average', N)`` (N = 2*round(lobject)+1, symmetric padding), computed with
    separable filters.
    """
    arr = np.asarray(arr, np.float64)
    b = float(lnoise)
    w = int(round(lobject))
    N = 2 * w + 1
    arrg = ndi.gaussian_filter(arr, b * math.sqrt(2), mode="reflect", radius=w)
    arra = ndi.uniform_filter(arr, size=N, mode="reflect")
    return np.maximum(arrg - arra, 0)


def bpassW_direct(arr, lnoise: float, lobject: float) -> np.ndarray:
    """Reference implementation of :func:`bpassW` with explicit 2D kernels (used in tests)."""
    arr = np.asarray(arr, np.float64)
    b = float(lnoise)
    w = int(round(lobject))
    N = 2 * w + 1
    arrg = ndi.convolve(arr, fspecial_gaussian(N, b * math.sqrt(2)), mode="reflect")
    arra = ndi.convolve(arr, fspecial_average(N), mode="reflect")
    return np.maximum(arrg - arra, 0)


def xcorrf2(a, b=None) -> np.ndarray:
    """Two-dimensional cross-correlation via FFT (equivalent to ``xcorr2(a, b)``).

    Real images use real FFTs on all CPU cores, or the GPU (see :mod:`coda.registration.accel`)."""
    a = np.asarray(a)
    b = a if b is None else np.asarray(b)
    ma, na = a.shape
    mb, nb = b.shape
    mf = 1 << int(math.ceil(math.log2(ma + mb)))
    nf = 1 << int(math.ceil(math.log2(na + nb)))
    if np.iscomplexobj(a) or np.iscomplexobj(b):
        b = np.conj(b[::-1, ::-1])
        c = np.fft.ifft2(np.fft.fft2(b, s=(mf, nf)) * np.fft.fft2(a, s=(mf, nf)))
        return c[: ma + mb - 1, : na + nb - 1]
    b = b[::-1, ::-1]
    if accel.use_gpu() and mf * nf >= accel.MIN_GPU_FFT:  # small tiles (elastic step): CPU is faster
        return accel.xcorr_gpu(a, b, (mf, nf))[: ma + mb - 1, : na + nb - 1]
    c = sfft.irfft2(sfft.rfft2(b, s=(mf, nf), workers=-1) * sfft.rfft2(a, s=(mf, nf), workers=-1),
                    s=(mf, nf), workers=-1)
    return c[: ma + mb - 1, : na + nb - 1]


@lru_cache(maxsize=32)
def _mskcircle(sz: tuple, da: float) -> np.ndarray:
    cy, cx = (sz[0] - 1) / 2.0, (sz[1] - 1) / 2.0
    gy, gx = np.ogrid[0:sz[0], 0:sz[1]]
    D = np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2)
    out = (D <= (da - 1) / 2.0).astype(np.float64)
    out.flags.writeable = False  # shared by every call with this size
    return out


def mskcircle2_rect(sz, da=None) -> np.ndarray:
    """Circular mask of diameter ``da`` centred in an array of shape ``sz`` (read-only, cached)."""
    sz = tuple(int(v) for v in sz)
    return _mskcircle(sz, float(min(sz) if da is None else da))


def gcnt(im, mx, sz: int, th: float = 0.0, rsq: float = 0.0):
    """Sub-pixel centroid refinement by fitting a Gaussian (quadratic in log intensity).

    ``mx`` is N x 2 of integer (x, y) peak positions (0-based).  Returns ``(out, ids)``
    where ``out`` columns are x, y, peak, sigma, r-square and ``ids`` the surviving rows.
    Raises ``ValueError`` when no peak survives (callers wrap this in try/except).
    """
    im = np.asarray(im, np.float64)
    mx = np.asarray(mx, np.float64).reshape(-1, 2)
    nr, nc = im.shape
    # remove candidates near the image edge (MATLAB used 1-based coordinates)
    x1b, y1b = mx[:, 0] + 1, mx[:, 1] + 1
    keep = (y1b > 1.5 * sz / 2) & (y1b < nr - 1.5 * sz / 2) & (x1b > 1.5 * sz / 2) & (x1b < nc - 1.5 * sz / 2)
    mx = mx[keep]
    ids_all = np.nonzero(keep)[0]

    dimm = int(sz)
    ax = np.arange(dimm, dtype=np.float64) - (dimm + 1) / 2.0 + 1  # MATLAB: 1:dimm minus (dimm+1)/2
    x1 = np.tile(ax, (dimm, 1))
    y1 = x1.T
    kk = (dimm - 1) // 2
    AAt = np.column_stack([x1.ravel(order="F") ** 2 + y1.ravel(order="F") ** 2,
                           x1.ravel(order="F"), y1.ravel(order="F"), np.ones(dimm * dimm)])
    pts = []
    for i in range(mx.shape[0]):
        cx, cy = int(round(mx[i, 0])), int(round(mx[i, 1]))
        tmp = im[cy - kk: cy + kk + 1, cx - kk: cx + kk + 1] - th
        tmp = np.maximum(tmp, 1.0)
        intensity = tmp.ravel(order="F")
        cci = intensity > 1
        if cci.sum() < 4:
            continue
        intensity = np.log(intensity[cci])
        AA = AAt[cci]
        maa = AA.T @ AA
        bb = AA.T @ intensity
        try:
            c = np.linalg.solve(maa, bb)
            inthat = AA @ np.linalg.solve(maa, AA.T @ intensity)
        except np.linalg.LinAlgError:
            continue
        mint = intensity.mean()
        eint = ((inthat - mint) ** 2).sum()
        rint = ((intensity - mint) ** 2).sum()
        rsquare = eint / rint if rint > 0 else 0.0
        if rsquare > rsq and np.all(np.isfinite(c)) and c[0] < 0:
            xavg = -c[1] / c[0] / 2
            yavg = -c[2] / c[0] / 2
            peak = math.exp(c[3] - (xavg**2 + yavg**2) * c[0])
            sig = math.sqrt((-1 / c[0]) / 2)
            pts.append([mx[i, 0] + xavg, mx[i, 1] + yavg, peak, sig, rsquare, ids_all[i]])
    if not pts:
        raise ValueError("gcnt: no valid peak")
    pts = np.array(pts)
    return pts[:, :-1], pts[:, -1].astype(int)


def calculate_transform(im, imnxt, xy=None, p: dict | None = None) -> np.ndarray:
    """Estimate the (x, y) displacement between two frames by PIV-style cross-correlation.

    Returns ``[dx, dy]``.  Raises if the correlation peak cannot be refined, mirroring
    the MATLAB function whose callers wrap it in ``try ... catch``.
    """
    im = np.asarray(im, np.float64)
    imnxt = np.asarray(imnxt, np.float64)
    imly = min(im.shape[0], imnxt.shape[0])
    imlx = min(im.shape[1], imnxt.shape[1])
    if xy is None:
        xy = np.floor(np.array([(imly - 1) / 2.0, (imlx - 1) / 2.0])).astype(int)
    if p is None:
        rm = np.floor(np.array([imly - 1, imlx - 1]) / 2.0)
        rm = np.round(rm * 0.95).astype(int)
        p = {"rm": rm, "rs": rm.copy(), "tm": 3, "rg": max(imly, imlx)}
    rm, rs, rg = p["rm"], p["rs"], p["rg"]
    y0, x0 = int(xy[0]), int(xy[1])

    imptn = im[y0 - rm[0]: y0 + rm[0] + 1, x0 - rm[1]: x0 + rm[1] + 1]
    imgrid = imnxt[y0 - rs[0]: y0 + rs[0] + 1, x0 - rs[1]: x0 + rs[1] + 1]
    # intensity normalisation (MATLAB subtracts the column means and divides by the global std)
    s_ptn, s_grid = imptn.std(ddof=1), imgrid.std(ddof=1)
    if not (s_ptn > 0 and s_grid > 0):  # a uniform patch (e.g. a tile on blank background): no peak to find.
        # MATLAB divided by 0 and failed later in gcnt; the callers then use a displacement of 0
        raise ValueError("calculate_transform: uniform image, displacement not measurable")
    imptn = (imptn - imptn.mean(axis=0)) / s_ptn
    imgrid = (imgrid - imgrid.mean(axis=0)) / s_grid

    y1 = xcorrf2(imptn, imgrid)
    msk = mskcircle2_rect(y1.shape, rg)
    y1m = y1 * msk
    my, mxx = np.unravel_index(int(np.argmax(y1m)), y1m.shape)
    cnt, _ = gcnt(y1, np.array([[mxx, my]]), 3, 0, 0)
    yx = cnt[0, [1, 0]]
    res = yx - rs - rm
    return res[::-1].copy()
