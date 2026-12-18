"""Elastic (tile-wise translation) registration
(ports of reg_ims_ELS, calculate_elastic_registration, make_final_grids, invert_D)."""
from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import LinearNDInterpolator, RectBivariateSpline
from scipy.spatial import Delaunay

from ..imutils import corr2, imgaussfilt, imresize, imtranslate, mode1d
from .piv import calculate_transform

log = logging.getLogger(__name__)


def reg_ims_ELS(amv0, arf0, rf: float, v: bool = False):
    """Translation-only registration of a pair of tiles. Returns ``(X, Y, imout, RR)``."""
    arf = imresize(np.asarray(arf0, np.float64), 1.0 / rf)
    amv = imresize(np.asarray(amv0, np.float64), 1.0 / rf)
    try:
        xy1 = calculate_transform(arf, amv)
    except Exception:
        xy1 = np.zeros(2)
    try:
        xy2 = calculate_transform(amv, arf)
    except Exception:
        xy2 = np.zeros(2)
    xyt = (xy1 - xy2) / 2.0
    X = -(xyt[0] * rf)
    Y = -(xyt[1] * rf)
    imout = RR = None
    if v:
        imout = imtranslate(np.asarray(amv0, np.float64), [-X, -Y])
        m = (imout > 0) & (np.asarray(arf0) > 0)
        RR = corr2(imout[m], np.asarray(arf0)[m]) if m.any() else 0.0
    return float(X), float(Y), imout, RR


def calculate_elastic_registration(imrfR, immvR, TArf, TAmv, sz: int, bf: int, di: int,
                                   cutoff: float = 0.15, rng: np.random.Generator | None = None,
                                   tiles: list | None = None):
    """Grid of local translations between two globally registered images -> displacement field.

    Returns ``(D, xgg, ygg, xk, yk)``. If ``tiles`` is a list, the tiles that had enough tissue to be
    registered are appended to it as ``(x, y, dx, dy)``: tile centre and measured (pull) translation,
    in pixels of the globally registered image. ``D`` is H x W x 2 (x then y displacement, in
    full-resolution pixels) but is stored at 1/5 resolution when the image is larger
    than 2000 px, exactly as the MATLAB code does.
    """
    rng = np.random.default_rng() if rng is None else rng
    cc = 10
    immvR = np.asarray(immvR)
    szim = np.array(immvR.shape[:2])
    m = (sz - 1) // 2 + 1
    r = m - 1

    immvR = imgaussfilt(np.pad(immvR.astype(np.float64), bf, constant_values=mode1d(immvR)), 3)
    imrfR = imgaussfilt(np.pad(np.asarray(imrfR).astype(np.float64), bf, constant_values=mode1d(imrfR)), 3)
    TAmv = np.pad(np.asarray(TAmv).astype(bool), bf)
    TArf = np.pad(np.asarray(TArf).astype(bool), bf)

    n1 = int(rng.integers(1, max(int(round(di / 2)), 1) + 1)) + bf + m - 1
    n2 = int(rng.integers(1, max(int(round(di / 2)), 1) + 1)) + bf + m - 1
    xs = np.arange(n1, immvR.shape[1] - m - bf, di)
    ys = np.arange(n2, immvR.shape[0] - m - bf, di)
    if xs.size == 0 or ys.size == 0:
        szimout = np.round(szim / 5).astype(int) if szim.max() > 2000 else szim
        return np.zeros((szimout[0], szimout[1], 2)), None, None, None, None
    X, Y = np.meshgrid(xs, ys)
    x = X.ravel()
    y = Y.ravel()

    # fraction of tissue in each registration ROI
    checkS = np.zeros(x.size)
    for i in range(x.size):
        wm = TAmv[y[i] - r: y[i] + r + 1, x[i] - r: x[i] + r + 1]
        mvS = wm[cc:-cc, cc:-cc].sum()
        rfS = TArf[y[i] - r: y[i] + r + 1, x[i] - r: x[i] + r + 1].sum()
        checkS[i] = min(mvS, rfS)
    checkS = checkS / float(sz * sz)

    yg = np.round((y - y.min()) / di).astype(int)
    xg = np.round((x - x.min()) / di).astype(int)
    xgg0 = np.full((ys.size, xs.size), -5000.0)
    ygg0 = np.full((ys.size, xs.size), -5000.0)

    for kk in np.nonzero(checkS > cutoff)[0]:
        sl = (slice(y[kk] - r, y[kk] + r + 1), slice(x[kk] - r, x[kk] + r + 1))
        Xd, Yd, _, _ = reg_ims_ELS(immvR[sl], imrfR[sl], 2, False)
        xgg0[yg[kk], xg[kk]] = Xd
        ygg0[yg[kk], xg[kk]] = Yd
        if tiles is not None:
            tiles.append((float(x[kk] - bf), float(y[kk] - bf), Xd, Yd))

    x = x.astype(np.float64)
    y = y.astype(np.float64)
    bff = float(bf)
    if szim.max() > 2000:
        szimout = np.round(szim / 5).astype(int)
        x, y, bff = x / 5, y / 5, bff / 5
    else:
        szimout = szim
    return make_final_grids(xgg0, ygg0, bff, x, y, szimout)


# ---------------------------------------------------------------------------
_K8 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.float64)


def _get_nn_grids(g: np.ndarray) -> np.ndarray:
    out = []
    for i in range(3):
        for j in range(3):
            if i == 1 and j == 1:
                continue
            k = np.zeros((3, 3))
            k[i, j] = 1
            out.append(ndi.correlate(g, k, mode="constant", cval=0.0))
    return np.stack(out, axis=2)


def _fill_vals(xgg, ygg, cc, xystd: bool = False):
    denom = ndi.correlate((~cc).astype(np.float64), _K8, mode="constant", cval=0.0)
    sxgg = sygg = None
    if xystd:
        gridX = _get_nn_grids(xgg)
        gridY = _get_nn_grids(ygg)
        gridD = _get_nn_grids((~cc).astype(np.float64))
        gridX = (gridX - xgg[..., None]) ** 2 * gridD
        gridY = (gridY - ygg[..., None]) ** 2 * gridD
        with np.errstate(divide="ignore", invalid="ignore"):
            sxgg = np.sqrt(gridX.sum(axis=2) / denom)
            sygg = np.sqrt(gridY.sum(axis=2) / denom)
        sxgg[cc] = 0
        sygg[cc] = 0
        sxgg = np.nan_to_num(sxgg)
        sygg = np.nan_to_num(sygg)
    denom = denom.copy()
    denom[denom == 0] = 1
    dxgg = ndi.correlate(xgg, _K8, mode="constant", cval=0.0) / denom
    dygg = ndi.correlate(ygg, _K8, mode="constant", cval=0.0) / denom
    xo = xgg.copy()
    yo = ygg.copy()
    xo[cc] = dxgg[cc]
    yo[cc] = dygg[cc]
    return xo, yo, dxgg, dygg, denom, sxgg, sygg


def make_final_grids(xgg0, ygg0, bf: float, x, y, szim):
    """Clean, fill and smooth the grid of tile displacements, then interpolate to a dense field."""
    xgg = np.asarray(xgg0, np.float64).copy()
    ygg = np.asarray(ygg0, np.float64).copy()
    szim = np.asarray(szim).astype(int)

    mxy = 75  # no translation larger than this
    cmxy = (xgg > mxy) | (ygg > mxy)
    xgg[cmxy] = -5000
    cempty = xgg == -5000
    xgg[cempty] = 0
    ygg[cempty] = 0

    # replace non-continuous values with the mean of their neighbours
    _, _, dxgg, dygg, _, sxgg, sygg = _fill_vals(xgg, ygg, cempty, True)
    with np.errstate(divide="ignore", invalid="ignore"):
        m1 = np.abs((xgg - dxgg) / dxgg)
        m2 = np.abs((ygg - dygg) / dygg)
    m1[~np.isfinite(m1)] = 0
    m2[~np.isfinite(m2)] = 0
    dds = (sxgg > 50) | (sygg > 50)
    ddm = (m1 > 5) | (m2 > 5)
    ddp = (np.abs(xgg) > 80) | (np.abs(ygg) > 80)
    dd = (dds | ddm | ddp) & ~cempty
    xgg[dd] = dxgg[dd]
    ygg[dd] = dygg[dd]

    # fill in values outside the tissue with the mean of their neighbours
    cc = cempty.copy()
    count = 1
    while cc.sum() > 0 and count < 500:
        _, _, dxgg, dygg, denom, _, _ = _fill_vals(xgg, ygg, cc)
        cfill = (denom > 2) & cc
        xgg[cfill] = dxgg[cfill]
        ygg[cfill] = dygg[cfill]
        cc &= ~cfill
        count += 1
    log.debug(f"    filled the displacement outside the tissue in {count} iterations (max 500)")
    xgg = imgaussfilt(xgg, 1)
    ygg = imgaussfilt(ygg, 1)

    # buffer the outline of the displacement map to avoid discontinuities
    xgg = np.pad(xgg, 1, mode="edge")
    ygg = np.pad(ygg, 1, mode="edge")
    xk = np.concatenate([[0.0], np.unique(x) - bf, [szim[1] - 1.0]])
    yk = np.concatenate([[0.0], np.unique(y) - bf, [szim[0] - 1.0]])
    xk, xi = np.unique(xk, return_index=True)
    yk, yi = np.unique(yk, return_index=True)
    xgg = xgg[np.ix_(yi, xi)]
    ygg = ygg[np.ix_(yi, xi)]

    kx = min(3, xk.size - 1)
    ky = min(3, yk.size - 1)
    xq = np.arange(szim[1], dtype=np.float64)
    yq = np.arange(szim[0], dtype=np.float64)
    xgq = RectBivariateSpline(yk, xk, xgg, kx=kx, ky=ky, s=0)(yq, xq)
    ygq = RectBivariateSpline(yk, xk, ygg, kx=kx, ky=ky, s=0)(yq, xq)
    D = np.stack([xgq, ygq], axis=2)
    return D, xgg, ygg, xk, yk


def single_blas_thread():
    """Context in which BLAS/LAPACK run on one thread.

    SciPy solves one tiny 2 x 2 system per triangle of a Delaunay triangulation (the barycentric
    transforms used by ``find_simplex`` and ``LinearNDInterpolator``); with a multi-threaded OpenBLAS each
    of those millions of calls pays the cost of waking its threads: 80 s instead of 3 s for one section.
    The results are the same.
    """
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:  # pragma: no cover - threadpoolctl is a dependency
        from contextlib import nullcontext

        log.debug("threadpoolctl not installed: BLAS threads not limited (slow Delaunay interpolation)")
        return nullcontext()
    return threadpool_limits(limits=1, user_api="blas")


def invert_D(D, skk2: int = 5) -> np.ndarray:
    """Invert a pull displacement field so it can be applied to point coordinates."""
    with single_blas_thread():
        return _invert_D(D, skk2)


def _invert_D(D, skk2: int = 5) -> np.ndarray:
    D = np.asarray(D, np.float64)
    skk = 5
    H, W = D.shape[:2]
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    xnew = (xx + D[..., 0]).ravel()[::skk]
    ynew = (yy + D[..., 1]).ravel()[::skk]
    D1 = D[..., 0].ravel()[::skk]
    D2 = D[..., 1].ravel()[::skk]
    pts = np.column_stack([xnew, ynew])
    tri = Delaunay(pts)
    F1 = LinearNDInterpolator(tri, D1)
    F2 = LinearNDInterpolator(tri, D2)
    xq, yq = np.meshgrid(np.arange(0, W, skk2, dtype=np.float64), np.arange(0, H, skk2, dtype=np.float64))
    D1q = -F1(xq, yq)
    D2q = -F2(xq, yq)
    D1q = np.nan_to_num(D1q)
    D2q = np.nan_to_num(D2q)
    Dnew = np.zeros_like(D)
    Dnew[..., 0] = imresize(D1q, size=(H, W))
    Dnew[..., 1] = imresize(D2q, size=(H, W))
    Dnew[np.isnan(Dnew)] = 0
    return Dnew
