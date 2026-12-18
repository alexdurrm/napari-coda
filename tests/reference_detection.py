"""Frozen copy of the original nuclear detection (before the speed-up), for equivalence tests.
Do not optimise."""
import numpy as np
from scipy import ndimage as ndi


def imgaussfilt(im, sigma: float) -> np.ndarray:
    im = np.asarray(im)
    dtype = im.dtype
    x = im.astype(np.float64)
    if x.ndim == 3:
        out = np.empty_like(x)
        for c in range(x.shape[2]):
            out[..., c] = ndi.gaussian_filter(x[..., c], sigma, truncate=2.0, mode="nearest")
    else:
        out = ndi.gaussian_filter(x, sigma, truncate=2.0, mode="nearest")
    if np.issubdtype(dtype, np.integer):
        return np.clip(np.round(out), np.iinfo(dtype).min, np.iinfo(dtype).max).astype(dtype)
    return out


def mode1d(values) -> float:
    v = np.asarray(values).ravel()
    if np.issubdtype(v.dtype, np.floating):
        v = v[~np.isnan(v)]
    if v.size == 0:
        return float("nan")
    if v.dtype == np.uint8:
        return int(np.argmax(np.bincount(v, minlength=256)))
    vals, counts = np.unique(v, return_counts=True)
    return vals[np.argmax(counts)]


def pkfnd(im, th: float, sz=None) -> np.ndarray:
    im = np.asarray(im, np.float64)
    nr, nc = im.shape
    mf = ndi.maximum_filter(im, size=3, mode="constant", cval=-np.inf)
    peaks = (im > th) & (im >= mf)
    peaks[0, :] = peaks[-1, :] = False
    peaks[:, 0] = peaks[:, -1] = False
    r, c = np.nonzero(peaks)
    if r.size == 0:
        return np.zeros((0, 2), dtype=int)
    if sz is not None:
        keep = (r >= sz) & (r < nr - sz) & (c >= sz) & (c < nc - sz)
        r, c = r[keep], c[keep]
    if r.size > 1 and sz is not None:
        half = sz // 2
        tmp = np.zeros_like(im)
        tmp[r, c] = im[r, c]
        order = np.lexsort((r, c))
        for i in order:
            ri, ci = r[i], c[i]
            r0, r1 = ri - half, ri + half + 2
            c0, c1 = ci - half, ci + half + 2
            roi = tmp[r0:r1, c0:c1]
            if roi.size == 0:
                continue
            k = int(np.argmax(roi.T))
            rj, cj = k % roi.shape[0], k // roi.shape[0]
            mv = roi[rj, cj]
            tmp[r0:r1, c0:c1] = 0
            tmp[r0 + rj, c0 + cj] = mv
        r, c = np.nonzero(tmp > 0)
    return np.column_stack([c, r]).astype(int)


def detect(imH, mb, sz) -> np.ndarray:
    """What cell_detection did to one haematoxylin image."""
    if imH.ndim == 3:
        imH = imH[..., 0]
    imH = imH.copy()
    nz = imH[imH != 0]
    if nz.size:
        imH[imH == 0] = mode1d(nz)
    imH = 255 - imH
    imB = imgaussfilt(imH, 1)
    return pkfnd(imB.astype(np.float64), mb, sz)
