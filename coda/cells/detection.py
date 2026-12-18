"""Nuclear detection (ports of cell_detection and the compiled pkfndW.p).

``pkfndW.p`` was distributed only as compiled MATLAB code.  It is Pei-Hsun Wu's variant of the
Crocker & Grier / Dufresne ``pkfnd`` peak finder; the open ``pkfnd.m`` algorithm is
re-implemented here: threshold, 8-neighbour local maxima, edge removal, then suppression of
peaks closer than ``sz`` (keeping the brightest).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from ..imutils import imgaussfilt, mode1d, run_bands
from ..io import ensure_dir, imread, list_images, load_mat, save_mat
from ..log import Progress

log = logging.getLogger(__name__)


def _peak_candidates(im, th: float) -> tuple[np.ndarray, np.ndarray]:
    """``np.nonzero`` (row-major) of the pixels brighter than ``th`` that are the maximum of their 3x3
    neighbourhood, outside the first and last rows and columns. In bands of rows on several threads."""
    nr, nc = im.shape
    low = -np.inf if np.issubdtype(im.dtype, np.floating) else np.iinfo(im.dtype).min  # below any pixel

    def band(r0, r1):
        lo, hi = max(r0 - 1, 0), min(r1 + 1, nr)
        sub = im[lo:hi]
        mf = ndi.maximum_filter(sub, size=3, mode="constant", cval=low)
        r, c = np.nonzero(((sub > th) & (sub >= mf))[r0 - lo: r0 - lo + (r1 - r0)])
        return r + r0, c

    parts = run_bands(band, nr)
    r = np.concatenate([p[0] for p in parts])
    c = np.concatenate([p[1] for p in parts])
    inner = (r > 0) & (r < nr - 1) & (c > 0) & (c < nc - 1)
    return r[inner], c[inner]


def pkfnd(im, th: float, sz: int | None = None) -> np.ndarray:
    """Find local-maximum peaks brighter than ``th`` separated by at least ~``sz`` pixels.

    Returns an N x 2 array of integer (x, y) coordinates (0-based), brightest-first order
    is not guaranteed (same as MATLAB: sorted by linear index). ``im`` may be float or uint8 (same
    peaks for the same values; uint8 is lighter on whole sections).
    """
    im = np.asarray(im)
    if im.dtype not in (np.uint8, np.float64):
        im = im.astype(np.float64)
    nr, nc = im.shape
    r, c = _peak_candidates(im, th)
    if r.size == 0:
        return np.zeros((0, 2), dtype=int)
    if sz is not None:
        keep = (r >= sz) & (r < nr - sz) & (c >= sz) & (c < nc - sz)
        r, c = r[keep], c[keep]
    if r.size > 1 and sz is not None:
        # keep only the brightest peak within each sz-neighbourhood
        half = sz // 2
        tmp = np.zeros_like(im)
        tmp[r, c] = im[r, c]
        order = np.lexsort((r, c))  # MATLAB's find() order: column-major
        for i in order:
            ri, ci = r[i], c[i]
            r0, r1 = ri - half, ri + half + 2
            c0, c1 = ci - half, ci + half + 2
            roi = tmp[r0:r1, c0:c1]
            if roi.size == 0:
                continue
            k = int(np.argmax(roi.T))  # column-major first maximum like MATLAB max()
            rj, cj = k % roi.shape[0], k // roi.shape[0]
            mv = roi[rj, cj]
            tmp[r0:r1, c0:c1] = 0
            tmp[r0 + rj, c0 + cj] = mv
        # what remains is a subset of the peaks (a maximum is always one of them): no need to scan the image
        alive = tmp[r, c] > 0
        r, c = r[alive], c[alive]
    return np.column_stack([c, r]).astype(int)


def cell_detection(pth, pthparams) -> None:
    """Detect nuclei on the hematoxylin-channel images in ``pth`` with the optimised ``mb``/``sz``.

    Writes ``pth/cell_coords/<image>.mat`` with ``xy`` (N x 2, 0-based), ``mb`` and ``sz``.
    """
    pth = Path(pth)
    pthparams = Path(pthparams)
    outpth = ensure_dir(pth / "cell_coords")
    imlist = list_images(pth, ("tif", "jpg"))
    params = load_mat(pthparams / "optimized_params.mat")
    mb, sz = float(params["mb"]), int(params["sz"])
    if not imlist:
        log.warning(f"no hematoxylin images in {pth}")
        return
    log.info(f"nuclear detection with minimum brightness {mb:g}, size {sz} -> {outpth}")
    prog = Progress(log, len(imlist), "detecting nuclei")
    for f in imlist:
        prog.start(f.name)
        outfile = outpth / f"{f.stem}.mat"
        if outfile.exists():
            prog.skip()
            continue
        imH = imread(f)
        if imH.ndim == 3:
            imH = imH[..., 0]
        imH = np.ascontiguousarray(imH)
        if imH.dtype == np.uint8:
            counts = sum(run_bands(lambda r0, r1: np.bincount(imH[r0:r1].ravel(), minlength=256), imH.shape[0]))
            counts[0] = 0
            if counts.any():  # zeros (outside the scanned area) -> the most frequent value, like mode(nz)
                imH[imH == 0] = int(np.argmax(counts))
            np.subtract(255, imH, out=imH)
        else:
            imH = imH.copy()
            nz = imH[imH != 0]
            if nz.size:
                imH[imH == 0] = mode1d(nz)
            imH = 255 - imH
        imB = imgaussfilt(imH, 1)
        xy = pkfnd(imB, mb, sz)
        save_mat(outfile, xy=xy, mb=mb, sz=sz)
        if len(xy) == 0:
            log.warning(f"  no nuclei found in {f.name}")
        prog.done(f"{len(xy)} nuclei")
    prog.finish()
