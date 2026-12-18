"""Colour deconvolution (ports of colordeconv_log10 and deconvolve_histological_images).

The compiled MATLAB helper ``im2mat.p`` only reshaped an N x 1 x 3 array to N x 3.
"""
from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..imutils import to_uint8
from ..io import ensure_dir, imread, imwrite, list_images
from ..log import Progress

log = logging.getLogger(__name__)

CVS_HE = np.array([[0.644, 0.717, 0.267], [0.093, 0.954, 0.283], [0.636, 0.001, 0.771]])
CVS_IHC = np.array([[0.65, 0.70, 0.29], [0.27, 0.57, 0.78], [0.71, 0.42, 0.56]])


def colordeconv_log10(sampleRGB, assignedOD):
    """Deconvolve an RGB image into three stain channels.

    ``assignedOD`` is a 3x3 matrix whose rows are the RGB absorbance of each stain.
    Returns ``(chgi, imH, imE, imbg, imboth)``: list of the three optical-density maps and the
    stain channels converted back to uint8 intensity images.
    """
    assignedOD = np.asarray(assignedOD, np.float64)
    im = np.asarray(sampleRGB)
    if im.ndim == 2:
        im = np.repeat(im[..., None], 3, axis=2)
    im = im[..., :3].astype(np.int64)
    colormix = im[..., 0] + 256 * im[..., 1] + 65536 * im[..., 2]
    uniquecolors, u3 = np.unique(colormix, return_inverse=True)
    uR = uniquecolors % 256
    uG = (uniquecolors // 256) % 256
    uB = (uniquecolors // 65536) % 256
    OD = -np.log10((np.column_stack([uR, uG, uB]).astype(np.float64) + 1) / 256.0)  # N x 3

    M = np.column_stack([assignedOD[i] / np.linalg.norm(assignedOD[i]) for i in range(3)])
    Dm = np.linalg.inv(M)
    HEB = (Dm @ OD.T).T  # N x 3
    shape = colormix.shape
    H = HEB[u3, 0].reshape(shape)
    E = HEB[u3, 1].reshape(shape)
    bg = HEB[u3, 2].reshape(shape)
    chgi = [H, E, bg]
    imH = to_uint8(10.0 ** (-H) * 256 - 1)
    imE = to_uint8(10.0 ** (-E) * 256 - 1)
    imbg = to_uint8(10.0 ** (-bg) * 256 - 1)
    imboth = to_uint8(10.0 ** (-H - E - bg) * 256 - 1)
    return chgi, imH, imE, imbg, imboth


@lru_cache(maxsize=4)
def _stain_luts(assignedOD: tuple) -> tuple[np.ndarray, np.ndarray]:
    """uint8 H and E intensity of each of the 2**24 RGB colours (index ``R + 256 G + 65536 B``), computed
    exactly as :func:`colordeconv_log10` does for the colours of an image."""
    t0 = time.time()
    _, imH, imE, _, _ = colordeconv_log10(_all_colours(), np.asarray(assignedOD))
    log.debug(f"colour lookup tables made in {time.time() - t0:.1f} s")
    return imH.ravel(), imE.ravel()


def _all_colours() -> np.ndarray:
    """A 4096 x 4096 RGB image holding every colour once, pixel k = colour ``R + 256 G + 65536 B`` = k."""
    k = np.arange(2**24, dtype=np.uint32)
    im = np.empty((2**24, 3), np.uint8)
    im[:, 0] = k & 255
    im[:, 1] = (k >> 8) & 255
    im[:, 2] = k >> 16
    return im.reshape(4096, 4096, 3)


def stain_channels(im, assignedOD, rows: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """``(imH, imE)`` of :func:`colordeconv_log10`, identical, but by colour lookup: fast on large images.

    The two tables (2 x 16 MB, made once per stain matrix in about 10 s) give the result of every
    possible colour; the image is processed in bands of ``rows`` rows on several threads.
    """
    lutH, lutE = _stain_luts(tuple(map(tuple, np.asarray(assignedOD, np.float64))))
    im = np.asarray(im)
    if im.ndim == 2:
        im = np.repeat(im[..., None], 3, axis=2)
    if im.dtype != np.uint8:
        _, imH, imE, _, _ = colordeconv_log10(im, assignedOD)  # rare: keep the general path
        return imH, imE
    H, W = im.shape[:2]
    imH = np.empty((H, W), np.uint8)
    imE = np.empty((H, W), np.uint8)

    def band(r0):
        b = im[r0: r0 + rows]
        code = b[..., 0].astype(np.uint32)
        code |= b[..., 1].astype(np.uint32) << 8
        code |= b[..., 2].astype(np.uint32) << 16
        np.take(lutH, code, out=imH[r0: r0 + rows])
        np.take(lutE, code, out=imE[r0: r0 + rows])

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        list(pool.map(band, range(0, H, rows)))
    return imH, imE


def deconvolve_histological_images(pth, stain_type: int = 1) -> None:
    """Deconvolve every tif/jpg in ``pth`` into ``pth/Hchannel`` and ``pth/Echannel`` images.

    ``stain_type`` 1 = H&E (default), 2 = IHC (DAB).
    """
    pth = Path(pth)
    outpthH = ensure_dir(pth / "Hchannel")
    outpthE = ensure_dir(pth / "Echannel")
    imlist = list_images(pth, ("tif", "jpg"))
    CVS = CVS_HE if stain_type == 1 else CVS_IHC
    if not imlist:
        log.warning(f"no tif/jpg images to deconvolve in {pth}")
        return
    log.info(f"colour deconvolution ({'H&E' if stain_type == 1 else 'IHC'}) -> {outpthH}, {outpthE}")
    prog = Progress(log, len(imlist), "deconvolving")
    for f in imlist:
        prog.start(f.name)
        if (outpthH / f.name).exists():
            prog.skip()
            continue
        im0 = imread(f)
        imH, imE = stain_channels(im0, CVS)
        del im0
        imwrite(outpthH / f.name, imH)
        imwrite(outpthE / f.name, imE)
        prog.done()
    prog.finish()
