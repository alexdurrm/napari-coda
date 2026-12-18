"""Global (rigid) registration of a pair of grey-scale images
(ports of reg_ims_com, group_of_reg, calculate_global_reg, register_global_im)."""
from __future__ import annotations

import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from ..imutils import (corr2, imadjust, imgaussfilt, imresize, imrotate, imtranslate, make_tform,
                       mode1d, warp_affine)
from . import accel
from .piv import bpassW, calculate_transform

log = logging.getLogger(__name__)


_THREADS = max(1, min(8, (os.cpu_count() or 2) // 2))


def radon(image, theta) -> np.ndarray:
    """Radon transform (projections x angles) with MATLAB / skimage angle convention.

    OpenCV-based re-implementation of ``skimage.transform.radon(image, theta, circle=False)``;
    about 8x faster, which matters because the registration calls it hundreds of times. The angles
    are computed in parallel threads, or on the GPU (see :mod:`coda.registration.accel`).
    """
    if accel.use_gpu():
        return accel.radon_gpu(image, theta)
    image = np.asarray(image, np.float64)
    diag = int(math.ceil(math.sqrt(2) * max(image.shape)))
    pad = []
    for s in image.shape:
        before = int(math.ceil((diag - s) / 2))
        pad.append((before, diag - s - before))
    padded = np.pad(image, pad, mode="constant")
    n = max(padded.shape)
    padded = np.pad(padded, [(0, n - padded.shape[0]), (0, n - padded.shape[1])])
    src = padded.astype(np.float32)
    center = ((n - 1) / 2.0, (n - 1) / 2.0)
    out = np.empty((n, len(theta)), dtype=np.float64)

    def project(i):
        M = cv2.getRotationMatrix2D(center, -float(theta[i]), 1.0)
        rot = cv2.warpAffine(src, M, (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[:, i] = rot.sum(axis=0)

    if _THREADS > 1 and len(theta) > 8:
        with ThreadPoolExecutor(_THREADS) as ex:
            list(ex.map(project, range(len(theta))))
    else:
        for i in range(len(theta)):
            project(i)
    return out


def _center_of_mass_index(bw: np.ndarray) -> np.ndarray:
    """Median-based centre (x, y) of a binary image, as in reg_ims_com."""
    cx = np.cumsum(bw.sum(axis=0))
    cy = np.cumsum(bw.sum(axis=1))
    ix = int(np.argmax(cx > cx[-1] / 2)) if cx[-1] > 0 else 0
    iy = int(np.argmax(cy > cy[-1] / 2)) if cy[-1] > 0 else 0
    return np.array([ix, iy], dtype=np.float64)


def reg_ims_com(amv0, arf, count: int, sz, rf: float, deg0: float = 0.0, xy0=(0.0, 0.0),
                r: int = 0, th=None, cache: dict | None = None):
    """Iteratively determine rotation + translation maximising the cross-correlation of two images.

    ``amv0`` moving image, ``arf`` reference image (both already downsampled by ``rf``).
    Returns ``(T, amv, rsft, xyt, RR)``: 3x3 transform (translation in full-resolution
    pixels), registered moving image, total rotation (deg), translation, correlation.
    ``T`` is ``None`` when the rotated moving image is empty. ``cache``: a dict kept between calls
    with the same reference ``arf`` (its sinogram and band-passed image are computed once).
    """
    amv0 = np.asarray(amv0)
    arf = np.asarray(arf)
    sz = np.asarray(sz, np.float64)
    xy0 = np.asarray(xy0, np.float64).ravel()
    mm = mode1d(amv0)
    if th is None:
        theta = np.arange(-90, 90.0 + 0.25, 0.5)
        thetaout = 2.0
    else:
        theta, thetaout = th
    brf = arf.astype(np.float32)

    xyt = np.zeros(2)
    rsft = np.zeros(count + 1)
    rsft[0] = deg0
    amvr = imrotate(amv0, float(rsft.sum()), crop=True)
    if amvr.sum() == 0:
        return None, amv0, float(rsft.sum()), xyt, 0.0

    cache = {} if cache is None else cache
    if r:
        amv2 = bpassW(amvr, 2, 50) > 0
        if "cmarf" not in cache:
            cache["cmarf"] = _center_of_mass_index(bpassW(arf, 2, 50) > 0)
        cmamv = _center_of_mass_index(amv2)
        cmarf = cache["cmarf"]
        xyt = (cmarf - cmamv) * rf
    xyt = xyt + xy0
    amv = imtranslate(amvr, xyt / rf)
    a = arf > 0
    RR0 = corr2(amv[a], arf[a])
    RR = RR0
    H, W = amv.shape[:2]
    key = ("R0", tuple(np.round(np.asarray(theta, np.float64), 6)))
    if count > 0 and key not in cache:  # the reference sinogram is the same for every starting angle
        cache[key] = bpassW(radon(arf, theta), 1, 3)
    R0 = cache.get(key)

    for kk in range(count):
        bmv = amv.astype(np.float32)
        Rn = bpassW(radon(amv, theta), 1, 3)
        try:
            rsf1 = calculate_transform(R0, Rn)
        except Exception:
            rsf1 = np.zeros(2)
        rsf = float(rsf1[0]) / thetaout

        bmvr = imrotate(bmv, rsf, crop=True)
        bmvr[bmvr == 0] = mm
        try:
            xy1 = calculate_transform(brf, bmvr)
        except Exception:
            xy1 = np.zeros(2)
        try:
            xy2 = calculate_transform(bmvr, brf)
        except Exception:
            xy2 = np.zeros(2)
        xy = (xy1 - xy2) / 2.0

        rsft0 = rsft.copy()
        xyt0 = xyt.copy()
        rsft[kk + 1] = rsf
        c, s = math.cos(math.radians(rsf)), math.sin(math.radians(rsf))
        if rsf > 0:
            xyt = np.array([[c, -s], [s, c]]) @ xyt
        else:
            xyt = np.array([[c, s], [-s, c]]) @ xyt
        xyt = xyt + xy * rf

        amv = imrotate(amv0, float(rsft.sum()), crop=True)
        amv = imtranslate(amv, xyt / rf)
        amv[amv == 0] = mm
        RR = corr2(amv[a], arf[a])
        if RR + 0.02 < RR0 and count > 2:
            rsft = rsft0
            xyt = xyt0
            amv = imrotate(amv0, float(rsft.sum()), crop=True)
            amv = imtranslate(amv, xyt / rf)
            amv[amv == 0] = mm
            RR = corr2(amv[a], arf[a])
            break

        x1 = round(W / 2)
        y1 = round(H / 2)
        x2 = x1 * c - y1 * s + xy[1] - x1
        y2 = x1 * s + y1 * c + xy[0] - y1
        rff = math.hypot(x2, y2)
        if rff < 0.75 or RR > 0.9:
            break

    rsft_total = float(rsft.sum())
    T = make_tform(rsft_total, xyt[0] + sz[0], xyt[1] + sz[1])
    return T, amv, rsft_total, xyt, RR


DEFAULT_ANGLES = [-2, 177, 87, 268, -1, 88, 269, 178] + list(range(-7, 8, 2)) + list(range(179, 184)) \
    + list(range(89, 94)) + [270, 271, 272]
ORIENTATIONS = (0, 90, 180, 270)


def search_angles(orientations=ORIENTATIONS) -> list[float]:
    """Starting angles tried by the global registration around the given section orientations.

    ``orientations``: how the sections can be turned relative to each other on the slides, in degrees
    (e.g. ``[0]`` when they are all mounted the same way up, ``[0, 180]`` if some are upside down).
    Each one keeps the angles of the default search that are within 10 degrees of it.
    """
    orientations = [float(o) % 360 for o in orientations]
    if not orientations:
        raise ValueError("give at least one orientation (e.g. [0])")
    out = []
    for a in DEFAULT_ANGLES:
        if any(min(abs(a % 360 - o), 360 - abs(a % 360 - o)) <= 10 for o in orientations) and a not in out:
            out.append(a)
    for o in orientations:  # an orientation away from 0/90/180/270: try it as is
        if not any(min(abs(a % 360 - o), 360 - abs(a % 360 - o)) <= 10 for a in out):
            out.append(o)
    return out


def group_of_reg(amv0, arf, iternum0: int, sz, rf: float, bb: float = 0.9, angles=None, force: bool = False):
    """Try a set of initial rotation angles and keep the one with the best tissue overlap.

    ``angles``: initial angles to try (degrees); default: a set around 0, 90, 180 and 270.
    ``force``: keep the best of ``angles`` whatever its score (angle imposed by the user).
    Returns ``(R, rs, xy, amv)``: overlap score, best initial angle, translation, image.
    """
    T = list(DEFAULT_ANGLES if angles is None else angles)
    R = -1.0 if force else 0.2
    rs = 0.0
    xy = np.zeros(2)
    aa = np.asarray(arf) == 0
    arf = np.asarray(arf, np.float64)
    amv0 = np.asarray(amv0, np.float64)
    std = amv0.std(ddof=1) or 1.0
    arf = (arf - arf.mean()) / std
    amv0 = (amv0 - amv0.mean()) / std
    arf = arf - arf.min()
    arf[aa] = 0
    # NOTE: the MATLAB code intends ``amv0(ab)=0`` here but assigns to an unused variable,
    # so the moving image keeps its (minimum-subtracted) background.  Reproduced as is.
    amv0 = amv0 - amv0.min()
    amv = amv0.copy()
    cache: dict = {}  # same reference for every angle
    for kp, deg in enumerate(T):
        try:
            _, amv1, rs1, xy1, RR = reg_ims_com(amv0, arf, iternum0, sz, rf, deg, np.zeros(2), 1, cache=cache)
            if RR != 0:
                ov = (arf > 0).astype(int) + (amv1 > 0).astype(int)
                RR = (ov == 2).sum() / max((ov > 0).sum(), 1)
        except Exception as e:
            log.debug(f"    rotation {deg} deg failed ({type(e).__name__}: {e}), score 0")
            RR = 0.0
        if RR > R:
            R, rs, xy, amv = RR, rs1, xy1, amv1
        if R > bb and kp + 1 > 16:
            break
    return R, rs, xy, amv


def calculate_global_reg(imrf, immv, rf: float, iternum: int, IHC: int = 0, flip: bool | None = None,
                         rotation: float | None = None, angles=None):
    """Global registration of a pair of grey-scale images.

    ``flip``: None = flip the moving image vertically if that matches better; True/False = force it.
    ``rotation``: starting angle (degrees, counter-clockwise) instead of searching a set of angles.
    ``angles``: the starting angles searched (default: :data:`DEFAULT_ANGLES`, see :func:`search_angles`).

    Returns ``(imout, T, cent, f, Rout)``: registered moving image, 3x3 transform, rotation
    centre (x, y), vertical-flip flag and overlap score.
    """
    bb = 0.8 if IHC == 1 else 0.9
    amv = imgaussfilt(imresize(immv, 1.0 / rf), 2)
    arf = imgaussfilt(imresize(imrf, 1.0 / rf), 2)
    sz = np.zeros(2)
    if IHC > 0:
        amv = imadjust(amv)
        arf = imadjust(arf)

    iternum0 = 2
    force = rotation is not None
    if force:
        angles = [rotation]
    f = 0
    if flip:
        amv, f = amv[::-1], 1
    R, rs, xy, _ = group_of_reg(amv, arf, iternum0, sz, rf, bb, angles, force)
    if R < 0.8 and flip is None:
        log.debug(f"  overlap {R:.3f} < 0.8, trying the vertically flipped image")
        amv2 = amv[::-1]
        R2, rs2, xy2, _ = group_of_reg(amv2, arf, iternum0, sz, rf, bb, angles, force)
        if R2 > R:
            rs, xy, f, amv = rs2, xy2, 1, amv2
    T, amvout, _, _, Rout = reg_ims_com(amv, arf, iternum - iternum0, sz, rf, rs, xy, 0)
    if T is None:
        T = make_tform(0.0)
    ov = (arf > 0).astype(int) + (amvout > 0).astype(int)
    Rout = (ov == 2).sum() / max((ov > 0).sum(), 1)

    H, W = immv.shape[:2]
    cent = np.array([(W - 1) / 2.0, (H - 1) / 2.0])
    immv = np.asarray(immv)
    if f == 1:
        immv = immv[::-1]
    imout = warp_affine(immv, T, cent, fill=0, order=0)
    return imout, T, cent, f, float(Rout)


def register_global_im(im, T, cent, f, fillval):
    """Apply a previously calculated global registration to an image."""
    im = np.asarray(im)
    if int(f) == 1:
        im = im[::-1]
    return warp_affine(im, T, cent, fill=fillval, order=0)
