"""Training-tile construction (ports of random_augmentation, combine_tiles_density_shuffle,
build_model_tiles).

Same algorithm and random draws as the MATLAB port (with a seed, the tiles are identical to those of
the original implementation, kept in ``tests/reference_tiles.py``), made fast:

* the annotation tiles are read once and kept in memory (as uint8);
* the large tile is uint8 (not float64), and its occupancy map at 1/5 scale, the fraction filled and the
  pixel count of each class are updated around each pasted annotation instead of recomputed on the
  whole 10000 x 10000 tile;
* "where is there room" uses OpenCV (dilation and exact Euclidean distance transform) instead of a
  51 x 51 correlation and scipy's distance transform; scipy is still used when several places are
  equally far (ties), so the random choice among them is the same;
* tiles are written by background threads;
"""
from __future__ import annotations

import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ..imutils import bwdist, disk, imdilate, imgaussfilt, imresize, imrotate
from ..io import ensure_dir, imread, imwrite, list_files
from ..log import check_cancel, format_duration

log = logging.getLogger(__name__)

ANGLES = np.arange(0, 360, 5)
SCALES = np.concatenate([np.arange(0.6, 0.951, 0.01), np.arange(1.1, 1.401, 0.01)])
HUES = np.concatenate([np.arange(0.88, 0.981, 0.01), np.arange(1.02, 1.121, 0.01)])
CACHE_BYTES = 4 << 30  # annotation tiles kept in memory, at most


def _draw(rng, rot: bool, sc: bool, hue: bool, blr: bool) -> dict:
    """The random draws of :func:`random_augmentation`, in its order."""
    p = {}
    if rot:
        p["ang"] = float(ANGLES[rng.integers(len(ANGLES))])
    if sc:
        p["scale"] = float(SCALES[rng.integers(len(SCALES))])
    if hue:
        p["hue"] = tuple(float(HUES[rng.integers(len(HUES))]) for _ in range(3))  # red, blue, green
    if blr:
        bll = np.ones(50)
        bll[:4] = [1.05, 1.1, 1.15, 1.2]
        p["blur"] = float(bll[rng.integers(len(bll))])
    return p


_LITTLE = sys.byteorder == "little"


def _pack(imh: np.ndarray, imlabel: np.ndarray) -> np.ndarray:
    """R, G, B and label (uint8) in one uint32 image: nearest-neighbour warps move them together."""
    if _LITTLE:
        return np.concatenate([imh, imlabel[..., None]], axis=2).view(np.uint32)[..., 0]
    return (imh[..., 0].astype(np.uint32) | imh[..., 1].astype(np.uint32) << 8
            | imh[..., 2].astype(np.uint32) << 16 | imlabel.astype(np.uint32) << 24)


def _unpack(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if _LITTLE:
        b = np.ascontiguousarray(p).view(np.uint8).reshape(p.shape + (4,))
        return np.ascontiguousarray(b[..., :3]), np.ascontiguousarray(b[..., 3])
    imh = np.stack([(p & 255), (p >> 8 & 255), (p >> 16 & 255)], axis=2).astype(np.uint8)
    return imh, (p >> 24).astype(np.uint8)


def _augment(imh0, imlabel0, rot, sc, hue, blr, rsz, rng, as_float: bool = True):
    """:func:`random_augmentation`. With ``as_float=False``, uint8 inputs without colour change or blur
    stay uint8 (the same values as the float arrays of the original code)."""
    imh = np.asarray(imh0)
    imlabel = np.asarray(imlabel0)
    szz = imh.shape[0]
    p = _draw(rng, rot, sc, hue, blr)
    packed = (imh.dtype == np.uint8 and imlabel.dtype == np.uint8 and imh.ndim == 3 and imh.shape[2] == 3
              and imlabel.shape == imh.shape[:2])
    if packed:  # one nearest-neighbour rotation / resize for the 3 colours and the label
        pk = _pack(imh, imlabel)
        if "ang" in p:
            pk = imrotate(pk, p["ang"])
        if "scale" in p:
            h, w = pk.shape
            oh, ow = int(np.ceil(h * p["scale"])), int(np.ceil(w * p["scale"]))
            pk = cv2.resize(pk.view(np.int32), (ow, oh), interpolation=cv2.INTER_NEAREST).view(np.uint32)
        imh, imlabel = _unpack(pk)
    else:
        imh = imh.astype(np.float64)  # (a copy: the input is never modified)
        imlabel = imlabel.astype(np.float64)
        if "ang" in p:
            imh = imrotate(imh, p["ang"])
            imlabel = imrotate(imlabel, p["ang"])
        if "scale" in p:
            imh = imresize(imh, p["scale"], method="nearest")
            imlabel = imresize(imlabel, p["scale"], method="nearest")
    blur = p.get("blur", 1) != 1
    if not as_float and not blur and not rsz and imh.dtype == np.uint8 and "hue" in p:
        # colour change of uint8 values through lookup tables computed with the same float64 formula: the
        # caller clips and truncates to uint8 anyway, so the pixels are identical (3 tables of 256 values
        # instead of float arithmetic on the whole tile)
        v = np.arange(256, dtype=np.float64)
        rd, bl, gr = p["hue"]
        imh = imh.copy()
        for c, f in ((0, rd), (2, bl), (1, gr)):
            lut = np.clip(255 - (255 - v) * f, 0, 255).astype(np.uint8)
            imh[..., c] = lut[imh[..., c]]
        return imh * (imlabel != 0)[..., None], imlabel
    if as_float or "hue" in p or blur:
        imh = imh.astype(np.float64)
        imlabel = imlabel.astype(np.float64)
    if "hue" in p:
        rd, bl, gr = p["hue"]
        imh[..., 0] = 255 - (255 - imh[..., 0]) * rd
        imh[..., 2] = 255 - (255 - imh[..., 2]) * bl
        imh[..., 1] = 255 - (255 - imh[..., 1]) * gr
    if p.get("blur", 1) != 1:
        imh = imgaussfilt(imh, p["blur"])

    if rsz:
        szh = imh.shape[0]
        if szh > szz:
            cent = int(round(szh / 2))
            sz1 = (szz - 1) // 2
            sz2 = szz - 1 - sz1
            imh = imh[cent - sz1: cent + sz2 + 1, cent - sz1: cent + sz2 + 1]
            imlabel = imlabel[cent - sz1: cent + sz2 + 1, cent - sz1: cent + sz2 + 1]
        if szh < szz:
            tt = szz - szh
            imh = np.pad(imh, [(0, tt), (0, tt), (0, 0)])
            imlabel = np.pad(imlabel, [(0, tt), (0, tt)])

    imh = imh * (imlabel != 0)[..., None]
    return imh, imlabel


def random_augmentation(imh0, imlabel0=None, rot: bool = True, sc: bool = True, hue: bool = True,
                        blr: bool = False, rsz: bool = False, rng: np.random.Generator | None = None):
    """Random rotation / scaling / colour / blur augmentation of an H&E tile and its label mask.

    Returns float arrays ``(imh, imlabel)``; non-annotated pixels of ``imh`` are set to 0. Rotation and
    scaling are nearest-neighbour: uint8 inputs are warped as one packed image (faster, same values).
    """
    rng = np.random.default_rng() if rng is None else rng
    return _augment(imh0, imh0 if imlabel0 is None else imlabel0, rot, sc, hue, blr, rsz, rng)


def _edit_annotation_tiles(im, TA, doaug: bool, type_: int, ct, sT: int, kpall: int, rng):
    if doaug:
        im, TA = _augment(im, TA, True, True, True, True, False, rng, as_float=False)
    else:
        im, TA = _augment(im, TA, True, True, False, False, False, rng, as_float=False)
    if kpall == 0:
        kp = ct <= ct[type_ - 1] * 1.05
    else:
        kp = np.ones(len(ct), dtype=bool)
    lookup = np.concatenate([[False], kp])
    if TA.dtype == np.uint8:  # (lookup table of 256 values: no clipping pass over the image)
        tmp = np.concatenate([lookup, np.repeat(lookup[-1], 256 - len(lookup))])[TA]
    else:
        tmp = lookup[np.clip(np.round(TA).astype(int), 0, len(lookup) - 1)]
    dil = int(rng.integers(1, 16)) + 15
    tmp = imdilate(tmp, disk(dil))
    TA = TA * tmp  # uint8 stays uint8 (same values as the float arithmetic)
    im = im * tmp[..., None]
    if TA.dtype == np.uint8:
        kpout = np.flatnonzero(np.bincount(TA.ravel(), minlength=256))  # = np.unique(TA), faster
    else:
        kpout = np.unique(TA).astype(int)
    kpout = kpout[kpout != 0]
    p1 = min(sT, TA.shape[0])
    p2 = min(sT, TA.shape[1])
    im = im[:p1, :p2]
    TA = TA[:p1, :p2]
    if im.dtype != np.uint8:
        im = np.clip(im, 0, 255).astype(np.uint8)
    if TA.dtype != np.uint8:
        TA = np.clip(TA, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(im), np.ascontiguousarray(TA), kpout


class TileCache:
    """Annotation tiles (H&E uint8 RGB, label uint8) read once, kept up to ``max_bytes``."""

    def __init__(self, max_bytes: int = CACHE_BYTES):
        self.max_bytes, self.bytes, self.data = max_bytes, 0, {}

    def get(self, impath) -> tuple[np.ndarray, np.ndarray]:
        impath = Path(impath)
        if impath in self.data:
            return self.data[impath]
        labelpath = impath.parent.parent / "label" / impath.name
        TA = imread(labelpath)
        im = imread(impath)
        if im.ndim == 2:
            im = np.repeat(im[..., None], 3, axis=2)
        if im.dtype != np.uint8 or TA.dtype != np.uint8:  # unusual tiles: as the original, in float
            return im.astype(np.float64), TA.astype(np.float64)
        if self.bytes + im.nbytes + TA.nbytes <= self.max_bytes:
            self.data[impath] = (im, TA)
            self.bytes += im.nbytes + TA.nbytes
        return im, TA


_DISK51 = (bwdist(np.pad(np.ones((1, 1)), 25)) < 26).astype(np.uint8)  # h of the MATLAB code
_R51 = 25


def _dilate_occupancy(occ_small: np.ndarray) -> np.ndarray:
    """Grid points within 25 points of a pasted annotation (``correlate(occ, h) > 0`` of the MATLAB code)."""
    return cv2.dilate(occ_small, _DISK51, borderType=cv2.BORDER_CONSTANT, borderValue=0)


def _update_near(near: np.ndarray, occ: np.ndarray, i0: int, i1: int, j0: int, j1: int) -> None:
    """Update ``near`` (the dilated occupancy) after ``occ[i0:i1, j0:j1]`` changed: only the points
    within 25 of the change can change, and they only depend on ``occ`` within 25 of themselves."""
    H, W = occ.shape
    a0, a1 = max(i0 - _R51, 0), min(i1 + _R51, H)            # points that can change
    b0, b1 = max(j0 - _R51, 0), min(j1 + _R51, W)
    c0, c1 = max(a0 - _R51, 0), min(a1 + _R51, H)            # what they depend on
    d0, d1 = max(b0 - _R51, 0), min(b1 + _R51, W)
    win = _dilate_occupancy(np.ascontiguousarray(occ[c0:c1, d0:d1]))
    near[a0:a1, b0:b1] = win[a0 - c0: a1 - c0, b0 - d0: b1 - d0]


def _farthest_points(occ_small: np.ndarray, near: np.ndarray | None = None) -> np.ndarray:
    """Flat indices of the points of the 1/5-scale grid farthest from any pasted annotation (dilated by
    a disk of radius 25), 20 points away from the edges: ``bwdist`` of the original code, exactly.

    OpenCV's distance transform is exact but in float32, where two different distances can round to the
    same value; the points tied in float32 are therefore checked with exact (integer) squared distances.
    """
    if near is None:
        near = _dilate_occupancy(occ_small)
    free = (near == 0).astype(np.uint8)
    if not free.any():  # every point is near an annotation: the distances are all 0, every point is a candidate
        return np.arange(near.size)
    if free.all():      # nothing pasted yet: scipy's answer for that case, as before
        return _farthest_points_scipy(near)
    d = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    d[:20, :] = 0
    d[-20:, :] = 0
    d[:, :20] = 0
    d[:, -20:] = 0
    m = float(d.max())
    cand = np.flatnonzero(d == m)
    if len(cand) == 1 or m == 0:  # float32 keeps the order of the exact distances (and 0 is exact)
        return cand
    if len(cand) > 64:
        return _farthest_points_scipy(near)
    # exact squared distance of each tied point to the nearest occupied point (within m + 2 of it)
    H, W = near.shape
    r = int(np.ceil(m)) + 2
    n2 = np.empty(len(cand), np.int64)
    for k, idx in enumerate(cand):
        y, x = divmod(int(idx), W)
        y0, y1, x0, x1 = max(y - r, 0), min(y + r + 1, H), max(x - r, 0), min(x + r + 1, W)
        py, px = np.nonzero(near[y0:y1, x0:x1])
        if py.size == 0:  # (cannot happen: the distance is at most m)
            return _farthest_points_scipy(near)
        n2[k] = int(((py + y0 - y) ** 2 + (px + x0 - x) ** 2).min())
    return cand[n2 == n2.max()]


def _farthest_points_scipy(near: np.ndarray) -> np.ndarray:
    tmp = bwdist(near > 0)
    tmp[:20, :] = 0
    tmp[-20:, :] = 0
    tmp[:, :20] = 0
    tmp[:, -20:] = 0
    return np.flatnonzero(tmp == tmp.max())


def combine_tiles_density_shuffle(numann0, numann, percann, imlist, nblack: int, pthDL, outpth, sxy: int,
                                  stile: int = 10000, nbg: int = 0, rng: np.random.Generator | None = None):
    """Pack annotation tiles into one large image, then cut it into ``sxy`` x ``sxy`` training tiles.

    ``imlist`` is the list of bounding-box tile paths (``.../<nm>_boundbox/im/00001.tif``); the
    matching label lives in the sibling ``label`` folder.  Returns the updated ``(numann, percann)``.
    """
    with ThreadPoolExecutor(max_workers=4) as writer:
        numann, percann, jobs, _ = _combine(numann0, numann, percann, imlist, nblack, pthDL, outpth, sxy, stile,
                                            nbg, rng, TileCache(), writer)
        for j in jobs:
            j.result()
    return numann, percann


def _combine(numann0, numann, percann, imlist, nblack, pthDL, outpth, sxy, stile, nbg, rng, cache, writer,
             first_tile=None, big_tile=None):
    """:func:`combine_tiles_density_shuffle` with the tile ``cache`` and ``writer`` threads of the caller, and
    the numbers of the next small and large tile files (``None``: listed from the folders). Returns
    ``(numann, percann, pending writes, number of the next small tile)``."""
    rng = np.random.default_rng() if rng is None else rng
    pthDL = Path(pthDL)
    numann = np.asarray(numann).copy()
    percann = np.asarray(percann, np.float64).copy()
    stile = stile + 200
    kpall = 1

    outpthim = ensure_dir(pthDL / outpth / "im")
    outpthlabel = ensure_dir(pthDL / outpth / "label")
    outpthbg = ensure_dir(pthDL / outpth / "big_tiles")
    nm0 = len(list_files(outpthim, "tif")) + 1 if first_tile is None else int(first_tile)

    imH = np.full((stile, stile, 3), np.clip(nbg, 0, 255), dtype=np.uint8)
    imT = np.zeros((stile, stile), dtype=np.uint8)
    nclass = numann.shape[1]
    ct = np.zeros(nclass, dtype=np.float64)
    sf = 0.0
    rsf = 5
    occ = np.zeros(imT[::rsf, ::rsf].shape, np.uint8)  # imT > 0 at 1/5 scale, kept up to date
    near = np.zeros_like(occ)                           # occ dilated by the disk h, kept up to date
    filled = 0                                          # number of pixels of imT > 0
    counts = np.zeros(256, np.int64)                    # number of pixels of each value in imT
    counts[0] = imT.size

    count = 1
    tcount = 1
    cutoff = 0.55
    type0 = 1
    t0 = t_log = time.time()

    while sf < cutoff:
        if count % 10 == 1:  # choose one of each class in order
            type_ = tcount
            tcount = tcount % nclass + 1
        else:                # choose the least prevalent class
            tmp = ct.copy()
            tmp[type0 - 1] = tmp.max()
            type_ = int(np.argmin(tmp)) + 1

        num = np.nonzero(numann[:, type_ - 1] > 0)[0]
        if num.size == 0:
            numann[:, type_ - 1] = numann0[:, type_ - 1]
            log.debug(f"    every annotation of class {type_} used once: reusing them")
            num = np.nonzero(numann[:, type_ - 1] > 0)[0]
            if num.size == 0:
                count += 1
                type0 = type_
                continue
        num = int(rng.choice(num))

        im, TA = cache.get(imlist[num])
        doaug = count % 3 == 1
        im, TA, kp = _edit_annotation_tiles(im, TA, doaug, type_, ct, stile, kpall, rng)
        if kp.size:
            numann[num, kp - 1] = 0
            percann[num, kp - 1, 0] += 1
            percann[num, kp - 1, 1] = 2
        fx = TA != 0
        if fx.sum() < 30:
            log.debug("    tile with almost no annotated pixels skipped")
            continue

        # find a low-density location in the large tile for this annotation
        cand = _farthest_points(occ, near)
        xii = int(rng.choice(cand))
        x, y = np.unravel_index(xii, occ.shape)
        x, y = int(x) * rsf, int(y) * rsf
        szz = np.array(TA.shape) - 1
        szzA = szz // 2
        szzB = szz - szzA
        if x + szzA[0] > stile - 1:
            x -= szzA[0]
        if y + szzA[1] > stile - 1:
            y -= szzA[1]
        if x - szzB[0] < 0:
            x += szzB[0]
        if y - szzB[1] < 0:
            y += szzB[1]
        x = int(np.clip(x, szzB[0], stile - 1 - szzA[0]))
        y = int(np.clip(y, szzB[1], stile - 1 - szzA[1]))
        rs = slice(x - szzB[0], x + szzA[0] + 1)
        cs = slice(y - szzB[1], y + szzA[1] + 1)

        tmpT = imT[rs, cs]  # views: pasting writes into the large tile
        tmpH = imH[rs, cs]
        old = tmpT[fx]
        new = TA[fx]
        filled += int((old == 0).sum())
        counts -= np.bincount(old, minlength=256)
        counts += np.bincount(new, minlength=256)
        tmpT[fx] = new
        tmpH[fx] = im[fx]
        i0, i1 = -(-rs.start // rsf), -(-rs.stop // rsf)  # grid rows/cols whose pixel is in the pasted box
        j0, j1 = -(-cs.start // rsf), -(-cs.stop // rsf)
        occ[i0:i1, j0:j1] = imT[i0 * rsf: i1 * rsf: rsf, j0 * rsf: j1 * rsf: rsf] > 0
        _update_near(near, occ, i0, i1, j0, j1)

        if count % 2 == 0:
            sf = filled / imT.size
        ct += np.bincount(tmpT.ravel(), minlength=nclass + 1)[1: nclass + 1]
        if count % 150 == 0 or sf > cutoff:
            ct = counts[1: nclass + 1].astype(np.float64)
            ct[ct == 0] = 1
        count += 1
        type0 = type_
        now = time.time()
        if now - t_log > 60:
            check_cancel("building the training tiles")
            log.info(f"    {count - 1} annotations pasted, {sf * 100:.0f}% of the tile filled (target "
                     f"{cutoff * 100:.0f}%), {format_duration(now - t0)}")
            t_log = now

    # cut the edges off the big tile
    imH = np.ascontiguousarray(imH[100:-100, 100:-100])
    imT = np.ascontiguousarray(imT[100:-100, 100:-100])
    imT[imT == 0] = nblack

    # save sxy x sxy cut-outs
    jobs = []
    H, W = imH.shape[:2]
    for s1 in range(0, H, sxy):
        for s2 in range(0, W, sxy):
            if s1 + sxy > H or s2 + sxy > W:
                continue
            jobs.append(writer.submit(imwrite, outpthim / f"{nm0}.tif", imH[s1: s1 + sxy, s2: s2 + sxy]))
            jobs.append(writer.submit(imwrite, outpthlabel / f"{nm0}.tif", imT[s1: s1 + sxy, s2: s2 + sxy]))
            nm0 += 1
    nm1 = len(list(outpthbg.glob("HE*jpg"))) + 1 if big_tile is None else int(big_tile)
    jobs.append(writer.submit(imwrite, outpthbg / f"HE_tile_{nm1}.jpg", imH))
    jobs.append(writer.submit(imwrite, outpthbg / f"label_tile_{nm1}.jpg", imT))
    log.debug(f"    {count - 1} annotations pasted in {format_duration(time.time() - t0)}")
    return numann, percann, jobs, nm0


def _report(percann0, percann, titles):
    baseclass1 = percann0[:, :, 0].sum(axis=0)
    usedclass1 = percann[:, :, 0].sum(axis=0)
    baseclass2 = (percann0[:, :, 1] == 1).sum(axis=0)
    usedclass2 = (percann[:, :, 1] == 2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        tmp1 = usedclass1 / baseclass1 * 100
        tmp2 = usedclass2 / baseclass2 * 100
    for b, t in enumerate(titles):
        log.debug(f"    {t}: used {tmp1[b]:.1f}% of the annotated pixels, "
                  f"{tmp2[b]:.1f}% of the annotations at least once")


def build_model_tiles(pthDL, classNames, nblack: int, sxy: int, numann0, ctlist, ntrain: int, nvalidate: int,
                      rng: np.random.Generator | None = None, stile: int = 10000) -> None:
    """Create ``ntrain`` training and ``nvalidate`` validation big tiles (and their sxy cut-outs).

    ``stile`` is the edge length of the big tiles (10000 in MATLAB)."""
    rng = np.random.default_rng() if rng is None else rng
    pthDL = Path(pthDL)
    titles = list(classNames)[:-1]
    numann0 = np.asarray(numann0)
    cache = TileCache()
    with ThreadPoolExecutor(max_workers=4) as writer:
        pending = []
        for ty, ntarget in (("training", ntrain), ("validation", nvalidate)):
            obg = pthDL / ty / "big_tiles"
            numann = numann0.copy()
            percann = (numann0 > 0).astype(np.float64)
            percann = np.stack([percann, percann], axis=2)
            percann0 = percann.copy()
            t0 = time.time()
            have = len(list(obg.glob("HE*jpg")))
            if have >= ntarget:
                log.info(f"{ty} tiles: {have} already built")
                continue
            log.info(f"building {ntarget - have} large {ty} tile(s) of {stile} px"
                     + (f" ({have} already built)" if have else ""))
            next_small = len(list_files(pthDL / ty / "im", "tif")) + 1 if (pthDL / ty / "im").is_dir() else 1
            while have < ntarget:
                t1 = time.time()
                numann, percann, jobs, next_small = _combine(
                    numann0, numann, percann, ctlist, nblack, pthDL, ty, sxy, stile, 0, rng, cache, writer,
                    first_tile=next_small, big_tile=have + 1)
                pending += jobs
                have += 1
                left = (time.time() - t0) / have * (ntarget - have) if have < ntarget else 0
                log.info(f"  {ty} tile {have}/{ntarget} built in {format_duration(time.time() - t1)} (elapsed "
                         f"{format_duration(time.time() - t0)}" + (f", about {format_duration(left)} left)"
                                                                   if left else ")"))
                _report(percann0, percann, titles)
        for j in pending:
            j.result()  # raise any writing error
