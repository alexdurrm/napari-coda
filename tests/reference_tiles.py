"""Frozen copy of the original (MATLAB-port) tile building and bounding-box cutting, before the speed-ups.

The tests check that the optimised code in coda.segmentation gives exactly the same tiles with the same seed.
Do not optimise this file.
"""
from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from coda.imutils import (_sk_bwareaopen as bwareaopen, _ndi_fill_holes as imfill_holes, _sk_imclose as imclose,
                          _sk_imdilate as imdilate, bwdist, bwlabel, disk, imgaussfilt, imresize, imrotate)
from coda.io import ensure_dir, imread, imwrite, list_files
from coda.log import format_duration
from coda.segmentation.annotations import save_annotation_data

log = logging.getLogger("reference")

def random_augmentation(imh0, imlabel0=None, rot: bool = True, sc: bool = True, hue: bool = True,
                        blr: bool = False, rsz: bool = False, rng: np.random.Generator | None = None):
    """Random rotation / scaling / colour / blur augmentation of an H&E tile and its label mask.

    Returns float arrays ``(imh, imlabel)``; non-annotated pixels of ``imh`` are set to 0.
    """
    rng = np.random.default_rng() if rng is None else rng
    if imlabel0 is None:
        imlabel0 = imh0
    imh = np.asarray(imh0, np.float64)
    imlabel = np.asarray(imlabel0, np.float64)
    szz = imh.shape[0]

    if rot:
        angs = np.arange(0, 360, 5)
        ang = float(angs[rng.integers(len(angs))])
        imh = imrotate(imh, ang)
        imlabel = imrotate(imlabel, ang)

    if sc:
        scales = np.concatenate([np.arange(0.6, 0.951, 0.01), np.arange(1.1, 1.401, 0.01)])
        s = float(scales[rng.integers(len(scales))])
        imh = imresize(imh, s, method="nearest")
        imlabel = imresize(imlabel, s, method="nearest")

    if hue:
        rng_vals = np.concatenate([np.arange(0.88, 0.981, 0.01), np.arange(1.02, 1.121, 0.01)])
        rd, bl, gr = (float(rng_vals[rng.integers(len(rng_vals))]) for _ in range(3))
        imh[..., 0] = 255 - (255 - imh[..., 0]) * rd
        imh[..., 2] = 255 - (255 - imh[..., 2]) * bl
        imh[..., 1] = 255 - (255 - imh[..., 1]) * gr

    if blr:
        bll = np.ones(50)
        bll[:4] = [1.05, 1.1, 1.15, 1.2]
        b = float(bll[rng.integers(len(bll))])
        if b != 1:
            imh = imgaussfilt(imh, b)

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


def _edit_annotation_tiles(im, TA, doaug: bool, type_: int, ct, sT: int, kpall: int, rng):
    if doaug:
        im, TA = random_augmentation(im, TA, True, True, True, True, False, rng)
    else:
        im, TA = random_augmentation(im, TA, True, True, False, False, False, rng)
    if kpall == 0:
        kp = ct <= ct[type_ - 1] * 1.05
    else:
        kp = np.ones(len(ct), dtype=bool)
    lookup = np.concatenate([[False], kp])
    TAi = np.clip(np.round(TA).astype(int), 0, len(lookup) - 1)
    tmp = lookup[TAi]
    dil = int(rng.integers(1, 16)) + 15
    tmp = imdilate(tmp, disk(dil))
    TA = TA * tmp
    im = im * tmp[..., None]
    kpout = np.unique(TA).astype(int)
    kpout = kpout[kpout != 0]
    p1 = min(sT, TA.shape[0])
    p2 = min(sT, TA.shape[1])
    im = np.clip(im[:p1, :p2], 0, 255).astype(np.uint8)
    TA = np.clip(TA[:p1, :p2], 0, 255).astype(np.uint8)
    return im, TA, kpout


def combine_tiles_density_shuffle(numann0, numann, percann, imlist, nblack: int, pthDL, outpth, sxy: int,
                                  stile: int = 10000, nbg: int = 0, rng: np.random.Generator | None = None):
    """Pack annotation tiles into one large image, then cut it into ``sxy`` x ``sxy`` training tiles.

    ``imlist`` is the list of bounding-box tile paths (``.../<nm>_boundbox/im/00001.tif``); the
    matching label lives in the sibling ``label`` folder.  Returns the updated ``(numann, percann)``.
    """
    rng = np.random.default_rng() if rng is None else rng
    pthDL = Path(pthDL)
    numann = np.asarray(numann).copy()
    percann = np.asarray(percann, np.float64).copy()
    stile = stile + 200
    kpall = 1

    outpthim = ensure_dir(pthDL / outpth / "im")
    outpthlabel = ensure_dir(pthDL / outpth / "label")
    outpthbg = ensure_dir(pthDL / outpth / "big_tiles")
    nm0 = len(list_files(outpthim, "tif")) + 1

    imH = np.ones((stile, stile, 3), dtype=np.float64) * nbg
    imT = np.zeros((stile, stile), dtype=np.float64)
    nclass = numann.shape[1]
    ct = np.zeros(nclass, dtype=np.float64)
    sf = 0.0

    count = 1
    tcount = 1
    cutoff = 0.55
    rsf = 5
    type0 = 1
    h = np.zeros((51, 51))
    h[25, 25] = 1
    h = (bwdist(h) < 26).astype(np.float64)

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

        impath = Path(imlist[num])
        labelpath = impath.parent.parent / "label" / impath.name
        TA = imread(labelpath).astype(np.float64)
        im = imread(impath).astype(np.float64)
        if im.ndim == 2:
            im = np.repeat(im[..., None], 3, axis=2)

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
        tmp = (imT > 0).astype(np.float64)
        tmp2 = ndi.correlate(tmp[::rsf, ::rsf], h, mode="constant")
        tmp = bwdist(tmp2 > 0)
        tmp[:20, :] = 0
        tmp[-20:, :] = 0
        tmp[:, :20] = 0
        tmp[:, -20:] = 0
        cand = np.flatnonzero(tmp == tmp.max())
        xii = int(rng.choice(cand))
        x, y = np.unravel_index(xii, tmp.shape)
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

        tmpT = imT[rs, cs]
        tmpT[fx] = TA[fx]
        tmpH = imH[rs, cs]
        tmpH[fx] = im[fx]
        imT[rs, cs] = tmpT
        imH[rs, cs] = tmpH

        if count % 2 == 0:
            sf = (imT > 0).mean()
        for p in range(nclass):
            ct[p] += (tmpT == p + 1).sum()
        if count % 150 == 0 or sf > cutoff:
            tmp = np.bincount(imT.astype(np.int64).ravel(), minlength=nclass + 1)[1: nclass + 1]
            ct = tmp.astype(np.float64)
            ct[ct == 0] = 1
        count += 1
        type0 = type_

    # cut the edges off the big tile
    imH = np.clip(imH[100:-100, 100:-100], 0, 255).astype(np.uint8)
    imT = np.clip(imT[100:-100, 100:-100], 0, 255).astype(np.uint8)
    imT[imT == 0] = nblack

    # save sxy x sxy cut-outs
    H, W = imH.shape[:2]
    for s1 in range(0, H, sxy):
        for s2 in range(0, W, sxy):
            if s1 + sxy > H or s2 + sxy > W:
                continue
            imwrite(outpthim / f"{nm0}.tif", imH[s1: s1 + sxy, s2: s2 + sxy])
            imwrite(outpthlabel / f"{nm0}.tif", imT[s1: s1 + sxy, s2: s2 + sxy])
            nm0 += 1
    nm1 = len(list(outpthbg.glob("HE*jpg"))) + 1
    imwrite(outpthbg / f"HE_tile_{nm1}.jpg", imH)
    imwrite(outpthbg / f"label_tile_{nm1}.jpg", imT)
    return numann, percann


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
        else:
            log.info(f"building {ntarget} large {ty} tiles of {stile} px")
        while len(list(obg.glob("HE*jpg"))) < ntarget:
            numann, percann = combine_tiles_density_shuffle(numann0, numann, percann, ctlist, nblack, pthDL, ty, sxy,
                                                            stile=stile, rng=rng)
            log.info(f"  {ty} tile {len(list(obg.glob('HE*jpg')))}/{ntarget} built "
                     f"(elapsed {format_duration(time.time() - t0)})")
            _report(percann0, percann, titles)


def save_annotation_bounding_boxes(im, outpth, nm0: str, numclass: int, pthcheck=None, imnm: str | None = None,
                                   classcheck: int | None = None):
    """Crop every connected annotation group of the label image into H&E / label tile pairs.

    Returns ``(numann, ctlist)``: pixel count of each class per tile (n_tiles x numclass)
    and the list of tile image paths.
    """
    outpth = Path(outpth)
    log.debug("  3/3 cutting bounding-box tiles around the annotations")
    outim = None
    if classcheck is not None and pthcheck is not None:
        outim = ensure_dir(Path(pthcheck) / f"checkclass_{classcheck}")

    im = np.asarray(im).astype(np.float64)
    lab_file = outpth / "view_annotations.tif"
    if not lab_file.exists():
        lab_file = outpth / "view_annotations_raw.tif"
    imlabel = imread(lab_file).astype(np.float64)

    pthbb = outpth / f"{nm0}_boundbox"
    pthim = pthbb / "im"
    pthlabel = pthbb / "label"
    for p in (pthim, pthlabel):
        if p.exists():
            shutil.rmtree(p)
        ensure_dir(p)

    tmp = imclose(imlabel > 0, disk(10))
    tmp = imfill_holes(tmp)
    tmp = bwareaopen(tmp, 300)
    L, nL = bwlabel(tmp)
    numann = np.zeros((nL, numclass), dtype=np.int64)
    for pk in range(1, nL + 1):
        comp = L == pk
        rows = np.nonzero(comp.any(axis=1))[0]
        cols = np.nonzero(comp.any(axis=0))[0]
        r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        mask = comp[r0:r1, c0:c1]
        tmplabel = imlabel[r0:r1, c0:c1] * mask
        tmpim = im[r0:r1, c0:c1]
        nm = f"{pk:05d}"
        imwrite(pthim / f"{nm}.tif", np.clip(tmpim, 0, 255).astype(np.uint8))
        imwrite(pthlabel / f"{nm}.tif", np.clip(tmplabel, 0, 255).astype(np.uint8))
        if outim is not None and (tmplabel == classcheck).sum() > 0:
            nn = len(list(outim.glob(f"*{imnm}*"))) + 1
            imwrite(outim / f"{imnm}_{nn:03d}.jpg", np.clip(tmpim, 0, 255).astype(np.uint8))
        for anns in range(1, numclass + 1):
            numann[pk - 1, anns - 1] = int((tmplabel == anns).sum())
    ctlist = list_files(pthim, "tif")
    save_annotation_data(outpth, numann=numann, ctlist=[str(p) for p in ctlist], bb=1)
    return numann, ctlist


