"""Register the CODA-classified H&E to the Visium H&E scan and summarise each Visium spot
(port of register_CODA_segmentation_to_visium_slide)."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..imutils import (bwareaopen, corr2, disk, imclose, imfill_holes, imresize, imtranslate,
                       regionprops_centroids)

log = logging.getLogger(__name__)


def _get_corner_pts(im0):
    """Top-left and bottom-right fiducial centroids ``[x1 y1 x2 y2]`` and their distance."""
    im0 = np.asarray(im0) > 0
    c0 = np.round(regionprops_centroids(im0)).astype(int)
    rows = np.nonzero(im0.any(axis=1))[0]
    cols = np.nonzero(im0.any(axis=0))[0]
    im = im0[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]
    c = np.round(regionprops_centroids(im)).astype(int)

    def pick(dist):
        dist = dist.astype(np.float64).copy()
        i = int(np.argmin(dist))
        ca, da = c0[i], dist[i]
        dist[dist == dist.min()] = dist.max()
        j = int(np.argmin(dist))
        cb, db = c0[j], dist[j]
        if db > 0 and abs(da - db) / db < 0.5:
            return np.round((ca + cb) / 2.0).astype(int)
        return ca

    distTL = np.round(np.sqrt((c[:, 0]) ** 2 + (c[:, 1]) ** 2))
    distBR = np.round(np.sqrt((c[:, 0] - (im.shape[1] - 1)) ** 2 + (c[:, 1] - (im.shape[0] - 1)) ** 2))
    c1 = pick(distTL)
    c2 = pick(distBR)
    rr = np.concatenate([c1, c2])
    dist = round(float(np.hypot(rr[0] - rr[2], rr[1] - rr[3])))
    return rr, dist


def _try_four_rotations(imV, imF0):
    rrV, distV = _get_corner_pts(imV)
    corr = np.zeros(4)
    rrCs = np.zeros((4, 4), dtype=int)
    scales = np.zeros(4)
    angs = [0, 90, 180, 270]
    for i, kk in enumerate(angs):
        imF = np.rot90(imF0, k=kk // 90)
        rrCs[i], distC = _get_corner_pts(imF)
        scales[i] = distC / distV
        imscale = imtranslate(imV.astype(np.float64), (-rrV[0], -rrV[1]), order=0)
        imscale = imresize(imscale, scales[i], method="nearest")
        imscale = imtranslate(imscale, (rrCs[i, 0], rrCs[i, 1]), order=0)
        b = np.minimum(imF.shape, imscale.shape[:2])
        corr[i] = corr2(imF[: b[0], : b[1]], imscale[: b[0], : b[1]])
    i = int(np.argmax(corr))
    log.debug(f"fiducial alignment correlations {np.round(corr, 3).tolist()}, best {i}")
    log.info(f"Visium fiducials aligned: rotation {angs[i]} deg, scale {scales[i]:g}, correlation {corr[i]:.3f}")
    if corr[i] < 0.5:
        log.warning(f"weak fiducial alignment (correlation {corr[i]:.2f}): check --fiducial-class and --scale")
    return rrV, rrCs[i], scales[i], angs[i]


def get_fiducials(imCcolor, cmap=None) -> np.ndarray:
    """Fiducial mask from a colourised classification (pixels not matching any class colour)."""
    if cmap is None:
        cmap = np.array([[121, 248, 252], [0, 0, 255], [80, 237, 80], [255, 255, 0], [149, 35, 184],
                         [255, 194, 245], [255, 0, 0]])
    im = np.asarray(imCcolor)
    ima = im[..., 0].copy()
    imout = np.zeros(ima.shape)
    for col in cmap:
        tmp = (im[..., 0] == col[0]) & (im[..., 1] == col[1]) & (im[..., 2] == col[2])
        imout[tmp] = 0.5
        ima[tmp] = 255
    imout[ima != 255] = 1
    return imout


def _circle(rad: int) -> np.ndarray:
    dim = np.linspace(-1, 1, rad * 2 + 1)
    X, Y = np.meshgrid(dim, dim, indexing="ij")
    return (np.sqrt(X**2 + Y**2) <= 1).astype(np.float64)


def _spot_counts(xs, ys, rad, im, nclass):
    """Histogram of label values 1..nclass inside a circle around each spot centre."""
    circ = _circle(rad)
    H, W = im.shape[:2]
    out = np.zeros((len(xs), nclass))
    for b in range(len(xs)):
        r0, r1 = xs[b] - rad, xs[b] + rad + 1
        c0, c1 = ys[b] - rad, ys[b] + rad + 1
        if r0 < 0 or c0 < 0 or r1 > H or c1 > W:
            continue
        tmp = im[r0:r1, c0:c1] * circ
        out[b] = np.bincount(tmp.astype(np.int64).ravel(), minlength=nclass + 1)[1: nclass + 1]
    return out


def register_CODA_segmentation_to_visium_slide(im, imC, imCcolor, imcell, filenamecsv, ff: int, nn: float = 1.0,
                                               titles=(), cell_class_merge: dict | None = None, show: bool = True):
    """Register the CODA classification to the Visium H&E and count cells / tissue per spot.

    im            Visium high-resolution H&E (uint8 RGB)
    imC           CODA classified image (uint8 classes)
    imCcolor      colourised classified image
    imcell        image of cell locations: 0 background, otherwise the class of each detected cell
    filenamecsv   Visium ``tissue_positions_list.csv`` (columns 5/6 = pixel row / col in full res)
    ff            class id of the fiducial markers in the segmentation model
    nn            scale between the exported Visium H&E and the classified image
    titles        class names in model order
    cell_class_merge  optional ``{source_class: target_class}`` applied to the per-spot cell counts
                  (the MATLAB code hard-coded ``tmp(6)+=tmp(4); tmp(4)=0; tmp(7)=0`` for its own
                  pancreas model; pass ``{4: 6, 7: None}`` to reproduce that)

    Writes ``*_cellular_count.csv``, ``*_cellular_compositions.csv`` and ``*_tissue_compositions.csv``
    next to ``filenamecsv``.
    """
    filenamecsv = Path(filenamecsv)
    data = pd.read_csv(filenamecsv, header=None)
    imC = np.asarray(imC)
    imCcolor = np.asarray(imCcolor)
    imcell = np.asarray(imcell)
    imF = bwareaopen(imC == ff, 500)  # fiducial markers

    im = np.asarray(im)[..., :3]
    imV = imclose(im.mean(axis=2) < 225, disk(2))
    imV = imfill_holes(imV)
    imV = bwareaopen(imV, 100)
    imV = imV & ~bwareaopen(imV, 200)

    rrV, rrC, scale, ang = _try_four_rotations(imV, imF)

    k = ang // 90
    imC = np.rot90(imC, k=k)
    imCcolor = np.rot90(imCcolor, k=k)
    imcell = np.rot90(imcell, k=k)
    imscale = imtranslate(im, (-rrV[0], -rrV[1]), order=0)
    imscale = imresize(imscale, scale, method="nearest")
    imscale = imtranslate(imscale, (rrC[0], rrC[1]), order=0)

    szz = np.minimum(imC.shape[:2], imscale.shape[:2])
    imC = imC[: szz[0], : szz[1]]
    imCcolor = imCcolor[: szz[0], : szz[1]]
    imcell = imcell[: szz[0], : szz[1]]
    imscale = imscale[: szz[0], : szz[1]]

    x = data.iloc[:, 4].to_numpy(np.float64) * nn  # pixel row
    y = data.iloc[:, 5].to_numpy(np.float64) * nn  # pixel col
    xs = np.round((x - rrV[1]) * scale + rrC[1]).astype(int)
    ys = np.round((y - rrV[0]) * scale + rrC[0]).astype(int)

    rad = 25 + 4  # 50 um spot diameter in pixels (plus margin)
    titles = [""] * 6 + list(titles)
    nclass = len(titles) - 6

    # number of cells of each class per spot
    out = _spot_counts(xs, ys, rad, imcell, nclass)
    if cell_class_merge:
        for src, dst in cell_class_merge.items():
            if dst is not None:
                out[:, dst - 1] += out[:, src - 1]
            out[:, src - 1] = 0
    _write(data, out, titles, filenamecsv.with_name(filenamecsv.stem + "_cellular_count.csv"))
    with np.errstate(divide="ignore", invalid="ignore"):
        comp = np.nan_to_num(out / out.sum(axis=1, keepdims=True) * 100)
    _write(data, comp, titles, filenamecsv.with_name(filenamecsv.stem + "_cellular_compositions.csv"))

    # tissue composition per spot
    outT = _spot_counts(xs, ys, rad, imC, nclass)
    with np.errstate(divide="ignore", invalid="ignore"):
        compT = np.nan_to_num(outT / outT.sum(axis=1, keepdims=True) * 100)
    _write(data, compT, titles, filenamecsv.with_name(filenamecsv.stem + "_tissue_compositions.csv"))

    if show:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        axes[0].imshow(imscale)
        axes[0].scatter(ys, xs, s=5, c="g")
        axes[0].set_title("Visium H&E, registered")
        axes[1].imshow(imCcolor)
        axes[1].scatter(ys, xs, s=5, c="g")
        axes[1].set_title("CODA classification")
        has = out.sum(axis=1) > 0
        axes[1].scatter(ys[has], xs[has], s=15, facecolors="none", edgecolors="lime")
        for ax in axes:
            ax.set_axis_off()
        plt.show(block=False)
    return {"rrV": rrV, "rrC": rrC, "scale": scale, "ang": ang, "xs": xs, "ys": ys,
            "cell_counts": out, "tissue_composition": compT}


def _write(data: pd.DataFrame, out: np.ndarray, titles, path: Path) -> None:
    extra = pd.DataFrame(out, columns=range(data.shape[1], data.shape[1] + out.shape[1]))
    df = pd.concat([data.reset_index(drop=True), extra], axis=1)
    df.columns = list(titles)[: df.shape[1]] + [""] * max(0, df.shape[1] - len(titles))
    df.to_csv(path, index=False)
