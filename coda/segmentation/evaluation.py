"""Model evaluation and visualisation (ports of make_check_annotation_classified_image,
make_cmap_legend, make_confusion_matrix, test_model_performance)."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..imutils import bwareaopen, im2double
from ..io import imread, imwrite

log = logging.getLogger(__name__)


def make_check_annotation_classified_image(im, J, cmap, ds: int = 2, filename=None) -> np.ndarray:
    """Blend the RGB image (60 %) with the colourised label image (40 %), down-sampled by ``ds``."""
    cmap2 = np.vstack([[0, 0, 0], np.asarray(cmap, np.float64)]) / 255.0
    im = np.asarray(im)[::ds, ::ds]
    J = np.asarray(J)[::ds, ::ds].astype(np.int64)
    I = im2double(im)
    if I.ndim == 2:
        I = np.repeat(I[..., None], 3, axis=2)
    mask = cmap2[np.clip(J, 0, cmap2.shape[0] - 1)]
    I2 = (I * 0.6 + mask * 0.4) * 255
    I2 = np.clip(np.round(I2), 0, 255).astype(np.uint8)
    if filename is not None:
        filename = Path(filename)
        imwrite(filename.with_suffix(".jpg"), I2)
    return I2


def make_cmap_legend(cmap, titles=None):
    """Draw a legend of the model colours. Returns the matplotlib figure."""
    import matplotlib.pyplot as plt

    cmap = np.asarray(cmap, np.uint8)
    im = np.concatenate([np.tile(c[None, None, :], (50, 50, 1)) for c in cmap], axis=1)
    fig, ax = plt.subplots()
    if titles is not None:
        titles = [str(t).replace("_", " ") for t in titles]
        im = np.rot90(im, k=3)
        ax.imshow(im)
        ax.set_yticks(np.arange(25, im.shape[0], 50))
        ax.set_yticklabels(titles, fontsize=15)
        ax.set_xticks([])
        ax.tick_params(length=0)
    else:
        ax.imshow(im)
        ax.set_axis_off()
    fig.patch.set_facecolor("w")
    return fig


def make_confusion_matrix(D, classNames):
    """Confusion-matrix figure with precision / recall margins. Returns the figure (or None)."""
    import matplotlib.pyplot as plt

    D = np.asarray(D, np.float64)
    classNames = [str(c).replace("_", " ") for c in classNames]
    if len(classNames) > D.shape[0]:
        classNames = classNames[:-1]
    if D.size == 0:
        log.warning("empty confusion matrix: no testing annotations")
        return None

    nn = 20
    Dc = np.round(D / max(D.max(), 1e-12) * (nn - 1)).astype(int)
    Cb = np.array([39, 123, 227]) / 255
    Cw = np.array([245, 242, 237]) / 255
    Cr = np.array([227, 57, 39]) / 255
    blue = np.linspace(Cw, Cb, nn)
    red = np.linspace(Cw, Cr, nn)
    eye = np.eye(D.shape[0], D.shape[1], dtype=bool)
    DD = np.where(eye[..., None], blue[Dc], red[Dc])

    D1 = D * eye
    with np.errstate(divide="ignore", invalid="ignore"):
        D2 = D1.sum(axis=0) / D.sum(axis=0) * 100  # precision
        D3 = D1.sum(axis=1) / D.sum(axis=1) * 100  # recall
        D4 = D1.sum() / D.sum() * 100
    D2, D3, D4 = np.round(D2 * 10) / 10, np.round(D3 * 10) / 10, round(D4 * 10) / 10
    Db = np.block([[D, D3[:, None]], [D2[None, :], np.array([[D4]])]])
    grey = np.ones((Db.shape[0], Db.shape[1], 3)) * 0.9
    grey[: D.shape[0], : D.shape[1]] = DD
    Db = np.nan_to_num(Db)

    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(grey)
    n = Db.shape[0]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(classNames + ["RECALL"], rotation=45, ha="left", fontsize=12)
    ax.set_yticklabels(classNames + ["PRECISION"], fontsize=12)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("predicted", fontsize=15)
    ax.set_ylabel("ground truth", fontsize=15)
    scale = np.array([[50, 168, 76], [168, 140, 50], [168, 121, 50], [168, 74, 50]] + [[168, 58, 50]] * 6) / 255
    scale = scale[::-1]
    for ii in range(n):
        for jj in range(n):
            nu = Db[ii, jj]
            color = "w" if ii == jj else "k"
            if jj == n - 1 or ii == n - 1:
                kk = int(np.ceil(nu / 10))
                color = scale[max(kk, 1) - 1 if kk <= 10 else 9]
            ax.text(jj, ii, f"{round(nu, 2):g}", color=color, ha="center", va="center", fontsize=10)
    return fig


def test_model_performance(pthdata, pthclassify, nwhite: int, nblack: int, titles, rng=None):
    """Compare classified images with manual testing annotations.

    ``pthdata`` is the ``data`` folder written by :func:`load_xml_loop` for the testing XMLs and
    ``pthclassify`` the ``classification_<nm>`` folder.  Returns the confusion matrix ``Dn``
    (equal pixel numbers per class) and draws it.
    """
    rng = np.random.default_rng() if rng is None else rng
    pthdata = Path(pthdata)
    pthclassify = Path(pthclassify)
    numclass = nblack - 1
    pDL, ptrue = [], []
    plist = sorted(p for p in pthdata.iterdir() if p.is_dir())
    for k, pth in enumerate(plist):
        lab = pth / "view_annotations.tif"
        if not lab.exists():
            lab = pth / "view_annotations_raw.tif"
        if not lab.exists():
            log.warning(f"no annotation mask in {pth}: testing image skipped")
            continue
        cls_file = pthclassify / f"{pth.name}.tif"
        if not cls_file.exists():
            log.warning(f"no classified image {cls_file}: testing image {pth.name} skipped")
            continue
        J0 = imread(lab).astype(np.int64)
        imDL = imread(cls_file).astype(np.int64)
        for b in range(1, int(J0.max()) + 1):  # remove small pixel groups
            tmp = J0 == b
            J0[tmp] = 0
            tmp = bwareaopen(tmp, 25)
            J0[tmp] = b
        L = J0 > 0
        ptrue.append(J0[L])
        pDL.append(imDL[L])
        log.debug(f"  testing image {k + 1}/{len(plist)}: {pth.name}, {int(L.sum())} annotated pixels")
    if not ptrue:
        log.warning(f"no testing annotations found in {pthdata}: model not evaluated")
        return None
    ptrue = np.concatenate(ptrue)
    pDL = np.concatenate(pDL)
    pDL[pDL == nblack] = nwhite

    counts = np.bincount(ptrue, minlength=numclass + 1)[1: numclass + 1]
    km = int(counts[counts > 0].min())
    if km < 100:
        km = km // 10 * 10
    elif km < 1000:
        km = km // 100 * 100
    else:
        km = km // 1000 * 1000
    km = max(km, 1)
    ptrue2, pDL2 = [], []
    for k in np.unique(ptrue):
        a = np.nonzero(ptrue == k)[0]
        b = rng.permutation(a.size)[:km]
        ptrue2.append(ptrue[a[b]])
        pDL2.append(pDL[a[b]])
    ptrue2 = np.concatenate(ptrue2)
    pDL2 = np.concatenate(pDL2)

    n_true, n_pred = int(ptrue.max()), int(pDL.max())
    titles = list(titles)
    if len(titles) > n_true:
        titles = titles[:-1]
    Dn = np.zeros((n_true, n_pred))
    for a in range(1, int(ptrue2.max()) + 1):
        for b in range(1, int(pDL2.max()) + 1):
            Dn[a - 1, b - 1] = np.sum((ptrue2 == a) & (pDL2 == b))
    total = Dn.sum()
    if total > 0:
        k = min(Dn.shape)
        acc = np.trace(Dn[:k, :k]) / total * 100
        with np.errstate(divide="ignore", invalid="ignore"):
            recall = np.diag(Dn[:k, :k]) / Dn[:k].sum(axis=1) * 100
        log.info(f"testing accuracy: {acc:.1f}% overall; per class "
                 + ", ".join(f"{t} {r:.0f}%" for t, r in zip(titles, recall) if np.isfinite(r)))
        weak = [f"{t} ({r:.0f}%)" for t, r in zip(titles, recall) if np.isfinite(r) and r < 85]
        if acc < 90 or weak:
            log.warning("the model may need more or better annotations"
                        + (f": low recall for {', '.join(weak)}" if weak else f" (overall {acc:.1f}% < 90%)"))
    fig = make_confusion_matrix(Dn, titles)
    if fig is not None:
        import matplotlib.pyplot as plt

        out = pthclassify / "confusion_matrix.png"
        fig.savefig(out, dpi=100, bbox_inches="tight")
        plt.close(fig)
        log.info(f"confusion matrix saved to {out}")
    return Dn
