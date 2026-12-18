"""Tissue-area masks (ports of find_tissue_area, get_ims, calculate_tissue_ws)."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..imutils import (bwareafilt_largest, bwareaopen, channel_mode, disk, ensure_rgb, imclose,
                       imdilate, imfill_holes, keep_large_components, mode1d, rgb2gray)
from ..io import ensure_dir, ensure_image_order, imread, imwrite
from ..log import Progress

log = logging.getLogger(__name__)


def _fix_TA(im: np.ndarray, fillval: np.ndarray) -> np.ndarray:
    TA = np.mean(im - fillval, axis=2) < -20
    TA = imdilate(TA, disk(4))
    TA = imclose(TA, disk(6))
    return keep_large_components(TA, 10)


def find_tissue_area(im0, IHC: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Tissue mask of an RGB histology image. Returns ``(TA uint8 {0,1}, fillval)``."""
    im0 = ensure_rgb(np.asarray(im0))
    im = im0.astype(np.float64)
    img = rgb2gray(im0)
    bad = (img == 255) | (img == 0)
    fillval = channel_mode(im0, exclude=bad)
    if np.any(np.isnan(fillval)):
        fillval = channel_mode(im0)
    im[bad] = fillval

    if IHC:
        HE = im[..., 1].mean() < 210
    else:
        HE = True

    if HE:
        TA = np.mean(np.abs(im - fillval), axis=2) > 10
        if im0.shape[2] == 3:
            black_line = imclose((im.std(axis=2, ddof=1) < 5) & (img < 160), disk(2))
            TA &= ~black_line
    else:
        a = mode1d(im)
        TA = np.abs(im.mean(axis=2) - a) > 10
        TA = imclose(TA, disk(8))
        TA = imfill_holes(TA)
        TA = bwareafilt_largest(TA, 1)

    TA = imclose(TA, disk(2))
    TA = keep_large_components(TA, 20)
    if TA.mean() < 0.05:
        TA = _fix_TA(im, fillval)
    return TA.astype(np.uint8), fillval


def get_ims(pth, stem: str, ext: str, IHC: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Load an RGB image and load-or-create its tissue mask in ``pth/TA``."""
    pth = Path(pth)
    pthTA = ensure_dir(pth / "TA")
    im = ensure_rgb(imread(pth / f"{stem}.{ext}"))
    ta_file = pthTA / f"{stem}.tif"
    if ta_file.exists():
        TA = imread(ta_file)
    else:
        TA, _ = find_tissue_area(im, IHC)
        imwrite(ta_file, TA)
    return im, (TA > 0).astype(np.uint8)


DEFAULT_THRESHOLD = 10


def calculate_tissue_ws(pth, calc_style: int = 1, threshold: float = DEFAULT_THRESHOLD, names=None) -> None:
    """Create logical tissue masks for every tif in ``pth`` (or those in ``names``) and save them in
    ``pth/TA``. Existing masks are kept (see :func:`reset_tissue_masks` to make them again).

    ``threshold`` (H&E method): a pixel is tissue when its colour differs from the background colour
    by more than this (mean over R, G, B, 0-255). Higher: less faint tissue and debris; lower: more.
    """
    pth = Path(pth)
    imlist = ensure_image_order(pth, ("tif",))
    if names is not None:
        wanted = {Path(n).stem.casefold() for n in names}
        imlist = [f for f in imlist if f.stem.casefold() in wanted]
    if not imlist:
        log.warning(f"no tif images found in {pth}")
        return
    outpth = ensure_dir(pth / "TA")
    log.info(f"tissue masks ({'H&E' if calc_style == 1 else 'IHC'} method"
             + (f", threshold {threshold:g}" if calc_style == 1 else "") + f") -> {outpth}")
    prog = Progress(log, len(imlist), "tissue mask")
    for f in imlist:
        prog.start(f.name)
        if (outpth / f.name).exists():
            prog.skip()
            continue
        im0 = ensure_rgb(imread(f))
        im = im0.astype(np.float64)
        if calc_style == 1:
            img = rgb2gray(im0)
            bad = (img == 255) | (img == 0)
            fillval = channel_mode(im0, exclude=bad)
            im[bad] = fillval
            log.debug(f"  background colour {np.round(fillval).astype(int).tolist()}, "
                      f"{bad.mean() * 100:.1f}% pure white/black pixels")
            TA = np.mean(np.abs(im - fillval), axis=2) > threshold
            black_line = imclose((im.std(axis=2, ddof=1) < 5) & (img < 160), disk(2))
            TA &= ~black_line
            TA = imclose(TA, disk(4))
        else:
            TA = im[..., 1] < 210
            TA = imclose(TA, disk(4))
            TA = bwareaopen(TA, 10)
        TA = imfill_holes(TA)
        TA = keep_large_components(TA, 20)
        imwrite(outpth / f.name, TA.astype(np.uint8))
        frac = TA.mean() * 100
        if frac < 1 or frac > 95:
            log.warning(f"  tissue covers {frac:.1f}% of {f.name}: check {outpth / f.name}")
        prog.done(f"tissue {frac:.1f}% of the image")
    prog.finish()
    check_tissue_masks(pth, [f.name for f in ensure_image_order(pth, ("tif",))])


def tissue_mask_stats(pth, names, ratio: float = 2.0, window: int = 3) -> list[dict]:
    """For each mask of ``names`` (in stack order): ``{"name", "fraction", "median", "odd"}``.

    ``fraction`` is the part of the image covered by tissue (None if there is no mask), ``median`` that of
    the sections around it (``window`` on each side, itself included, so that one odd neighbour does not
    count), and ``odd`` True when the mask is more than ``ratio`` times larger or smaller than that:
    it usually holds something else than tissue (fold, debris, pen mark, bubble) or misses part of it.
    """
    outpth = Path(pth) / "TA"
    fracs = []
    for name in names:
        f = outpth / name
        fracs.append(float((imread(f) > 0).mean()) if f.exists() else np.nan)
    fracs = np.array(fracs)
    out = []
    for i, name in enumerate(names):
        near = [fracs[j] for j in range(max(0, i - window), min(len(names), i + window + 1))
                if np.isfinite(fracs[j])]
        row = {"name": name, "fraction": None, "median": None, "odd": False}
        if near and np.isfinite(fracs[i]):
            med = float(np.median(near))
            row.update(fraction=float(fracs[i]), median=med,
                       odd=bool(med > 0 and (fracs[i] > ratio * med or fracs[i] < med / ratio)
                                and abs(fracs[i] - med) > 0.03))
        out.append(row)
    return out


def check_tissue_masks(pth, names, ratio: float = 2.0, window: int = 3) -> list[str]:
    """Warn about masks much larger or smaller than those of their neighbours in the stack (see
    :func:`tissue_mask_stats`). Returns the names of these sections."""
    outpth = Path(pth) / "TA"
    odd = []
    for r in tissue_mask_stats(pth, names, ratio, window):
        if r["odd"]:
            odd.append(r["name"])
            log.warning(f"  tissue mask of {r['name']} covers {r['fraction'] * 100:.1f}% of the image, its "
                        f"neighbours {r['median'] * 100:.1f}%: check {outpth / r['name']} (fix it by hand if "
                        "needed, e.g. in the GUI, or recompute it with another threshold)")
    return odd


def reset_tissue_masks(pth, names, backup) -> list[str]:
    """Move the masks of ``names`` (section names, with or without extension) to the folder ``backup``,
    so that :func:`calculate_tissue_ws` makes them again. Returns the section names moved."""
    import shutil

    pthTA = Path(pth) / "TA"
    files = {f.stem.casefold(): f for f in pthTA.glob("*.tif")} if pthTA.is_dir() else {}
    moved, unknown = [], []
    for n in names:
        f = files.get(Path(n).stem.casefold()) or files.get(str(n).casefold())
        if f is None:
            unknown.append(str(n))
            continue
        dst = ensure_dir(Path(backup)) / f.name
        shutil.move(str(f), str(dst))
        moved.append(f.stem)
    if unknown:
        log.warning(f"no tissue mask for {', '.join(unknown)} in {pthTA}")
    if moved:
        log.info(f"previous masks of {', '.join(moved)} moved to {backup}")
    return moved


def save_tissue_mask(pth, stem: str, mask, backup=None) -> Path:
    """Replace the tissue mask ``pth/TA/<stem>.tif`` (e.g. corrected by hand).

    The previous mask is moved to ``backup`` (a folder) if given. Sections registered with the old
    mask must be registered again (``coda register SAMPLE --redo <stem>``).
    """
    import shutil

    out = ensure_dir(Path(pth) / "TA") / f"{stem}.tif"
    if backup is not None and out.exists():
        dst = ensure_dir(Path(backup)) / out.name
        shutil.move(str(out), str(dst))
        log.info(f"previous mask of {stem} moved to {dst}")
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask[..., 0]
    imwrite(out, (mask > 0).astype(np.uint8))
    log.info(f"tissue mask of {stem} saved ({(mask > 0).mean() * 100:.1f}% of the image): {out}")
    return out
