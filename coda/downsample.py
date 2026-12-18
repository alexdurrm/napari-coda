"""Downsampled tif creation from whole-slide images
(ports of create_downsampled_tif_images and get_mpp_of_image)."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import tifffile

from .imutils import imresize
from .io import MissingCodecError, decode_tiff, ensure_dir, ensure_image_order, imwrite, list_images
from .log import Progress, timed

log = logging.getLogger(__name__)


def get_mpp_of_image(pth, nm: str) -> float:
    """Microns per pixel of an .ndpi (XResolution) or .svs (ImageDescription 'MPP') file."""
    f = Path(pth) / nm
    name = nm.lower()
    try:
        with tifffile.TiffFile(str(f)) as tf:
            page = tf.pages[0]
            if name.endswith(".ndpi"):
                xres = page.tags["XResolution"].value
                xres = xres[0] / xres[1] if isinstance(xres, tuple) else float(xres)
                return 1.0 / xres * 10000  # pixels per cm -> um per pixel
            if name.endswith(".svs"):
                desc = page.description or ""
                b1 = desc.find("|MPP = ")
                if b1 >= 0:
                    b2 = desc.find("|", b1 + 1)
                    b2 = len(desc) if b2 < 0 else b2
                    return float(desc[b1 + 7: b2])
    except Exception:
        pass
    try:
        import openslide  # type: ignore

        s = openslide.OpenSlide(str(f))
        return float(s.properties[openslide.PROPERTY_NAME_MPP_X])
    except Exception as e:
        raise ValueError(f"cannot determine microns per pixel of {f}") from e


def _read_full_resolution(f: Path) -> np.ndarray:
    with tifffile.TiffFile(str(f)) as tf:
        pages = [p for p in tf.pages if p.shape is not None and len(p.shape) >= 2]
        page = max(pages, key=lambda p: p.shape[0])
        im = decode_tiff(page, f)
    if im.ndim == 3 and im.shape[2] == 4:
        im = im[..., :3]
    return im


def create_downsampled_tif_images(pth, ds, subfolders) -> None:
    """Create downsampled tif images from .ndpi / .svs / .scn files.

    pth         folder with the whole-slide images
    ds          desired resolutions in microns per pixel, e.g. ``[1, 2, 10]``
    subfolders  output folder names, e.g. ``["10x", "5x", "1x"]``

    Reads the full-resolution level into memory (needs a lot of RAM, like the MATLAB code);
    when ``openslide`` is installed it is used as a fallback for files tifffile cannot read.
    """
    pth = Path(pth)
    ds = list(np.atleast_1d(ds))
    subfolders = [str(s) for s in np.atleast_1d(subfolders)]
    imlist = []
    for ext in ("ndpi", "svs", "scn"):
        if list_images(pth, (ext,)):
            imlist = ensure_image_order(pth, (ext,))
            break
    if not imlist:
        log.warning(f"no whole-slide images (.ndpi, .svs, .scn) found in {pth}")
        return
    log.info(f"downsampling to {', '.join(f'{d:g} um/px -> {s}' for d, s in zip(ds, subfolders))}")
    outpth = ensure_dir(pth / subfolders[0])
    outpthe = pth / subfolders[-1]
    ds0 = ds[0]
    prog = Progress(log, len(imlist), "downsampling")
    for f in imlist:
        prog.start(f.name)
        nmout = f.stem + ".tif"
        if (outpth / nmout).exists() and (outpthe / nmout).exists():
            prog.skip()
            continue
        mpp = get_mpp_of_image(pth, f.name)
        fx = ds0 / mpp  # shrink factor to reach ds0 um/pixel
        with timed(log, "  read full resolution"):
            try:
                imtif = _read_full_resolution(f)
            except MissingCodecError:
                raise  # the generic reader would fail the same way
            except Exception as e:
                log.debug(f"  tifffile could not read {f.name} ({e}); trying the generic reader")
                from .io import imread

                imtif = imread(f)
        log.debug(f"  {mpp:.4f} um/px, full resolution {imtif.shape[1]} x {imtif.shape[0]} px "
                  f"({imtif.nbytes / 1e9:.1f} GB in memory)")
        if fx < 1:
            log.warning(f"  {f.name} is {mpp:.3f} um/px, coarser than the requested {ds0:g} um/px: "
                        f"the {subfolders[0]} images will be upsampled")
        xx = np.ceil(np.array(imtif.shape[:2]) / fx).astype(int)
        with timed(log, "  resize and write"):
            imtif = imresize(imtif, size=xx, method="nearest")
            imwrite(outpth / nmout, imtif)
            for jj in range(1, len(ds)):
                outpth2 = ensure_dir(pth / subfolders[jj])
                imwrite(outpth2 / nmout, imresize(imtif, ds[0] / ds[jj], method="nearest"))
        prog.done(f"{subfolders[0]} image {imtif.shape[1]} x {imtif.shape[0]} px")
    prog.finish()
