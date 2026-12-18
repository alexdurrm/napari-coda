"""3D tissue volume from registered, classified images
(ports of build_tissue_volume and combine_z_projections).  Volumes are stored as ``volume.npz``."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..imutils import imcrop, select_rectangle
from ..io import ensure_dir, image_size, imread_subsampled, imwrite, list_images
from ..log import Progress

log = logging.getLogger(__name__)


def combine_z_projections(vol, nums, contrasts, cmap, axis: int = 2) -> np.ndarray:
    """RGB projection of the classes ``nums`` (1-based) of ``vol`` along ``axis`` (default z).

    ``contrasts[k-1]`` scales class k (1 = base).  Returns a float RGB image in [0, 1].
    """
    cmap = np.asarray(cmap, np.float64)
    if cmap.max() > 1:
        cmap = cmap / 255.0
    contrasts = np.asarray(contrasts, np.float64)
    shape = [s for i, s in enumerate(vol.shape) if i != axis]
    xyc = np.zeros(shape + [3])
    for k in nums:
        k = int(k)
        C = np.linspace(np.zeros(3), cmap[k - 1], 100) * contrasts[k - 1]
        C = np.minimum(C, 1)
        xy0 = (vol == k).sum(axis=axis).astype(np.float64)
        mx = xy0.max()
        if mx > 0:
            xy0 = np.round(xy0 / mx * 99).astype(int)
        else:
            xy0 = np.zeros_like(xy0, dtype=int)
        xyc += C[xy0]
    return np.clip(xyc, 0, 1)


def build_tissue_volume(pthclassifiedE, pthvolume, sk: int, nwhite: int, cmap, rr=None) -> np.ndarray:
    """Stack the registered classified images into a uint8 volume (downsampled by ``sk`` in xy).

    ``rr`` = (x, y, w, h) crop rectangle in the downsampled image; chosen interactively when None.
    Saves ``pthvolume/volume.npz`` (vol, rr, sk, imlist) and a z-projection jpg. Returns ``vol``.
    """
    pthclassifiedE = Path(pthclassifiedE)
    pthvolume = ensure_dir(pthvolume)
    imlist = list_images(pthclassifiedE, ("tif",))
    if not imlist:
        raise FileNotFoundError(f"no tif images in {pthclassifiedE}")

    if rr is None:  # choose the crop on a composite of the first, middle and last image
        ims = []
        for f in (imlist[0], imlist[len(imlist) // 2], imlist[-1]):
            im = imread_subsampled(f, sk).astype(np.int64)
            im[im == nwhite] = 0
            ims.append(im)
        im = np.stack(ims, axis=2)
        minfact = 255 // max(int(im.max()), 1)
        im = (im * minfact).astype(np.uint8)
        rr = select_rectangle(im, "select the region to keep (close the window when done)")
    rr = np.round(np.asarray(rr, np.float64)).astype(int)

    first = imcrop(imread_subsampled(imlist[0], sk), rr)
    vol = np.zeros((first.shape[0], first.shape[1], len(imlist)), dtype=np.uint8)
    log.info(f"building the tissue volume: {vol.shape[1]} x {vol.shape[0]} x {vol.shape[2]} voxels "
             f"(downsampling {sk}, crop {rr.tolist()}, {vol.nbytes / 1e9:.2f} GB)")
    prog = Progress(log, len(imlist), "stacking")
    for k, f in enumerate(imlist):
        prog.start(f.name)
        im = imcrop(imread_subsampled(f, sk), rr)
        if im.shape[:2] != vol.shape[:2]:
            log.debug(f"  section is {im.shape[1]} x {im.shape[0]} px after crop, volume plane "
                      f"{vol.shape[1]} x {vol.shape[0]}")
        h, w = min(im.shape[0], vol.shape[0]), min(im.shape[1], vol.shape[1])
        vol[:h, :w, k] = im[:h, :w]
        prog.done()
    prog.finish()

    cmap = np.asarray(cmap)
    contrast = np.ones(cmap.shape[0])
    b = np.setdiff1d(np.unique(vol), [0, nwhite])
    xyc = combine_z_projections(vol, b, contrast, cmap)
    imwrite(pthvolume / "z-projection.jpg", xyc)
    np.savez(pthvolume / "volume.npz", vol=vol, rr=rr, sk=sk, pthclassifiedE=str(pthclassifiedE),
             imlist=np.array([f.name for f in imlist]))
    counts = np.bincount(vol.ravel())
    log.info(f"volume saved to {pthvolume / 'volume.npz'}, z-projection {pthvolume / 'z-projection.jpg'}")
    log.debug("voxels per class: " + ", ".join(f"{c}: {n}" for c, n in enumerate(counts) if n))
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.imshow(xyc)
        ax.set_title("z-projection of all structures")
        ax.set_axis_off()
        plt.show(block=False)
    except Exception:
        pass
    return vol
