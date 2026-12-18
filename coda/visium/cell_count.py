"""Nuclear detection on the Visium H&E image (port of HE_cell_count_visium)."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..cells.detection import pkfnd
from ..imutils import imgaussfilt
from ..io import ensure_dir, imread, imwrite, list_images, save_mat
from ..log import Progress

log = logging.getLogger(__name__)


def HE_cell_count_visium(pth, min_brightness: float = 70, size: int = 7) -> None:
    """Detect nuclei on the blue-minus-red channel of every tif in ``pth``.

    Writes ``pth/cell_coords/<image>.mat`` (``xy``) and a binary mask tif with one pixel per nucleus.
    """
    pth = Path(pth)
    outpth = ensure_dir(pth / "cell_coords")
    imlist = list_images(pth, ("tif",))
    if not imlist:
        log.warning(f"no tif images in {pth}")
    prog = Progress(log, len(imlist), "Visium nuclear detection")
    for f in imlist:
        prog.start(f.name)
        if (outpth / f"{f.stem}.mat").exists():
            prog.skip()
            continue
        imH = imread(f).astype(np.float64)
        tmp = imH[..., 2] - imH[..., 0]
        tmp = imgaussfilt(tmp, 1)
        xy = pkfnd(tmp, min_brightness, size)
        save_mat(outpth / f"{f.stem}.mat", xy=xy)
        imout = np.zeros(tmp.shape, dtype=np.uint8)
        imout[xy[:, 1], xy[:, 0]] = 1
        imwrite(outpth / f.name, imout)
        prog.done(f"{len(xy)} nuclei")
    prog.finish()
