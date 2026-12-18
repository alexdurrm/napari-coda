"""3D cell volume matching the tissue volume (port of build_cell_volume)."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..imutils import imadjust, imcrop, imgaussfilt
from ..io import image_size, list_files, load_mat

log = logging.getLogger(__name__)


def build_cell_volume(pthclassifiedE, pthcoordsE, pthvolume, scale: float, nwhite: int) -> np.ndarray:
    """Create ``volcell`` (uint8 nuclear counts per voxel) the same size as ``vol`` in ``volume.npz``.

    pthclassifiedE  registered classified images (defines the image size)
    pthcoordsE      registered coordinates (``xye`` in each .mat)
    pthvolume       folder containing ``volume.npz``
    scale           classified-image / coordinate-image resolution ratio (usually 1)
    """
    pthclassifiedE = Path(pthclassifiedE)
    pthcoordsE = Path(pthcoordsE)
    pthvolume = Path(pthvolume)
    out = pthvolume / "volcell.npz"
    if out.exists():
        log.info(f"cell volume already built: {out} (delete it to build it again)")
        return np.load(out)["volcell"]

    with np.load(pthvolume / "volume.npz") as z:
        rr = np.asarray(z["rr"]).astype(int)
        sk = int(z["sk"])
        vol = z["vol"]

    files = list_files(pthcoordsE, "mat")
    if not files:
        raise FileNotFoundError(f"no registered cell coordinates (.mat) in {pthcoordsE}")
    if len(files) != vol.shape[2]:
        log.warning(f"{len(files)} sections with cells but {vol.shape[2]} in the tissue volume: "
                    "the cell and tissue volumes won't line up in z")
    log.info(f"building the cell volume from {len(files)} sections")
    H, W = image_size(pthclassifiedE / f"{files[0].stem}.tif")
    im00 = np.zeros((len(range(0, H, sk)), len(range(0, W, sk))), dtype=np.uint8)
    im0 = imcrop(im00, rr)
    volcell = np.zeros((im0.shape[0], im0.shape[1], len(files)), dtype=np.uint8)
    for k, f in enumerate(files):
        xye = np.asarray(load_mat(f)["xye"], np.float64).reshape(-1, 2)
        xye = np.round(xye / scale / sk).astype(int)
        x, y = xye[:, 0], xye[:, 1]
        kp = (x >= 0) & (y >= 0) & (x < im00.shape[1]) & (y < im00.shape[0])
        counts = np.zeros(im00.shape, dtype=np.int64)
        np.add.at(counts, (y[kp], x[kp]), 1)
        imvolcell = imcrop(np.clip(counts, 0, 255).astype(np.uint8), rr)
        h, w = min(imvolcell.shape[0], volcell.shape[0]), min(imvolcell.shape[1], volcell.shape[1])
        volcell[:h, :w, k] = imvolcell[:h, :w]
    np.savez(out, volcell=volcell)
    log.info(f"cell volume saved to {out}: {volcell.shape[1]} x {volcell.shape[0]} x {volcell.shape[2]} voxels, "
             f"{int(volcell.sum())} nuclei")
    if volcell.max() == 255:
        log.warning("some voxels hold 255+ nuclei and were clipped (uint8): use a smaller downsampling")

    try:
        import matplotlib.pyplot as plt

        mm = len(files) // 2
        tmp = imadjust(imgaussfilt(volcell[:, :, mm].astype(np.float64), 2))
        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        axes[0].imshow(vol[:, :, mm], cmap="gray")
        axes[0].imshow(tmp, cmap="magma", alpha=0.5)
        axes[0].set_title("centre section: tissue + cells")
        a = volcell.astype(np.float64).sum(axis=2)
        a = imadjust(imgaussfilt(a / max(a.max(), 1), 2))
        b = (vol != nwhite).sum(axis=2).astype(np.float64)
        b = b / max(b.max(), 1)
        axes[1].imshow(np.stack([a, b, a], axis=2))
        axes[1].set_title("z-projection: cells (magenta) vs tissue (green)")
        for ax in axes:
            ax.set_axis_off()
        fig.savefig(pthvolume / "volcell_check.png", dpi=150, bbox_inches="tight")
        plt.show(block=False)
    except Exception:
        pass
    return volcell
