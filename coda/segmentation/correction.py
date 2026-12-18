"""Hand correction of a classified section (Segmentation tab, 'Correct')."""
from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np

from ..io import ensure_dir, imread, imwrite

log = logging.getLogger(__name__)


def save_classification(classified, stem: str, labels, backup=None) -> Path:
    """Replace the classified image ``classified/<stem>.tif`` (corrected by hand).

    The previous classification is moved to ``backup`` (a folder) if given. Its registered copy
    (``classified/registeredE/<stem>.tif``) is out of date: it is moved there too (as
    ``registeredE/<stem>.tif``), so that the Volume step registers the corrected section again.

    The new file is newer than the model, so classifying again with the same model keeps it; a new
    model (new training) classifies the section again.
    """
    classified = Path(classified)
    out = classified / f"{stem}.tif"
    labels = np.asarray(labels)
    if out.exists():
        old = imread(out)
        if old.shape[:2] != labels.shape[:2]:
            raise ValueError(f"the corrected classification of {stem} is {labels.shape[1]} x {labels.shape[0]} px, "
                             f"the classified image {old.shape[1]} x {old.shape[0]}")
        changed = int((old != labels).sum())
    else:
        changed = int(labels.size)
    registered = classified / "registeredE" / f"{stem}.tif"
    if backup is not None:
        backup = Path(backup)
        if out.exists():
            shutil.move(str(out), str(ensure_dir(backup) / out.name))
        if registered.exists():
            shutil.move(str(registered), str(ensure_dir(backup / "registeredE") / registered.name))
        log.info(f"previous classification of {stem} moved to {backup}")
    elif registered.exists():
        registered.unlink()
    imwrite(out, labels.astype(np.uint8))
    log.info(f"classification of {stem} saved ({changed} pixels changed): {out}")
    return out
