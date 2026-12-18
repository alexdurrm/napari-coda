"""End-to-end segmentation workflow (port of the train_image_segmentation scripts)."""
from __future__ import annotations

import inspect
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from ..log import format_duration
from .annotations import LABELS_DIR, annotation_sources, load_annotation_loop
from .backends import check_requirements, get_backend
from .evaluation import test_model_performance
from .tiles import build_model_tiles

log = logging.getLogger(__name__)


@dataclass
class SegmentationConfig:
    """Everything the MATLAB script asked the user to define at the top of the file.

    pth          folder with the training annotations: ImageScope .xml files and/or label images in
                 ``labels/`` (see :mod:`coda.segmentation.annotations`)
    pthtest      folder with the testing annotations (same formats)
    pthim        folder with the tif images matching the training XMLs
    pthtestim    folder with the tif images matching the testing XMLs
    pthclassify  folder with the images to classify after training
    umpix        microns per pixel of the tif images (annotations are stored in microns)
    nm           model name, e.g. the training date
    sxy          tile size seen by the model
    ntrain       number of large training images to build (5-20)
    nvalidate    number of large validation images (default round(ntrain/5))

    annotation_whitespace  per XML layer: 0 remove whitespace, 1 keep only whitespace, 2 keep both
    add_whitespace_to      (class receiving removed whitespace, class receiving removed tissue)
    nesting_order          layer dominance, from bottom to top
    combine_classes        new class number for every XML layer (same number merges layers)
    classNames             name of every final class (no spaces, use '_')
    cmap                   M x 3 uint8 RGB colour per final class
    """
    pth: Path
    pthtest: Path
    pthim: Path
    pthtestim: Path
    pthclassify: Path
    nm: str
    annotation_whitespace: Sequence[int]
    add_whitespace_to: Sequence[int]
    nesting_order: Sequence[int]
    combine_classes: Sequence[int]
    classNames: Sequence[str]
    cmap: np.ndarray
    umpix: float = 1.0
    sxy: int = 700
    ntrain: int = 15
    nvalidate: int | None = None
    stile: int = 10000
    seed: int | None = None
    device: str | None = None
    backend: str = "deeplab"
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self):
        for name in ("pth", "pthtest", "pthim", "pthtestim", "pthclassify"):
            setattr(self, name, Path(getattr(self, name)))
        self.cmap = np.asarray(self.cmap, dtype=np.uint8)
        if self.nvalidate is None:
            self.nvalidate = max(round(self.ntrain / 5), 1)
        self._rng = np.random.default_rng(self.seed)

    # derived quantities ("don't change these" in the MATLAB script)
    @property
    def WS(self):
        return (list(self.annotation_whitespace), list(self.add_whitespace_to),
                list(self.nesting_order), list(self.combine_classes))

    @property
    def numclass(self) -> int:
        return int(max(self.nesting_order))

    @property
    def nblack(self) -> int:
        return self.numclass + 1

    @property
    def nwhite(self) -> int:
        return int(self.combine_classes[int(self.add_whitespace_to[0]) - 1])

    @property
    def classNames_with_black(self) -> list[str]:
        return list(self.classNames) + ["black"]

    @property
    def pthDL(self) -> Path:
        return self.pth / self.nm


def archive_model(pthDL) -> Path | None:
    """Move a trained model folder (the model and its training tiles) to ``<name>_backup_<date-time>``,
    so that the next run builds new tiles from the current annotations and trains again.

    Returns the backup folder, or None if there was nothing to move. The classified images are
    redone automatically, as they are older than the new model.
    """
    pthDL = Path(pthDL)
    if not pthDL.is_dir() or not any(pthDL.iterdir()):
        return None
    out = pthDL.with_name(f"{pthDL.name}_backup_{time.strftime('%Y-%m-%d_%H%M%S')}")
    pthDL.rename(out)
    log.info(f"previous model and training tiles moved to {out}")
    return out


def _classify(backend, cfg, folder, names=None) -> None:
    """``backend.classify``, restricted to ``names`` when the backend supports it."""
    if names is not None and "names" in inspect.signature(backend.classify).parameters:
        backend.classify(cfg, folder, names=names)
    else:
        backend.classify(cfg, folder)


def train_image_segmentation(cfg: SegmentationConfig, do_train: bool = True, do_test: bool = True,
                             do_classify: bool = True) -> None:
    """Load annotations, build tiles, train, test and classify (the MATLAB script, step by step)."""
    backend = get_backend(cfg.backend)
    missing = check_requirements(backend) if (do_train or do_test or do_classify) else []
    if missing:
        raise ModuleNotFoundError(f"the '{backend.name}' segmentation backend needs {', '.join(missing)}: "
                                  f"pip install {' '.join(missing)}")
    WS = cfg.WS
    numclass, nblack, nwhite = cfg.numclass, cfg.nblack, cfg.nwhite
    classNames = cfg.classNames_with_black
    t_start = time.time()

    stages = []
    if do_train:
        stages += ["loading the training annotations", "building the training tiles", "training the model"]
    if do_test:
        stages += ["testing the model on the testing annotations"]
    if do_classify:
        stages += [f"classifying the images of {cfg.pthclassify}"]
    counter = iter(range(1, len(stages) + 1))

    def stage(name: str) -> None:
        log.info(f"== segmentation step {next(counter)}/{len(stages)}: {name}")

    log.info(f"segmentation model '{cfg.nm}': {numclass} classes ({', '.join(cfg.classNames)}), "
             f"tiles of {cfg.sxy} px at {cfg.umpix:g} um/px, model folder {cfg.pthDL}, backend {backend.name}")
    log.info("steps: " + "; ".join(stages))

    if do_train:
        # load and format the annotations of each image
        stage(stages[0])
        ctlist, numann0 = load_annotation_loop(cfg.pth, cfg.pthim, WS, cfg.umpix, cfg.nm, numclass, cfg.cmap,
                                               class_names=cfg.classNames)
        if not ctlist:
            raise RuntimeError(f"no usable annotations in {cfg.pth} (are the .xml files, or the label images in "
                               f"{cfg.pth / LABELS_DIR}, named like the images in {cfg.pthim}?)")
        per_class = np.asarray(numann0).sum(axis=0)
        log.info("annotated pixels per class: " + ", ".join(
            f"{n} {int(c):,}" for n, c in zip(cfg.classNames, per_class)))
        empty = [n for n, c in zip(cfg.classNames, per_class) if c == 0]
        if empty:
            log.warning("no annotations for class(es) " + ", ".join(empty)
                        + ": check the annotation layers and combine_classes / nesting_order")

        # make training tiles for the model
        stage(stages[1])
        build_model_tiles(cfg.pthDL, classNames, nblack, cfg.sxy, numann0, ctlist, cfg.ntrain, cfg.nvalidate,
                          rng=cfg._rng, stile=cfg.stile)

        # build model
        stage(stages[2])
        backend.train(cfg)

    # test model
    if do_test:
        stage(f"testing the model on the testing annotations ({cfg.pthtest})")
        test_names = sorted(annotation_sources(cfg.pthtest))
        if not test_names:
            log.warning(f"no testing annotations in {cfg.pthtest}: the model can't be evaluated")
        else:
            log.info(f"testing sections: {', '.join(test_names)}")
            load_annotation_loop(cfg.pthtest, cfg.pthtestim, WS, cfg.umpix, cfg.nm, numclass, cfg.cmap,
                                 class_names=cfg.classNames)
            _classify(backend, cfg, cfg.pthtestim, names=test_names)
            pthclassifytest = cfg.pthtestim / f"classification_{cfg.nm}"
            test_model_performance(cfg.pthtest / "data", pthclassifytest, nwhite, nblack, classNames, rng=cfg._rng)

    # classify new images using the trained model
    if do_classify:
        stage(stages[-1])
        _classify(backend, cfg, cfg.pthclassify)
    log.info(f"segmentation finished in {format_duration(time.time() - t_start)}")
