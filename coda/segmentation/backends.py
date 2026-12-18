"""Segmentation backends: the model that learns the tissue classes from the annotations.

CODA's own backend is ``deeplab`` (DeepLabV3 + ResNet-50, as in the MATLAB code). Another
classifier, e.g. a random-forest pixel classifier such as APOC
(napari-accelerated-pixel-and-object-classification), can be plugged in with the same inputs and
outputs, and chosen with ``[segmentation] backend = "<name>"`` in ``coda.toml``.

Contract of a backend (see :class:`SegmentationBackend`):

* ``train(cfg)`` learns from the training tiles that CODA builds from the annotations in
  ``cfg.pthDL / "training"`` and ``cfg.pthDL / "validation"`` (``im/*.tif`` RGB tiles and
  ``label/*.tif`` uint8 labels: 1..numclass the classes, ``numclass + 1`` the black padding),
  and saves its model in ``cfg.pthDL``. It should skip training when the model already exists.
* ``classify(cfg, folder, names=None)`` classifies every image (tif/jp2/jpg) of ``folder``, or only
  those whose name (without extension) is in ``names`` (the testing sections), and writes
  ``folder / f"classification_{cfg.nm}" / "<image>.tif"``: uint8, one value per pixel, 1..numclass
  (the whitespace class is ``cfg.nwhite``), same size as the image. It should skip images already
  classified with the current model, so that an interrupted run can resume. A backend whose
  ``classify`` has no ``names`` argument classifies the whole folder when testing.

Every later step (testing, registration of the classification, volumes, cells) only uses these
files, so it works with any backend.

Registering a backend, from another package::

    # pyproject.toml of that package
    [project.entry-points."coda.segmentation_backends"]
    apoc = "my_package.coda_backend:ApocBackend"

or from Python, before running: ``coda.segmentation.backends.register_backend("apoc", ApocBackend)``.
"""
from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

log = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "coda.segmentation_backends"


@runtime_checkable
class SegmentationBackend(Protocol):
    """What CODA needs from a segmentation model (see the module documentation)."""

    name: str
    #: python packages the backend needs, shown in the error message when one is missing
    requires: tuple[str, ...]

    def train(self, cfg) -> None: ...

    def classify(self, cfg, folder, names=None) -> None: ...


class DeepLabBackend:
    """DeepLabV3 + ResNet-50 (PyTorch), CODA's default."""

    name = "deeplab"
    requires = ("torch", "torchvision")

    def train(self, cfg) -> None:
        from .model import train_deeplab

        train_deeplab(cfg.pthDL, list(range(1, cfg.numclass + 2)), cfg.sxy, cfg.classNames_with_black,
                      device=cfg.device)

    def classify(self, cfg, folder, names=None) -> None:
        from .model import deeplab_classification

        deeplab_classification(folder, cfg.pthDL, cfg.sxy, cfg.nm, cfg.cmap, cfg.nblack, cfg.nwhite,
                               device=cfg.device, names=names)


_BACKENDS: dict[str, object] = {"deeplab": DeepLabBackend}


def register_backend(name: str, backend) -> None:
    """Make a backend (class or instance) available as ``[segmentation] backend = "<name>"``."""
    _BACKENDS[name] = backend


def _entry_points() -> dict:
    from importlib.metadata import entry_points

    try:
        return {ep.name: ep for ep in entry_points(group=ENTRY_POINT_GROUP)}
    except Exception as e:  # broken installation of another package
        log.debug(f"could not list the {ENTRY_POINT_GROUP} entry points: {e}")
        return {}


def available_backends() -> list[str]:
    """Names of the backends registered here or by installed packages."""
    return sorted(set(_BACKENDS) | set(_entry_points()))


def get_backend(name: str = "deeplab"):
    """The backend called ``name``, ready to use. Raises ``ValueError`` if unknown."""
    name = (name or "deeplab").strip()
    obj = _BACKENDS.get(name)
    if obj is None:
        ep = _entry_points().get(name)
        if ep is None:
            raise ValueError(f"unknown segmentation backend '{name}' (available: "
                             f"{', '.join(available_backends())})")
        obj = ep.load()
    backend = obj() if isinstance(obj, type) else obj
    if not isinstance(backend, SegmentationBackend):
        raise ValueError(f"segmentation backend '{name}' lacks train(cfg) / classify(cfg, folder)")
    return backend


def check_requirements(backend) -> list[str]:
    """Packages the backend needs that are not installed."""
    import importlib.util

    return [m for m in getattr(backend, "requires", ()) if importlib.util.find_spec(m) is None]
