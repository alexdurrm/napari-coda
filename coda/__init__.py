"""CODA: 3D reconstruction of serially sectioned histology (Python port).

Python conversion of the MATLAB CODA pipeline (Kiemen et al., Nature Methods 2022,
code version 'update 12-13-2023' plus the Visium integration scripts of 05-07-2024).

Sub-packages
------------
coda.downsample     create downsampled tif images from whole-slide files
coda.registration   tissue masks, global + elastic serial registration, coordinate registration
coda.segmentation   ImageScope XML annotations -> training tiles -> DeepLabV3 model -> classification
coda.cells          colour deconvolution, nuclear detection, detection-parameter optimisation
coda.volume         3D tissue and cell volumes, z-projections
coda.visium         CODA <-> 10x Visium integration

Conventions
-----------
* All pixel coordinates are 0-based (x = column, y = row).
* Class labels in label images are 1-based (0 = unlabelled), exactly as in MATLAB.
* Registration data are written as .mat files (scipy.io) holding plain arrays; the
  MATLAB ``affine2d`` object is replaced by its 3x3 matrix ``T`` (row-vector convention,
  ``[x y 1] @ T``), applied about the centre point ``cent``.
"""

__version__ = "0.1.0"

from .log import setup_logging  # noqa: E402,F401
