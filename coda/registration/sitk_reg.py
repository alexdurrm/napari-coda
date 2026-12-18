"""Second registration method: CODA's global search, then SimpleITK (``method = "simpleitk"``).

The rotation / flip / shift search of CODA (:func:`coda.registration.global_reg.calculate_global_reg`)
is kept: it finds the right starting position even for sections turned by 90-180° or flipped, where a
local optimiser would get lost. On the globally registered pair, SimpleITK then

1. refines the rigid alignment (angle + shift, Mattes mutual information, coarse to fine), and
2. adds a smooth B-spline deformation (control points every ``grid`` pixels, L-BFGS-B).

Both corrections are returned together as one displacement field, in the same form as CODA's elastic
registration (pull field, x then y, in pixels of the registration images, stored at 1/5 resolution for
images larger than 2000 px). Everything after it (cumulated fields, registered images, cell coordinates,
volume) is therefore unchanged.

A result that lowers the tissue overlap of the pair is not kept (the global registration alone is used,
with a warning): a safety net against an optimiser that diverges on a damaged section.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger("coda.registration")

DEFAULTS = {"grid": 100, "iterations": 100}
SEED = 1  # random metric sampling, fixed: the same images give the same result (to ~0.001 px: SimpleITK's
          # threads sum in varying order; with SetGlobalDefaultNumberOfThreads(1) it is exact but ~2x slower)
# coarse to fine, down to half resolution: the field is smooth, full resolution doubles the time for the
# same result (tissue overlap 0.934 instead of 0.941 on a 2141 x 2706 section, 30 s instead of 67 s)
SHRINK, SMOOTH = [8, 4, 2], [4.0, 2.0, 1.0]
SAMPLING = 0.1  # fraction of the pixels used by the metric at each iteration


def available() -> bool:
    try:
        import SimpleITK  # noqa: F401
    except ImportError:
        return False
    return True


def _field_size(shape) -> tuple[np.ndarray, float]:
    """Size and pixel spacing of the stored field (CODA's convention: 1/5 resolution above 2000 px)."""
    szim = np.array(shape[:2])
    if szim.max() > 2000:
        return np.round(szim / 5).astype(int), 5.0
    return szim.astype(int), 1.0


def _overlap(TArf, TAmv) -> float:
    a, b = np.asarray(TArf, bool), np.asarray(TAmv, bool)
    n = a.sum() + b.sum()
    return float(2 * (a & b).sum() / n) if n else 0.0


def sitk_registration(imrf, immv, TArf, TAmv, grid: int = DEFAULTS["grid"],
                      iterations: int = DEFAULTS["iterations"]) -> tuple[np.ndarray, dict]:
    """Rigid refinement + B-spline registration of ``immv`` onto ``imrf`` (globally registered grey images,
    tissue bright and background 0, see :func:`coda.registration.preprocess.preprocessing`).

    Returns ``(D, info)``: the pull displacement field (CODA's elastic field convention) and
    ``info`` = ``{"angle", "shift", "overlap_before", "overlap_after", "kept"}``.
    """
    import SimpleITK as sitk
    from scipy import ndimage

    from ..imutils import warp_displacement

    imrf = np.asarray(imrf, np.float32)
    immv = np.asarray(immv, np.float32)
    H, W = imrf.shape[:2]
    # only the box around the tissue of both sections is registered (not the padding and background);
    # the cropped reference keeps its position (origin), so coordinates are those of the whole image
    rows, cols = np.nonzero(np.asarray(TArf, bool) | np.asarray(TAmv, bool))
    if rows.size == 0:
        size, _ = _field_size((H, W))
        return np.zeros((size[0], size[1], 2)), {"angle": 0.0, "shift": (0.0, 0.0), "overlap_before": 0.0,
                                                 "overlap_after": 0.0, "kept": False}
    m = int(grid)
    r0, r1 = max(rows.min() - m, 0), min(rows.max() + m + 1, H)
    c0, c1 = max(cols.min() - m, 0), min(cols.max() + m + 1, W)
    fixed = sitk.GetImageFromArray(imrf[r0:r1, c0:c1])
    fixed.SetOrigin((float(c0), float(r0)))
    moving = sitk.GetImageFromArray(immv)
    # the metric is computed on (a margin around) the tissue of the reference only
    region = ndimage.binary_dilation(np.asarray(TArf, bool)[r0:r1, c0:c1], iterations=10)
    mask = sitk.GetImageFromArray(region.astype(np.uint8))
    mask.CopyInformation(fixed)

    def method(shrink, smooth):
        reg = sitk.ImageRegistrationMethod()
        reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
        reg.SetMetricSamplingStrategy(reg.RANDOM)
        reg.SetMetricSamplingPercentage(SAMPLING, SEED)
        reg.SetMetricFixedMask(mask)
        reg.SetInterpolator(sitk.sitkLinear)
        reg.SetShrinkFactorsPerLevel(shrink)
        reg.SetSmoothingSigmasPerLevel(smooth)
        reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        return reg

    # 1. rigid refinement, around the image centre, from the global registration (identity)
    rigid = sitk.Euler2DTransform()
    rigid.SetCenter(((c0 + c1 - 1) / 2.0, (r0 + r1 - 1) / 2.0))
    reg = method(SHRINK, SMOOTH)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=1e-3, numberOfIterations=200,
                                                 relaxationFactor=0.5)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetInitialTransform(rigid, inPlace=True)
    reg.Execute(fixed, moving)
    angle = float(np.degrees(rigid.GetAngle()))
    shift = tuple(float(v) for v in rigid.GetTranslation())

    # 2. B-spline deformation on top of it
    mesh = [max(1, int(round((c1 - c0) / grid))), max(1, int(round((r1 - r0) / grid)))]
    bspline = sitk.BSplineTransformInitializer(fixed, mesh, 3)  # no deformation outside the box
    reg = method(SHRINK, SMOOTH)
    reg.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-5, numberOfIterations=int(iterations),
                             maximumNumberOfCorrections=5, maximumNumberOfFunctionEvaluations=1000)
    reg.SetMovingInitialTransform(rigid)
    reg.SetInitialTransform(bspline, inPlace=True)
    reg.Execute(fixed, moving)

    # 3. both as one pull field: a reference point p shows the moving image at T(p) = p + D(p)
    both = sitk.CompositeTransform([rigid, bspline])
    size, step = _field_size((H, W))
    origin = (step - 1) / 2.0  # pixel centres of a 1/step image, as imresize enlarges it back
    field = sitk.TransformToDisplacementField(both, sitk.sitkVectorFloat64, [int(size[1]), int(size[0])],
                                              [origin, origin], [step, step])
    D = sitk.GetArrayFromImage(field).astype(np.float64)  # (h, w, 2): dx, dy

    before = _overlap(TArf, TAmv)
    after = _overlap(TArf, warp_displacement(np.asarray(TAmv, np.uint8), D) > 0)
    kept = after >= before - 0.01
    if not kept:
        D = np.zeros_like(D)
    return D, {"angle": angle, "shift": shift, "overlap_before": before, "overlap_after": after, "kept": kept}
