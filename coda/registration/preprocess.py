"""Padding and grey-scale preprocessing for registration (pad_im_both2, preprocessing)."""
from __future__ import annotations

import numpy as np

from ..imutils import channel_mode, im2uint8, imcomplement, imgaussfilt, rgb2gray


def pad_im_both2(im, sz, ext: int = 0, fillval=None) -> np.ndarray:
    """Centre-pad ``im`` to size ``sz`` (H, W) plus ``ext`` pixels on every side."""
    im = np.asarray(im)
    if fillval is None:
        fillval = channel_mode(im)
    fillval = np.atleast_1d(np.asarray(fillval, np.float64))
    szim = np.array([sz[0] - im.shape[0], sz[1] - im.shape[1]], dtype=int)
    szA = np.floor(szim / 2).astype(int)
    szB = szim - szA + ext
    szA = szA + ext
    szA = np.maximum(szA, 0)
    szB = np.maximum(szB, 0)
    if im.ndim == 3:
        if fillval.size == 1:
            fillval = np.repeat(fillval, im.shape[2])
        chans = []
        for c in range(im.shape[2]):
            chans.append(np.pad(im[..., c], ((szA[0], szB[0]), (szA[1], szB[1])), mode="constant",
                                constant_values=fillval[c].astype(im.dtype) if np.issubdtype(im.dtype, np.integer) else fillval[c]))
        return np.stack(chans, axis=2)
    fv = fillval[0]
    if np.issubdtype(im.dtype, np.integer):
        fv = im.dtype.type(fv)
    return np.pad(im, ((szA[0], szB[0]), (szA[1], szB[1])), mode="constant", constant_values=fv)


def preprocessing(im, TA, szz, padall, IHC: int = 0):
    """Pad, mask and complement a histology image for registration.

    Returns ``(im, impg, TA, fillval)`` where ``impg`` is the blurred, complemented grey image
    with non-tissue set to zero and ``TA`` a boolean tissue mask.
    """
    im = np.asarray(im)
    TA = np.asarray(TA)
    fillval = channel_mode(im)
    if IHC == 5:
        fillval = np.zeros_like(fillval)
    if padall is not None:
        im = pad_im_both2(im, szz, padall, fillval)
        if TA.shape[0] != im.shape[0] or TA.shape[1] != im.shape[1]:
            TA = pad_im_both2(TA, szz, padall, 0)
    TA = TA > 0
    if im.dtype != np.uint8:
        im = im2uint8(im)

    if IHC == 2:  # IF image
        impg = rgb2gray(im)
        TA = np.ones(im.shape[:2], bool)
    elif IHC == 5:  # keep non-tissue intensity
        impg = imcomplement(rgb2gray(im))
    elif im.ndim == 3:
        imp = im.copy()
        imp[~TA] = 255
        impg = imcomplement(rgb2gray(imp))
    else:
        imp = im.copy()
        imp[~TA] = 255
        impg = imcomplement(imp)
    impg = imgaussfilt(impg, 2)
    return im, impg, TA, fillval
