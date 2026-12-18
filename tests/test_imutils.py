import numpy as np
import pytest
from scipy.signal import correlate2d

from coda.imutils import (channel_mode, imresize, imrotate, imtranslate, make_tform, transform_points,
                          warp_affine, warp_displacement)
from coda.registration.piv import bpassW, bpassW_direct, calculate_transform, xcorrf2
from coda.registration.preprocess import pad_im_both2


def test_bpassW_separable_matches_direct(rng):
    im = rng.random((90, 70)) * 100
    for lnoise, lobject in ((2, 50), (1, 3)):
        assert np.allclose(bpassW(im, lnoise, lobject), bpassW_direct(im, lnoise, lobject), atol=1e-9)


def test_xcorrf2_matches_full_correlation(rng):
    a = rng.random((7, 9))
    b = rng.random((7, 9))
    assert np.allclose(xcorrf2(a, b), correlate2d(a, b, mode="full"))


def test_calculate_transform_recovers_shift(rng):
    im = np.zeros((200, 200))
    yy, xx = np.mgrid[0:200, 0:200]
    for _ in range(20):
        cx, cy = rng.uniform(40, 160, 2)
        im += np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 50)
    moved = imtranslate(im, (6, -4), order=0)
    d = calculate_transform(im, moved)
    # convention: displacement of the first image relative to the second
    assert np.allclose(d, [-6, 4], atol=0.6)


def test_warp_affine_and_transform_points_agree():
    im = np.zeros((101, 121), np.uint8)
    im[30, 40] = 255
    T = make_tform(20, 7, -3)
    cent = np.array([60.0, 50.0])
    out = warp_affine(im, T, cent)
    p = transform_points([[40, 30]], T, cent)[0]
    y, x = np.unravel_index(np.argmax(out), out.shape)
    assert abs(x - p[0]) <= 1 and abs(y - p[1]) <= 1


def test_imrotate_crop_keeps_size_and_center():
    im = np.zeros((51, 71), np.uint8)
    im[25, 35] = 9
    out = imrotate(im, 33, crop=True)
    assert out.shape == im.shape
    assert out[25, 35] == 9


def test_warp_displacement_pull_convention():
    im = np.zeros((40, 40), np.uint8)
    im[20, 25] = 7
    D = np.zeros((40, 40, 2))
    D[..., 0] = 5  # out[y, x] = im[y, x + 5]
    out = warp_displacement(im, D)
    assert out[20, 20] == 7


def test_imresize_sizes_and_nearest():
    im = (np.arange(100).reshape(10, 10) % 3).astype(np.uint8)
    assert imresize(im, 0.35).shape == (4, 4)
    big = imresize(im, 3, method="nearest")
    assert big.shape == (30, 30)
    assert set(np.unique(big)) <= {0, 1, 2}


def test_pad_im_both2_and_mode():
    im = np.full((10, 12, 3), 200, np.uint8)
    im[2:5, 3:6] = [10, 20, 30]
    assert np.allclose(channel_mode(im), [200, 200, 200])
    out = pad_im_both2(im, (20, 20), 5, (1, 2, 3))
    assert out.shape == (30, 30, 3)
    assert tuple(out[0, 0]) == (1, 2, 3)
    assert tuple(out[5 + 5, 5 + 4]) == (200, 200, 200)


def test_imrotate_crop_keeps_size_at_90_degrees():
    import numpy as np
    from coda.imutils import imrotate

    im = np.zeros((30, 50), np.uint8)
    im[10:20, 20:30] = 1
    for deg in (90, 270, -90):
        out = imrotate(im, deg, crop=True)
        assert out.shape == im.shape and out.sum() == im.sum()  # centred square stays inside
    assert imrotate(im, 90).shape == (50, 30)  # 'loose' bounding box
    assert imrotate(im, 180, crop=True).shape == im.shape


def test_calculate_transform_uniform_tile_raises_without_warning(rng):
    import warnings

    import pytest

    from coda.registration.elastic import reg_ims_ELS

    blank = np.full((60, 60), 7.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "invalid value encountered in divide"
        with pytest.raises(ValueError, match="uniform"):
            calculate_transform(rng.random((60, 60)), blank)
        X, Y, _, _ = reg_ims_ELS(blank, rng.random((60, 60)), 1)  # the elastic step: displacement 0
    assert (X, Y) == (0.0, 0.0)


def test_imresize_at_identical_to_imresize(rng):
    from coda.imutils import imresize, imresize_at

    for shape, size in (((37, 53, 2), (371, 530)), ((20, 30), (203, 299)), ((40, 40, 2), (40, 400))):
        im = rng.normal(0, 3, shape)
        full = imresize(im, size=size)
        rows = np.concatenate([rng.integers(0, size[0], 3000), [0, 1, size[0] - 1, size[0] - 2]])
        cols = np.concatenate([rng.integers(0, size[1], 3000), [size[1] - 1, 0, 1, size[1] - 2]])
        assert np.array_equal(imresize_at(im, size, rows, cols), full[rows, cols]), shape
    small = rng.integers(0, 255, (50, 60)).astype(np.uint8)  # other types and shrinking: resized
    assert np.array_equal(imresize_at(small, (20, 30), [3, 5], [7, 9]), imresize(small, size=(20, 30))[[3, 5], [7, 9]])


@pytest.mark.parametrize("shape", [(300, 410), (2300, 2100), (1500, 2900, 3)])
def test_warps_identical_to_original(rng, shape):
    """Banded, threaded warps (and the band-by-band enlargement of the displacement field) give the
    pixels of the original code (tests/reference_warp.py)."""
    import reference_warp as ref

    from coda.imutils import make_tform, warp_affine, warp_displacement

    im = rng.integers(0, 256, shape).astype(np.uint8)
    H, W = shape[:2]
    fill = [10, 20, 30] if len(shape) == 3 else 7
    T = make_tform(7.3, 12.5, -8.25)
    T[:2, :2] *= 1.02
    for order in (0, 1):
        assert np.array_equal(warp_affine(im, T, fill=fill, order=order),
                              ref.warp_affine(im, T, fill=fill, order=order)), order
    assert np.array_equal(warp_affine(im, T, cent=(5.0, 9.0), fill=fill, out_shape=(H - 7, W + 5)),
                          ref.warp_affine(im, T, cent=(5.0, 9.0), fill=fill, out_shape=(H - 7, W + 5)))
    for dshape in ((H // 9, W // 11, 2), (H, W, 2), (H // 3, W * 2, 2)):  # enlarged, same size, mixed
        D = rng.normal(0, 4, dshape)
        for scale in (1.0, 2.5):
            assert np.array_equal(warp_displacement(im, D, fill=fill, scale=scale),
                                  ref.warp_displacement(im, imresize(D, size=(H, W)) * scale, fill=fill)), \
                (dshape, scale)


def test_mode1d_large_uint8_threaded(rng):
    from coda.imutils import mode1d

    v = rng.integers(0, 256, 9_000_001).astype(np.uint8)
    v[:40000] = 3
    v[40000:80000] = 2
    c = np.bincount(v, minlength=256)
    assert mode1d(v) == int(np.argmax(c))
