"""The OpenCV binary morphology must give exactly the pixels of the skimage / scipy versions."""
import numpy as np
import pytest

from coda import imutils as iu


def _random_masks(rng):
    for shape in ((1, 1), (3, 50), (64, 64), (97, 131), (300, 211)):
        for density in (0.02, 0.3, 0.7):
            bw = rng.random(shape) < density
            yield bw
    bw = np.zeros((120, 150), bool)
    bw[0:40, 0:30] = True          # touching the borders
    bw[60:100, 70:140] = True
    bw[75:85, 90:100] = False      # a hole
    yield bw


@pytest.mark.parametrize("r", [1, 2, 4, 10, 16])
def test_morphology_matches_skimage(rng, r):
    fp = iu.disk(r)
    for bw in _random_masks(rng):
        if r >= min(bw.shape):  # footprint larger than the image: skimage is used (and is not even
            continue            # repeatable there: it gives different results from call to call)
        assert np.array_equal(iu.imclose(bw, fp), iu._sk_imclose(bw, fp))
        assert np.array_equal(iu.imopen(bw, fp), iu._sk_imopen(bw, fp))
        assert np.array_equal(iu.imdilate(bw, fp), iu._sk_imdilate(bw, fp))
        assert np.array_equal(iu.imerode(bw, fp), iu._sk_imerode(bw, fp))


def test_fill_holes_and_area_open_match(rng):
    for bw in _random_masks(rng):
        assert np.array_equal(iu.imfill_holes(bw), iu._ndi_fill_holes(bw))
        for n in (1, 2, 5, 30, 300):
            assert np.array_equal(iu.bwareaopen(bw, n), iu._sk_bwareaopen(bw, n))


def test_non_disk_footprints_use_skimage(rng):
    fp = np.ones((2, 3), bool)                    # even: skimage
    bw = rng.random((40, 40)) < 0.3
    assert np.array_equal(iu.imdilate(bw, fp), iu._sk_imdilate(bw, fp))
    fp = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 0]], bool)  # asymmetric: skimage
    assert np.array_equal(iu.imclose(bw, fp), iu._sk_imclose(bw, fp))
