import numpy as np
import pytest

from coda.cells import calculate_optimal_vals, cell_cell_dist, colordeconv_log10, pkfnd
from coda.cells.deconvolution import CVS_HE
from coda.io import imwrite, load_mat, save_mat
from coda.visium.register import _get_corner_pts, _spot_counts, _try_four_rotations
from coda.volume import build_cell_volume, build_tissue_volume, combine_z_projections


def _peaks_image(rng, n=200, npk=30):
    im = np.zeros((n, n))
    pts = rng.integers(15, n - 15, (npk, 2))
    yy, xx = np.mgrid[0:n, 0:n]
    for x, y in pts:
        im += 150 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 8)
    return im, pts


def test_pkfnd_finds_synthetic_nuclei(rng):
    im, pts = _peaks_image(rng)
    xy = pkfnd(im, 50, 5)
    assert 0.8 * len(pts) <= len(xy) <= len(pts) + 2
    xmatch, _, xman, _ = cell_cell_dist(xy, pts, 3)
    assert xman.shape[0] <= 0.2 * len(pts)


def test_cell_cell_dist_matching():
    a = np.array([[0, 0], [10, 10], [50, 50]])
    b = np.array([[1, 1], [11, 9], [100, 100]])
    xmatch, anomatch, bnomatch, _ = cell_cell_dist(a, b, 5)
    assert xmatch.shape[0] == 2 and anomatch.tolist() == [[50, 50]] and bnomatch.tolist() == [[100, 100]]


def test_calculate_optimal_vals(rng):
    im, pts = _peaks_image(rng)
    mb, sz, xya, TP, FP, FN = calculate_optimal_vals(im, np.arange(20, 140, 20), 5, pts)
    assert TP > 0.7 and 20 <= mb < 140 and sz == 5


def test_colordeconv_separates_stains():
    im = np.zeros((2, 2, 3), np.uint8)
    im[0, 0] = [255, 255, 255]           # background
    im[0, 1] = [80, 60, 160]             # hematoxylin-ish (blue/purple)
    im[1, 0] = [230, 120, 160]           # eosin-ish (pink)
    chgi, imH, imE, imbg, imboth = colordeconv_log10(im, CVS_HE)
    H, E = chgi[0], chgi[1]
    assert H[0, 1] > H[1, 0] and E[1, 0] > E[0, 1]
    assert imH[0, 0] > 250 and imH[0, 1] < imH[1, 0]


def test_volumes(tmp_path):
    pthc = tmp_path / "classified"
    for k in range(4):
        im = np.full((100, 120), 5, np.uint8)  # 5 = whitespace
        im[20:60, 30:90] = 1 + (k % 2)
        imwrite(pthc / f"s_{k}.tif", im)
    cmap = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [0, 0, 0], [255, 255, 255]])
    vol = build_tissue_volume(pthc, tmp_path / "vol", 2, 5, cmap, rr=(5, 5, 50, 40))
    assert vol.shape == (41, 51, 4) and set(np.unique(vol)) == {1, 2, 5}
    xyc = combine_z_projections(vol, [1, 2], np.ones(5), cmap)
    assert xyc.shape == (41, 51, 3) and xyc.max() <= 1
    pthcoords = tmp_path / "coordsE"
    for k in range(4):
        save_mat(pthcoords / f"s_{k}.mat", xye=np.array([[40.0, 30.0], [41.0, 31.0], [500.0, 500.0]]))
    volcell = build_cell_volume(pthc, pthcoords, tmp_path / "vol", 1, 5)
    assert volcell.shape == vol.shape
    assert volcell[:, :, 0].sum() == 2 and volcell[15 - 5, 20 - 5, 0] == 1


def test_visium_fiducial_alignment():
    imF = np.zeros((400, 400), bool)
    for (r, c) in [(40, 40), (40, 340), (340, 40), (340, 340), (40, 190), (190, 40)]:
        imF[r - 6: r + 7, c - 6: c + 7] = True
    imV = imF[::2, ::2].copy()
    rrV, rrC, scale, ang = _try_four_rotations(imV, imF)
    assert abs(scale - 2) < 0.05 and ang == 0
    rr, dist = _get_corner_pts(imF)
    assert abs(dist - np.hypot(300, 300)) < 3
    imC = np.zeros((400, 400), np.uint8)
    imC[100:120, 100:120] = 3
    out = _spot_counts(np.array([110]), np.array([110]), 5, imC, 3)
    assert out.shape == (1, 3) and out[0, 2] > 0 and out[0, 0] == 0


def test_mosaic_from_given_regions(tmp_path, rng):
    from coda.cells.validation import make_cell_detection_mosaic
    from coda.io import imwrite

    hr, lr = tmp_path / "10x", tmp_path / "1x"
    for name in ("a", "b"):
        im = rng.integers(0, 255, (100, 120, 3), dtype=np.uint8)
        imwrite(hr / f"{name}.tif", im)
        imwrite(lr / f"{name}.tif", im[::10, ::10])
    mosaic = make_cell_detection_mosaic(hr, lr, num=1, sxy=5, regions=[("b.tif", 3, 4)])
    from coda.io import imread

    assert mosaic.shape == (11, 11, 3)
    assert np.array_equal(mosaic, imread(hr / "b.tif")[35:46, 25:36])  # centre (x=30, y=40) at 10x
    with pytest.raises(ValueError):
        make_cell_detection_mosaic(hr, lr, num=2, sxy=5, regions=[("a.tif", 1, 1)])


@pytest.mark.parametrize("stain", ["HE", pytest.param("IHC", marks=pytest.mark.slow)])
def test_stain_channels_identical_to_colordeconv_for_every_colour(stain):
    """The lookup tables give, for each of the 2**24 colours, what colordeconv_log10 computes."""
    from coda.cells import deconvolution as d

    cvs = d.CVS_HE if stain == "HE" else d.CVS_IHC
    allc = d._all_colours()
    _, h0, e0, _, _ = d.colordeconv_log10(allc, cvs)
    h1, e1 = d.stain_channels(allc, cvs, rows=1000)  # several bands, the last one partial
    assert np.array_equal(h0, h1) and np.array_equal(e0, e1)


def test_stain_channels_grey_and_float_images(rng):
    from coda.cells import deconvolution as d

    grey = rng.integers(0, 256, (37, 23)).astype(np.uint8)
    flt = rng.integers(0, 256, (20, 30, 3)).astype(np.float64)
    for im in (grey, flt):
        _, h0, e0, _, _ = d.colordeconv_log10(im, d.CVS_HE)
        h1, e1 = d.stain_channels(im, d.CVS_HE)
        assert np.array_equal(h0, h1) and np.array_equal(e0, e1)


def _haematoxylin_like(rng, h=2300, w=2100):
    """A large (> 4 Mpx: banded code) H channel with nuclei, a zero border (outside the scan) and ties."""
    im = np.full((h, w), 230, np.float64)
    yy, xx = np.mgrid[0:h, 0:w]
    for x, y in rng.integers(5, [w - 5, h - 5], (2500, 2)):
        r0, r1, c0, c1 = max(y - 6, 0), y + 7, max(x - 6, 0), x + 7
        im[r0:r1, c0:c1] -= 120 * np.exp(-((xx[r0:r1, c0:c1] - x) ** 2 + (yy[r0:r1, c0:c1] - y) ** 2) / 6)
    im += rng.normal(0, 4, im.shape)
    im = np.clip(np.round(im), 0, 255).astype(np.uint8)
    im[:40] = 0
    im[:, -25:] = 0
    im[1000:1010, 500:600] = 120  # plateaus: equal neighbours
    return im


def test_nuclear_detection_identical_to_original(tmp_path, rng):
    import reference_detection as ref

    from coda.cells import cell_detection

    imH = _haematoxylin_like(rng)
    found = []
    for mb, sz in ((60, 3), (90, 6), (90, 11), (200, 5), (60, None)):
        if sz is None:
            imB = ref.imgaussfilt(255 - imH, 1)
            assert np.array_equal(pkfnd(imB, mb), ref.pkfnd(imB, mb))
            continue
        ref_xy = ref.detect(imH, mb, sz)
        folder = tmp_path / f"H {mb} {sz}"
        imwrite(folder / "s.tif", imH)
        save_mat(folder / "p" / "optimized_params.mat", mb=mb, sz=sz)
        cell_detection(folder, folder / "p")
        xy = np.asarray(load_mat(folder / "cell_coords" / "s.mat")["xy"]).reshape(-1, 2)
        assert np.array_equal(xy, ref_xy), (mb, sz)
        found.append(len(xy))
        assert np.array_equal(pkfnd(ref.imgaussfilt(255 - imH, 1).astype(float), mb, sz),
                              pkfnd(ref.imgaussfilt(255 - imH, 1), mb, sz))  # float or uint8: same peaks
    assert min(found[:3]) > 1000 and found[3] < found[0]  # nuclei found; fewer with a high threshold


def test_banded_gaussian_identical(rng):
    import reference_detection as ref

    from coda.imutils import imgaussfilt

    for im in (rng.integers(0, 256, (2500, 1700)).astype(np.uint8),
               rng.normal(0, 1, (2100, 2000)),
               rng.integers(0, 256, (1300, 1700, 3)).astype(np.uint8)):
        for sigma in (1, 2.5):
            assert np.array_equal(imgaussfilt(im, sigma), ref.imgaussfilt(im, sigma)), (im.shape, sigma)
