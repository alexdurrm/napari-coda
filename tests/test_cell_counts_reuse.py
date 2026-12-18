"""Reusing the nuclei counted by hand on other samples for the calibration of the nuclear detection."""
import numpy as np
import pytest

from coda import cli
from coda.cells import validation as val
from coda.cells.detection import pkfnd
from coda.io import imread, imwrite, load_mat, save_mat


def _nuclei_mosaic(rng, n=160, k=40, dark=60):
    """Pink tissue with ``k`` round purple nuclei; returns (RGB, (x, y) of the nuclei)."""
    im = np.zeros((n, n, 3))
    im[:] = (225, 170, 205)
    yy, xx = np.mgrid[0:n, 0:n]
    pts = []
    while len(pts) < k:
        x, y = rng.integers(8, n - 8, 2)
        if all((x - a) ** 2 + (y - b) ** 2 > 14 ** 2 for a, b in pts):
            pts.append((x, y))
    for x, y in pts:
        m = (xx - x) ** 2 + (yy - y) ** 2 <= 16
        im[m] = (dark, dark - 20, dark + 60)
    return im.astype(np.uint8), np.array(pts, float)


def _count_folder(folder, rng, **kw):
    im, xy = _nuclei_mosaic(rng, **kw)
    imwrite(folder / val.MOSAIC, im)
    save_mat(folder / val.MANUAL, xym=xy)
    return im, xy


def test_single_count_gives_the_same_parameters_as_before(tmp_path, rng):
    """One mosaic: the optimisation is the original one (H channel of the deconvolution, blurred)."""
    from coda.cells import deconvolve_histological_images
    from coda.imutils import imgaussfilt

    folder = tmp_path / "S" / "10x" / "cell_detection_validation"
    im, xy = _count_folder(folder, rng)
    mb, sz = val.get_nuclear_detection_parameters(folder, show=False)
    # the original code: deconvolved images written to disk, then the same three scans
    deconvolve_histological_images(folder)
    imB = imgaussfilt(255 - imread(folder / "Hchannel" / "mosaic.tif"), 1).astype(np.float64)
    mb0, _, _, _, _, _ = val.calculate_optimal_vals(imB, np.arange(50, 201, 2), 11, xy)
    _, sz0, _, _, _, _ = val.calculate_optimal_vals(imB, mb0, np.arange(3, 22), xy)
    mb0, sz0, xya0, _, _, _ = val.calculate_optimal_vals(imB, np.arange(mb0 - 10, mb0 + 11), sz0, xy)
    assert (mb, sz) == (mb0, sz0)
    out = load_mat(folder / "automatic detection" / "mosaic.mat")
    assert np.array_equal(np.asarray(out["xya"]).reshape(-1, 2), np.asarray(xya0, float).reshape(-1, 2))
    assert not (folder / "automatic detection" / "all counts.tif").exists()


def test_import_counts_and_optimise_on_all(tmp_path, rng):
    a = tmp_path / "A" / "10x" / "cell_detection_validation"
    b = tmp_path / "B" / "10x" / "cell_detection_validation"
    c = tmp_path / "C" / "10x" / "cell_detection_validation"
    _count_folder(a, rng, k=30)
    _count_folder(b, rng, k=45, n=200)
    with pytest.raises(FileNotFoundError):
        val.get_nuclear_detection_parameters(c, show=False)  # nothing counted, nothing imported
    assert val.import_counts(tmp_path / "A", c) == [("A", 30)]  # a sample folder
    assert val.import_counts(b, c) == [("B", 45)]                 # or its calibration folder
    assert [n for n, _ in val.counted_mosaics(c)] == ["A", "B"]
    val.get_nuclear_detection_parameters(c, show=False)
    out = c / "automatic detection"
    assert (out / "optimized_params.mat").exists()
    allc = load_mat(out / "all counts.mat")
    assert imread(out / "all counts.tif").shape == (200, 160 + val.GAP + 200, 3)
    xym = np.asarray(allc["xym"]).reshape(-1, 2)
    xya = np.asarray(allc["xya"]).reshape(-1, 2)
    assert len(xym) == 75
    found, _, _, _ = val.cell_cell_dist(xya, xym)
    assert len(found) >= 0.9 * 75  # clear synthetic nuclei: found on both mosaics
    assert len(np.asarray(load_mat(out / "mosaic.mat")["xya"]).reshape(-1, 2)) == 0  # C has no mosaic

    # a count of C is used with the imported ones; importing C's counts into A brings B along, not A itself
    _count_folder(c, rng, k=20)
    assert [n for n, _ in val.counted_mosaics(c)] == ["this sample", "A", "B"]
    assert sorted(val.import_counts(tmp_path / "C", a)) == [("B", 45), ("C", 20)]
    val.remove_imported_counts(c, ["A"])
    assert [n for n, _ in val.counted_mosaics(c)] == ["this sample", "B"]
    val.remove_imported_counts(c)
    assert [n for n, _ in val.counted_mosaics(c)] == ["this sample"]
    with pytest.raises(FileNotFoundError):
        val.import_counts(tmp_path / "nothing here", c)


def test_detect_on_mosaic_uses_the_optimised_parameters(tmp_path, rng):
    folder = tmp_path / "S" / "10x" / "cell_detection_validation"
    im, xy = _count_folder(folder, rng)
    save_mat(folder / "automatic detection" / "optimized_params.mat", mb=120, sz=7)
    found = val.detect_on_mosaic(folder)
    assert np.array_equal(found, np.asarray(pkfnd(val._detection_image(im), 120, 7), float).reshape(-1, 2))
    assert len(val.cell_cell_dist(found, xy)[0]) >= 0.9 * len(xy)


def test_cli_calibrate_with_counts_of_other_samples(tmp_path, rng):
    other = tmp_path / "other"
    _count_folder(other / "10x" / "cell_detection_validation", rng)
    s = tmp_path / "new"
    s.mkdir()
    (s / "S 1.ndpi").write_bytes(b"")
    assert cli.main(["init", str(s)]) == 0
    assert cli.main(["cells-calibrate", str(s), "--counts-from", str(other)]) == 0  # no window opened
    params = s / "10x" / "cell_detection_validation" / "automatic detection" / "optimized_params.mat"
    assert params.exists()
