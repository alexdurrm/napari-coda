"""SAMPLE/results: the final outputs in one folder, opened by napari's own readers."""
import numpy as np
import pytest
import scipy.io as sio

from coda.io import save_mat
from coda.project import Sample, write_config_template
from coda.results import export_results
from coda.volume import build_cell_volume
from coda.io import imwrite


def _sample(tmp_path):
    rng = np.random.default_rng(0)
    s = tmp_path / "sample"
    names = ["S 1", "S 2", "S 10"]
    s.mkdir()
    write_config_template(s)
    sample = Sample(s)
    reg = sample.classified / "registeredE"
    coords = sample.images / "Hchannel" / "cell_coords" / "cell_coordinates_registered"
    H, W, sk = 200, 240, 4
    for n in names:
        imwrite(reg / f"{n}.tif", np.ones((H, W), np.uint8))
        xy = np.column_stack([rng.uniform(0, W - 1, 300), rng.uniform(0, H - 1, 300)])
        save_mat(coords / f"{n}.mat", xye=xy)
    rr = np.array([5, 8, 40, 30])  # crop (x, y, w, h) of the downsampled image
    vol = rng.integers(1, 5, (31, 41, 3), dtype=np.uint8)
    sample.volume.mkdir(parents=True, exist_ok=True)
    np.savez(sample.volume / "volume.npz", vol=vol, rr=rr, sk=sk, imlist=np.array([f"{n}.tif" for n in names]))
    build_cell_volume(reg, coords, sample.volume, 1, sample.nwhite)
    return sample, vol


def test_results_folder_opens_in_napari(tmp_path, make_napari_viewer):
    sample, vol = _sample(tmp_path)
    out = export_results(sample)
    assert out == sample.path / "results"
    assert {p.name for p in out.iterdir()} == {"tissue_volume.npy", "cell_volume.npy", "README.txt",
                                               "cell_coordinates_registered.mat", "cell_coordinates_registered.csv"}

    viewer = make_napari_viewer()
    tissue = viewer.open(out / "tissue_volume.npy", plugin="napari")[0]
    cells = viewer.open(out / "cell_volume.npy", plugin="napari")[0]
    points = viewer.open(out / "cell_coordinates_registered.csv", plugin="napari")[0]
    assert tissue._type_string == "image" and cells._type_string == "image" and points._type_string == "points"
    assert np.array_equal(np.asarray(tissue.data), np.moveaxis(vol, 2, 0))  # (z, y, x)
    volcell = np.asarray(cells.data)
    assert volcell.shape == tissue.data.shape
    # the points lie on the voxels the cell volume counts: same nuclei, same grid
    zyx = np.round(np.asarray(points.data)).astype(int)
    counts = np.zeros_like(volcell, dtype=np.int64)
    np.add.at(counts, tuple(zyx.T), 1)
    assert len(zyx) == volcell.sum() and np.array_equal(counts, volcell)

    m = sio.loadmat(out / "cell_coordinates_registered.mat")
    assert m["xyz"].shape == (900, 3) and m["in_volume"].sum() == len(zyx)
    assert [str(np.squeeze(s)) for s in m["sections"].ravel()] == ["S 1", "S 2", "S 10"]
    assert "Voxel size (z, y, x)" in (out / "README.txt").read_text(encoding="utf-8")


def test_cli_export(tmp_path):
    from coda.cli import main

    sample, _ = _sample(tmp_path)
    main(["export", str(sample.path)])
    assert (sample.path / "results" / "cell_volume.npy").exists()
