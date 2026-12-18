"""The optimised tile building and bounding-box cutting must give exactly the tiles of the original
(MATLAB-port) code, kept in reference_tiles.py, with the same random seed."""
import numpy as np
import pytest

import reference_tiles as ref
from coda.io import imread, imwrite, list_files
from coda.segmentation import annotations as ann
from coda.segmentation import tiles


def _annotation_tiles(folder, rng, n=12, nclass=4):
    """Bounding-box tiles like save_annotation_bounding_boxes writes: im/0000k.tif and label/0000k.tif."""
    paths, numann = [], []
    for k in range(1, n + 1):
        h, w = int(rng.integers(30, 260)), int(rng.integers(30, 260))
        im = rng.integers(60, 240, (h, w, 3)).astype(np.uint8)
        lab = np.zeros((h, w), np.uint8)
        c = int(rng.integers(1, nclass + 1)) if k > nclass else k   # every class at least once
        yy, xx = np.ogrid[:h, :w]
        lab[((yy - h / 2) / (h / 2.2)) ** 2 + ((xx - w / 2) / (w / 2.2)) ** 2 < 1] = c
        if k % 3 == 0:  # a second class inside
            lab[h // 3: h // 2, w // 3: w // 2] = c % nclass + 1
        if k == n:      # a tiny one (like a rare class)
            lab[:] = 0
            lab[2:9, 2:9] = nclass
        imwrite(folder / "im" / f"{k:05d}.tif", im)
        imwrite(folder / "label" / f"{k:05d}.tif", lab)
        paths.append(folder / "im" / f"{k:05d}.tif")
        numann.append(np.bincount(lab.ravel(), minlength=nclass + 1)[1:])
    return paths, np.array(numann)


def _files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


@pytest.mark.slow  # about 100 s per seed, mostly the original code
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_build_model_tiles_identical_to_original(tmp_path, seed):
    rng = np.random.default_rng(100 + seed)
    ctlist, numann0 = _annotation_tiles(tmp_path / "bb", rng)
    names = ["a", "b", "c", "d", "black"]
    old, new = tmp_path / "old", tmp_path / "new"
    ref.build_model_tiles(old, names, 5, 200, numann0, ctlist, 2, 1, rng=np.random.default_rng(seed), stile=1000)
    tiles.build_model_tiles(new, names, 5, 200, numann0, ctlist, 2, 1, rng=np.random.default_rng(seed),
                            stile=1000)
    assert _files(old) == _files(new)
    n_tiles = len(list_files(old / "training" / "im", "tif"))
    assert n_tiles == 2 * 25 and len(list_files(old / "validation" / "im", "tif")) == 25
    fractions = {}
    for which, root in (("old", old), ("new", new)):
        counts = np.zeros(6, np.int64)
        for f in list_files(root / "training" / "label", "tif"):
            counts += np.bincount(imread(f).ravel(), minlength=6)
        fractions[which] = counts / counts.sum()
    assert np.array_equal(fractions["old"], fractions["new"])  # same per-class pixel fractions
    assert fractions["new"][1:5].min() > 0                   # every class is in the tiles
    for f in _files(old):
        if f.endswith(".tif") or f.endswith(".jpg"):
            assert np.array_equal(imread(old / f), imread(new / f)), f


def test_combine_returns_identical_bookkeeping(tmp_path):
    rng = np.random.default_rng(7)
    ctlist, numann0 = _annotation_tiles(tmp_path / "bb", rng, n=8)
    perc = np.stack([(numann0 > 0).astype(float)] * 2, axis=2)
    a = ref.combine_tiles_density_shuffle(numann0, numann0.copy(), perc, ctlist, 5, tmp_path / "o", "training", 200,
                                          stile=800, rng=np.random.default_rng(3))
    b = tiles.combine_tiles_density_shuffle(numann0, numann0.copy(), perc, ctlist, 5, tmp_path / "n", "training",
                                            200, stile=800, rng=np.random.default_rng(3))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_random_augmentation_uint8_matches_float_and_original(rng):
    im = rng.integers(0, 256, (90, 70, 3)).astype(np.uint8)
    lab = (rng.random((90, 70)) < 0.5).astype(np.uint8) * 2
    for flags in ((True, True, True, True, False), (True, True, False, False, False), (False, True, True, False, True)):
        a = ref.random_augmentation(im.astype(float), lab.astype(float), *flags, rng=np.random.default_rng(5))
        b = tiles.random_augmentation(im, lab, *flags, rng=np.random.default_rng(5))
        c = tiles.random_augmentation(im.astype(float), lab.astype(float), *flags, rng=np.random.default_rng(5))
        for x, y, z in zip(a, b, c):
            assert np.array_equal(x, y) and np.array_equal(x, z)


def test_farthest_points_match_scipy(rng):
    import cv2

    for trial in range(30):
        occ = np.zeros((300, 260), np.uint8)
        for _ in range(int(rng.integers(0, 12))):
            cv2.circle(occ, (int(rng.integers(0, 260)), int(rng.integers(0, 300))), int(rng.integers(2, 40)), 1, -1)
        near = cv2.dilate(occ, tiles._DISK51, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        assert np.array_equal(tiles._farthest_points(occ), tiles._farthest_points_scipy(near)), trial
        assert np.array_equal(tiles._dilate_occupancy(occ), near)
    sym = np.zeros((301, 301), np.uint8)
    sym[150, 150] = 1  # four equally far corners: a tie, decided by scipy as before
    near = cv2.dilate(sym, tiles._DISK51, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    assert np.array_equal(tiles._farthest_points(sym), tiles._farthest_points_scipy(near))
    assert len(tiles._farthest_points(sym)) == 4


def test_bounding_boxes_identical_to_original(tmp_path, rng):
    lab = np.zeros((400, 500), np.uint8)
    lab[20:120, 30:200] = 1
    lab[50:70, 60:90] = 0                 # a hole
    lab[150:300, 250:480] = 2
    lab[200:220, 300:320] = 3
    lab[350:360, 10:20] = 4               # too small (< 300 px): dropped
    lab[100:115, 205:215] = 3             # close to the first one: merged by the closing
    im = rng.integers(0, 256, (400, 500, 3)).astype(np.uint8)
    out = {}
    for which, fn in (("old", ref.save_annotation_bounding_boxes), ("new", ann.save_annotation_bounding_boxes)):
        folder = tmp_path / which
        imwrite(folder / "view_annotations.tif", lab)
        out[which] = fn(im, folder, "m", 4)
    assert np.array_equal(out["old"][0], out["new"][0]) and len(out["new"][1]) == 2
    for f in _files(tmp_path / "old" / "m_boundbox"):
        assert np.array_equal(imread(tmp_path / "old" / "m_boundbox" / f), imread(tmp_path / "new" / "m_boundbox" / f))


def test_farthest_points_exact_ties_and_incremental_update(rng):
    import cv2

    for trial in range(40):  # many ties: symmetric shapes on a grid
        n = int(rng.integers(120, 260))
        occ = np.zeros((n, n), np.uint8)
        c = n // 2
        for _ in range(int(rng.integers(1, 5))):
            dy, dx = int(rng.integers(-30, 31)), int(rng.integers(-30, 31))
            for sy, sx in ((1, 1), (1, -1), (-1, 1), (-1, -1)):  # mirrored: equal distances
                cv2.circle(occ, (c + sx * dx, c + sy * dy), int(rng.integers(1, 8)), 1, -1)
        near = tiles._dilate_occupancy(occ)
        assert np.array_equal(tiles._farthest_points(occ, near), tiles._farthest_points_scipy(near)), trial
    occ = np.zeros((300, 280), np.uint8)
    near = np.zeros_like(occ)
    for _ in range(30):  # pasting boxes one by one: the incremental update equals a full dilation
        i0, j0 = int(rng.integers(0, 290)), int(rng.integers(0, 270))
        i1, j1 = i0 + int(rng.integers(1, 40)), j0 + int(rng.integers(1, 40))
        occ[i0:i1, j0:j1] = rng.random((len(range(*slice(i0, i1).indices(300))),
                                         len(range(*slice(j0, j1).indices(280))))) < 0.5
        tiles._update_near(near, occ, i0, min(i1, 300), j0, min(j1, 280))
        assert np.array_equal(near, tiles._dilate_occupancy(occ))


def test_farthest_points_full_and_empty_grids():
    full = np.ones((80, 90), np.uint8)
    near = tiles._dilate_occupancy(full)
    assert np.array_equal(tiles._farthest_points(full), tiles._farthest_points_scipy(near))
    empty = np.zeros((80, 90), np.uint8)
    assert np.array_equal(tiles._farthest_points(empty), tiles._farthest_points_scipy(empty))
    edge = np.zeros((80, 90), np.uint8)
    edge[40, 45] = 1  # everything within 25 points except the 20-point border band: largest distance 0
    near = tiles._dilate_occupancy(edge)
    assert np.array_equal(tiles._farthest_points(edge), tiles._farthest_points_scipy(near))
