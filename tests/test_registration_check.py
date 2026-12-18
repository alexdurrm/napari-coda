import numpy as np
import pytest

from coda.imutils import make_tform, rgb2gray
from coda.io import imread, imwrite, save_mat
from coda.registration import calculate_image_registration
from coda.registration.check import section_displacement
from conftest import make_tissue_rgb


def _write(tmp_path, T, D, f=0, tiles=None, shape=(40, 60), szz=(50, 60), padall=10):
    img = tmp_path / "1x" / "S 1.tif"
    imwrite(img, np.full(shape + (3,), 200, np.uint8))
    warps = tmp_path / "warps"
    hp, wp = szz[0] + 2 * padall, szz[1] + 2 * padall
    save_mat(warps / "S 1.mat", T=T, f=f, cent=np.array([(wp - 1) / 2, (hp - 1) / 2]), szz=np.array(szz),
             padall=padall, krf=0, score=0.9)
    extra = {} if tiles is None else {"tiles": np.asarray(tiles, float), "tile_size": 25}
    save_mat(warps / "D" / "S 1.mat", D=D, Dmv=D, **extra)
    return img, warps


def test_global_translation_and_elastic_part(tmp_path):
    D = np.zeros((14, 16, 2))  # stored smaller than the padded image, like the real fields
    D[..., 0], D[..., 1] = 3.0, -2.0  # pull field: content moves by (-3, +2)
    img, warps = _write(tmp_path, make_tform(0, 10, -5), D)
    d = section_displacement(img, warps, step=10)
    assert len(d.points) == 4 * 6
    assert np.allclose(d.total, [10 - 3, -5 + 2], atol=1e-6)
    assert np.allclose(d.elastic, [-3, 2], atol=1e-6)
    assert not d.flipped and d.tiles.shape == (0, 2)


def test_rotation_flip_and_tiles(tmp_path):
    T = make_tform(90)
    img, warps = _write(tmp_path, T, np.zeros((70, 80, 2)), f=1, tiles=[[40.0, 35.0, 1.0, 1.0]])
    d = section_displacement(img, warps, step=10)
    assert d.flipped
    # the image is centred in the padded frame, whose centre is the rotation centre: the image centre stays
    centre = np.array([29.5, 19.5])
    moved = d.points + d.total
    assert np.allclose(np.linalg.norm(moved - centre, axis=1), np.linalg.norm(d.points - centre, axis=1), atol=1e-6)
    assert not np.allclose(d.total, 0)
    # tile centre at the padded-frame centre comes back to the image centre
    assert d.tiles.shape == (1, 2) and np.allclose(d.tiles[0], centre, atol=1.0)
    assert d.tile_size == 25


def test_reference_or_missing_section_has_no_displacement(tmp_path):
    img = tmp_path / "1x" / "S 1.tif"
    imwrite(img, np.full((10, 10, 3), 200, np.uint8))
    assert section_displacement(img, tmp_path / "warps") is None
    save_mat(tmp_path / "warps" / "S 1.mat", zc=0, szz=np.array([10, 10]), padall=5)
    save_mat(tmp_path / "warps" / "D" / "S 1.mat", D=np.zeros((4, 4, 2)))
    assert section_displacement(img, tmp_path / "warps") is None


def test_tissue_mask_limits_the_points(tmp_path):
    img, warps = _write(tmp_path, make_tform(0), np.zeros((14, 16, 2)))
    mask = np.zeros((40, 60), np.uint8)
    mask[:20, :30] = 1
    assert len(section_displacement(img, warps, step=10, tissue=mask).points) == 2 * 3
    imwrite(img.parent / "TA" / "S 1.tif", mask)
    assert len(section_displacement(img, warps, step=10).points) == 2 * 3


@pytest.mark.slow
def test_displacement_follows_the_tissue(tmp_path, rng):
    """After a real registration, the original pixel at p is found at p + displacement in the result."""
    base = make_tissue_rgb(rng, n=240)
    from coda.imutils import imrotate, imtranslate

    ims = [imtranslate(imrotate(base, -6, crop=True), (-9, 7), order=0, fill=245), base]
    pth = tmp_path / "1x"
    for i, im in enumerate(ims):
        imwrite(pth / f"img_{i}.tif", im)
    calculate_image_registration(pth, regE={"szE": 61, "bfE": 40, "diE": 30}, zc=2, rng=np.random.default_rng(0))
    outE = pth / "registered" / "elastic registration"
    d = section_displacement(pth / "img_0.tif", outE / "save_warps", step=6)
    assert d is not None and len(d.points) > 100 and len(d.tiles) > 0
    orig = rgb2gray(ims[0]).astype(float)
    reg = rgb2gray(imread(outE / "img_0.jpg")).astype(float)
    off = np.array([250, 250])  # same size as the common size: only the 250 px border
    q = np.round(d.points + d.total + off).astype(int)
    p = d.points.astype(int)
    a, b = orig[p[:, 1], p[:, 0]], reg[q[:, 1], q[:, 0]]
    assert np.corrcoef(a, b)[0, 1] > 0.8
    assert np.median(np.linalg.norm(d.total, axis=1)) > 3  # it did move
