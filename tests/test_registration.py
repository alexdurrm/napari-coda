import numpy as np
import pytest

from coda.imutils import corr2, imresize, imrotate, imtranslate, rgb2gray
from coda.io import imread, imwrite, list_files, load_mat, save_mat
from coda.registration import (apply_image_registration, calculate_image_registration, find_tissue_area,
                               register_cell_coordinates)
from coda.registration.elastic import invert_D, make_final_grids
from coda.registration.global_reg import calculate_global_reg
from coda.registration.preprocess import pad_im_both2
from conftest import make_tissue_rgb


def test_find_tissue_area(rng):
    im = make_tissue_rgb(rng)
    TA, fillval = find_tissue_area(im)
    assert TA.dtype == np.uint8
    assert 0.2 < TA.mean() < 0.6
    assert np.allclose(fillval, [245, 245, 245])


def test_calculate_global_reg_recovers_rigid_motion(rng):
    ref = 255 - rgb2gray(make_tissue_rgb(rng)).astype(np.float64)
    ref[ref < 12] = 0
    ref = ref.astype(np.uint8)
    mov = imtranslate(imrotate(ref, 6, crop=True), (10, -8), order=0)
    a = ref > 0
    before = corr2(mov[a], ref[a])
    imout, T, cent, f, Rout = calculate_global_reg(ref, mov, 2, 5, 0)
    after = corr2(imout[a], ref[a])
    assert f == 0
    assert after > 0.95 and after > before
    assert Rout > 0.9


def test_make_final_grids_and_invert_D():
    xgg0 = np.full((5, 6), -5000.0)
    ygg0 = np.full((5, 6), -5000.0)
    xgg0[1:4, 1:5] = 3.0
    ygg0[1:4, 1:5] = -2.0
    x = np.repeat(np.arange(6) * 20 + 30, 5).astype(float)
    y = np.tile(np.arange(5) * 20 + 30, 6).astype(float)
    D, xgg, ygg, xk, yk = make_final_grids(xgg0, ygg0, 20, x, y, (120, 140))
    assert D.shape == (120, 140, 2)
    assert abs(D[60, 70, 0] - 3) < 0.5 and abs(D[60, 70, 1] + 2) < 0.5
    Dinv = invert_D(D)
    assert abs(Dinv[60, 70, 0] + 3) < 0.6 and abs(Dinv[60, 70, 1] - 2) < 0.6


@pytest.mark.slow
def test_registration_pipeline_end_to_end(tmp_path, rng):
    """Three synthetic sections -> calculate, apply at 2x, register coordinates."""
    base = make_tissue_rgb(rng, n=240)
    ims = [imtranslate(imrotate(base, -4, crop=True), (-6, 5), order=0, fill=245),
           base,
           imtranslate(imrotate(base, 5, crop=True), (8, -4), order=0, fill=245)]
    pth = tmp_path / "1x"
    for i, im in enumerate(ims):
        imwrite(pth / f"img_{i:02d}.tif", im)
    regE = {"szE": 61, "bfE": 40, "diE": 30}
    calculate_image_registration(pth, IHC=0, regE=regE, rng=np.random.default_rng(0))

    outE = pth / "registered" / "elastic registration"
    assert len(list_files(outE, "jpg")) == 3
    warps = outE / "save_warps"
    assert len(list_files(warps, "mat")) == 3 and len(list_files(warps / "D", "mat")) == 3
    ref = rgb2gray(imread(outE / "img_01.jpg")).astype(float)
    for i in (0, 2):
        reg = rgb2gray(imread(outE / f"img_{i:02d}.jpg")).astype(float)
        unreg = rgb2gray(pad_im_both2(ims[i], (240, 240), 250, 245)).astype(float)
        m = ref < 200
        assert corr2(reg[m], ref[m]) > corr2(unreg[m], ref[m])
        assert corr2(reg[m], ref[m]) > 0.85

    # apply to 2x images
    pth2 = tmp_path / "2x"
    for i, im in enumerate(ims):
        imwrite(pth2 / f"img_{i:02d}.tif", imresize(im, 2, method="nearest"))
    apply_image_registration(pth2, warps, 2)
    out2 = pth2 / "registeredE"
    assert len(list_files(out2, "tif")) == 3
    reg2 = imread(out2 / "img_00.tif")
    szz = np.asarray(load_mat(warps / "img_00.mat")["szz"])
    assert reg2.shape[:2] == tuple((szz + 2 * 250) * 2)

    # register coordinates: dark pixels of the 2x moving image
    pthc = tmp_path / "coords"
    for i, im in enumerate(ims):
        g = rgb2gray(imresize(im, 2, method="nearest"))
        ys, xs = np.nonzero(g < 120)
        sel = rng.permutation(len(xs))[:200]
        save_mat(pthc / f"img_{i:02d}.mat", xy=np.column_stack([xs[sel], ys[sel]]).astype(float))
    register_cell_coordinates(pth, pthc, 2)
    outc = pthc / "cell_coordinates_registered"
    assert len(list_files(outc, "mat")) == 3
    d = load_mat(outc / "img_00.mat")
    xye = np.asarray(d["xye"]).reshape(-1, 2)
    assert xye.shape[0] > 150
    # registered coordinates should land on dark tissue of the registered 2x image
    reg2g = rgb2gray(reg2)
    pp = np.round(xye).astype(int)
    inb = (pp[:, 0] >= 0) & (pp[:, 1] >= 0) & (pp[:, 0] < reg2g.shape[1]) & (pp[:, 1] < reg2g.shape[0])
    vals = reg2g[pp[inb, 1], pp[inb, 0]]
    assert (vals < 200).mean() > 0.8

    # identical to the original code (frozen in reference_coordinates.py), in one process or several
    import shutil

    import reference_coordinates

    outs = {"pool": outc}
    for which in ("original", "one process"):
        folder = tmp_path / f"coords {which}"
        folder.mkdir()
        for f in list_files(pthc, "mat"):
            shutil.copy2(f, folder / f.name)
        if which == "original":
            reference_coordinates.register_cell_coordinates(pth, folder, 2)
        else:
            register_cell_coordinates(pth, folder, 2, workers=1)
        outs[which] = folder / "cell_coordinates_registered"
    for f in list_files(outs["original"], "mat"):
        a = load_mat(f)
        for which in ("one process", "pool"):
            b = load_mat(outs[which] / f.name)
            for key in ("xy", "xyr", "xye"):
                assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), (which, f.name, key)
    assert any(not np.array_equal(np.asarray(load_mat(f)["xye"]), np.asarray(load_mat(f)["xyr"]))
               for f in list_files(outs["original"], "mat"))  # the elastic step did move cells
