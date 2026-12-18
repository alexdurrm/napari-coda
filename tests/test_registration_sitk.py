"""Registration method "simpleitk": CODA's global search, then SimpleITK (coda.registration.sitk_reg)."""
import numpy as np
import pytest
from scipy import ndimage

from coda.imutils import corr2, imrotate, imtranslate, rgb2gray, warp_displacement
from coda.io import imread, imwrite, list_files, load_mat
from coda.registration import calculate_image_registration
from coda.registration.pipeline import RegistrationSettingsError
from coda.registration.preprocess import pad_im_both2, preprocessing
from conftest import make_tissue_rgb

sitk_reg = pytest.importorskip("coda.registration.sitk_reg")
pytest.importorskip("SimpleITK")


def _grey(im):
    TA = (im.mean(axis=2) < 235).astype(np.uint8)
    _, g, TA, _ = preprocessing(im, TA, np.array(im.shape[:2]), None)
    return g, TA


def test_recovers_a_known_deformation_as_a_pull_field(rng):
    """A smooth known deformation is found, in CODA's convention: the reference at p shows the moving
    image at p + D(p) (the field warp_displacement and the rest of the pipeline use)."""
    ref = make_tissue_rgb(rng, n=300)
    yy, xx = np.mgrid[0:300, 0:300].astype(float)
    Dtrue = np.stack([4 + 3 * np.sin(yy / 60), -3 + 2 * np.cos(xx / 50)], axis=2)
    mv = np.stack([ndimage.map_coordinates(ref[..., c].astype(float), [yy - Dtrue[..., 1], xx - Dtrue[..., 0]],
                                           order=1, cval=245) for c in range(3)], 2).astype(np.uint8)
    gr, TAr = _grey(ref)
    gm, TAm = _grey(mv)
    D, info = sitk_reg.sitk_registration(gr, gm, TAr, TAm, grid=50)
    assert D.shape == (300, 300, 2) and info["kept"]
    err = np.hypot(*(D - Dtrue)[TAr].T)
    assert np.median(err) < 1.0  # displacement of ~7 px found within a pixel
    assert info["overlap_after"] > info["overlap_before"]
    w = warp_displacement(gm, D, order=1).astype(float)
    assert corr2(w[TAr], gr[TAr].astype(float)) > 0.99 > corr2(gm[TAr].astype(float), gr[TAr].astype(float))
    D2, _ = sitk_reg.sitk_registration(gr, gm, TAr, TAm, grid=50)
    assert np.abs(D - D2).max() < 0.01  # fixed seed: the same result, up to thread summation order


def test_field_stored_at_one_fifth_above_2000_px():
    assert sitk_reg._field_size((2141, 2706)) == (pytest.approx(np.array([428, 541])), 5.0)
    assert sitk_reg._field_size((800, 600))[1] == 1.0


def test_result_lowering_the_overlap_is_not_kept(rng, monkeypatch):
    ref = make_tissue_rgb(rng, n=200)
    gr, TAr = _grey(ref)
    monkeypatch.setattr(sitk_reg, "_overlap", lambda a, b, calls=[]: calls.append(1) or (0.9 if len(calls) == 1 else 0.5))
    D, info = sitk_reg.sitk_registration(gr, gr, TAr, TAr, grid=50)
    assert not info["kept"] and not D.any()  # global registration only


def test_pipeline_with_simpleitk_method(tmp_path, rng):
    base = make_tissue_rgb(rng, n=240)
    ims = [imtranslate(imrotate(base, -4, crop=True), (-6, 5), order=0, fill=245),
           base,
           imtranslate(imrotate(base, 5, crop=True), (8, -4), order=0, fill=245)]
    pth = tmp_path / "1x"
    for i, im in enumerate(ims):
        imwrite(pth / f"img_{i:02d}.tif", im)
    calculate_image_registration(pth, method="simpleitk", sitk={"grid": 60}, rng=np.random.default_rng(0))
    outE = pth / "registered" / "elastic registration"
    assert len(list_files(outE, "jpg")) == 3 and len(list_files(outE / "save_warps" / "D", "mat")) == 3
    ref = rgb2gray(imread(outE / "img_01.jpg")).astype(float)
    for i in (0, 2):
        reg = rgb2gray(imread(outE / f"img_{i:02d}.jpg")).astype(float)
        unreg = rgb2gray(pad_im_both2(ims[i], (240, 240), 250, 245)).astype(float)
        m = ref < 200
        assert corr2(reg[m], ref[m]) > max(corr2(unreg[m], ref[m]), 0.85)
        d = load_mat(outE / "save_warps" / "D" / f"img_{i:02d}.mat")
        assert np.asarray(d["D"]).shape == np.asarray(d["Dmv"]).shape  # same files as the coda method


def test_unknown_method_is_refused(tmp_path, rng):
    pth = tmp_path / "1x"
    imwrite(pth / "a.tif", make_tissue_rgb(rng, n=100))
    with pytest.raises(RegistrationSettingsError, match="method"):
        calculate_image_registration(pth, method="elastix")
