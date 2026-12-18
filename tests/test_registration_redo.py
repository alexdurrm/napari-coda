"""Per-section fixes of the registration and new registration of some sections (coda register --redo)."""
import numpy as np
import pytest

from coda.cli import main
from coda.io import imread, imwrite, list_files, load_mat, save_mat, write_order_file
from coda.project import Sample, write_config_template
from coda.registration import (RegistrationSettingsError, calculate_image_registration, reset_registration,
                               sections_to_redo)
from coda.registration.pipeline import _parse_fixes, describe_fixes
from conftest import make_tissue_rgb

STEMS = ["S 1", "S 2", "S 3", "S 4", "S 5"]  # reference: S 3 (middle)


def test_parse_fixes_checks_names_and_targets():
    fx = _parse_fixes({"s 5.tif": {"onto": "S 3", "flip": 1, "rotation": 180, "elastic": False}}, STEMS, 2)
    assert fx == {4: {"onto": 2, "flip": True, "rotation": 180.0, "elastic": False}}
    assert describe_fixes(fx[4], STEMS) == "onto S 3, flip, rotation 180, no elastic"
    assert _parse_fixes({"S 1": {"onto": "S 2"}}, STEMS, 2) == {0: {"onto": 1}}
    for bad, msg in (({"S 9": {"flip": True}}, "unknown section"),
                     ({"S 1": {"angle": 3}}, "unknown fix angle"),
                     ({"S 3": {"flip": True}}, "reference section"),
                     ({"S 1": {"onto": "S 4"}}, "between it and the reference"),   # other side
                     ({"S 4": {"onto": "S 5"}}, "between it and the reference"),   # farther away
                     ({"S 4": {"onto": "S 9"}}, "not a section")):
        with pytest.raises(RegistrationSettingsError, match=msg):
            _parse_fixes(bad, STEMS, 2)
    assert _parse_fixes({"S 3": {}}, STEMS, 2) == {}


def _fake_registration(tmp_path):
    """A sample with the files of a registration of 5 sections (reference S 3)."""
    s = tmp_path / "sample"
    reg = s / "1x"
    outG = reg / "registered"
    outE = outG / "elastic registration"
    for i, st in enumerate(STEMS):
        imwrite(reg / f"{st}.tif", np.full((8, 8, 3), 200, np.uint8))
        imwrite(reg / "TA" / f"{st}.tif", np.ones((8, 8), np.uint8))
        for folder in (outG, outE, outE / "check"):
            imwrite(folder / f"{st}.jpg", np.full((8, 8, 3), 200, np.uint8))
        if i == 2:
            save_mat(outE / "save_warps" / f"{st}.mat", zc=2, szz=np.array([8, 8]), padall=2)
        else:
            save_mat(outE / "save_warps" / f"{st}.mat", T=np.eye(3), f=0, cent=np.zeros(2), krf=2, score=0.9)
        save_mat(outE / "save_warps" / "D" / f"{st}.mat", D=np.zeros((4, 4, 2)))
        imwrite(s / "10x" / "registeredE" / f"{st}.tif", np.zeros((4, 4), np.uint8))
    write_order_file(s, [f"{st}.tif" for st in STEMS])
    return s


def test_sections_to_redo_go_outwards_from_the_reference(tmp_path):
    reg = _fake_registration(tmp_path) / "1x"
    assert sections_to_redo(reg, ["S 4"]) == ["S 4", "S 5"]
    assert sections_to_redo(reg, ["s 2.tif", "S 5"]) == ["S 1", "S 2", "S 5"]
    with pytest.raises(RegistrationSettingsError, match="reference"):
        sections_to_redo(reg, ["S 3"])
    with pytest.raises(RegistrationSettingsError, match="unknown section"):
        sections_to_redo(reg, ["S 7"])


def test_reset_moves_results_to_a_backup(tmp_path):
    s = _fake_registration(tmp_path)
    reg = s / "1x"
    done = reset_registration(reg, ["S 4"], root=s, registered_dirs=[s / "10x" / "registeredE"],
                              backup=s / "bk")
    assert done == ["S 4", "S 5"]
    warps = reg / "registered" / "elastic registration" / "save_warps"
    assert sorted(f.stem for f in list_files(warps / "D", "mat")) == ["S 1", "S 2", "S 3"]
    assert sorted(f.stem for f in list_files(s / "10x" / "registeredE", "tif")) == ["S 1", "S 2", "S 3"]
    assert (s / "bk" / "1x" / "registered" / "elastic registration" / "save_warps" / "D" / "S 5.mat").exists()
    assert (s / "bk" / "10x" / "registeredE" / "S 4.tif").exists()
    assert (reg / "TA" / "S 4.tif").exists() and (reg / "S 4.tif").exists()  # inputs kept


def test_registration_fixes_in_coda_toml(tmp_path):
    pytest.importorskip("tomlkit")
    write_config_template(tmp_path)
    smp = Sample(tmp_path)
    assert smp.registration_fixes == {}
    smp.set_registration_fixes("MT12MG4L 12", {"onto": "MT12MG4L 8", "rotation": 180})
    smp.set_registration_fixes("MT12MG4L 14", {"elastic": False})
    assert smp.registration_fixes == {"MT12MG4L 12": {"onto": "MT12MG4L 8", "rotation": 180},
                                      "MT12MG4L 14": {"elastic": False}}
    text = (tmp_path / "coda.toml").read_text(encoding="utf-8")
    assert '[registration.sections."MT12MG4L 12"]' in text and "# elastic registration: tile size" in text
    assert smp.section("segmentation")["name"] == "model1" and smp.section("registration")["tile"] == 251
    smp.set_registration_fixes("MT12MG4L 12", None)
    smp.set_registration_fixes("MT12MG4L 14", {})
    assert smp.registration_fixes == {} and "sections" not in smp.section("registration")


def test_cli_redo_errors(tmp_path, capsys):
    s = _fake_registration(tmp_path)
    write_config_template(s)
    assert main(["register", str(s), "--redo", "S 3", "--no-log-file", "--no-color"]) == 2
    assert "reference section" in capsys.readouterr().out
    assert (s / "1x" / "registered" / "elastic registration" / "save_warps" / "D" / "S 4.mat").exists()


@pytest.mark.slow
def test_redo_with_fixes_end_to_end(tmp_path, rng):
    """Register 3 sections, then redo the last one with fixes: only it is calculated again."""
    from coda.imutils import imrotate, imtranslate

    base = make_tissue_rgb(rng, n=200)
    ims = [imtranslate(imrotate(base, -5, crop=True), (-6, 4), order=0, fill=245), base,
           imtranslate(imrotate(base, 4, crop=True), (5, -3), order=0, fill=245)]
    reg = tmp_path / "1x"
    for i, im in enumerate(ims):
        imwrite(reg / f"img_{i}.tif", im)
    regE = {"szE": 61, "bfE": 40, "diE": 30}
    calculate_image_registration(reg, regE=regE, zc=2, rng=np.random.default_rng(0))
    warps = reg / "registered" / "elastic registration" / "save_warps"
    before = {st: load_mat(warps / "D" / f"{st}.mat")["D"] for st in ("img_0", "img_2")}
    assert np.abs(before["img_2"]).max() > 0

    assert reset_registration(reg, ["img_2"], backup=tmp_path / "bk") == ["img_2"]
    calculate_image_registration(reg, regE=regE, zc=2, rng=np.random.default_rng(0),
                                 fixes={"img_2": {"onto": "img_1", "rotation": 0, "flip": False, "elastic": False}})
    assert np.array_equal(load_mat(warps / "D" / "img_0.mat")["D"], before["img_0"])  # untouched
    after = load_mat(warps / "img_2.mat")
    assert int(after["f"]) == 0 and int(after["krf"]) == 1
    assert np.abs(load_mat(warps / "D" / "img_2.mat")["D"]).max() == 0  # no elastic part
    assert float(after["score"]) > 0.8


def test_redo_follows_sections_registered_across_the_reference(tmp_path):
    s = _fake_registration(tmp_path)
    warps = s / "1x" / "registered" / "elastic registration" / "save_warps"
    # S 4 (first section after the reference) was registered onto S 2, on the other side
    save_mat(warps / "S 4.mat", T=np.eye(3), f=0, cent=np.zeros(2), krf=1, score=0.9)
    assert sections_to_redo(s / "1x", ["S 2"]) == ["S 1", "S 2", "S 4", "S 5"]
    assert sections_to_redo(s / "1x", ["S 1"]) == ["S 1"]


def test_search_angles_around_orientations():
    from coda.registration.global_reg import DEFAULT_ANGLES, search_angles

    assert search_angles() == list(dict.fromkeys(DEFAULT_ANGLES))
    upright = search_angles([0])
    assert all(abs(a) <= 7 for a in upright) and len(upright) < len(DEFAULT_ANGLES) / 2
    assert {177, 183, -7, 7} <= set(search_angles([0, 180])) and not any(80 < a < 100 for a in search_angles([0, 180]))
    assert search_angles([45]) == [45.0]
    with pytest.raises(ValueError):
        search_angles([])


def test_tissue_mask_check_and_save(tmp_path, caplog):
    from coda.registration import check_tissue_masks, save_tissue_mask

    names = []
    for i, frac in enumerate([0.10, 0.11, 0.33, 0.10, 0.09]):
        m = np.zeros((100, 100), np.uint8)
        m.flat[: int(frac * m.size)] = 1
        imwrite(tmp_path / "TA" / f"S {i}.tif", m)
        names.append(f"S {i}.tif")
    assert check_tissue_masks(tmp_path, names) == ["S 2.tif"]
    assert "S 2.tif covers 33.0%" in caplog.text
    fixed = np.zeros((100, 100), np.uint8)
    fixed[:10] = 1
    save_tissue_mask(tmp_path, "S 2", fixed, backup=tmp_path / "bk")
    assert (tmp_path / "bk" / "S 2.tif").exists()
    assert check_tissue_masks(tmp_path, names) == []


def test_mask_stats_threshold_and_redo(tmp_path):
    from coda.registration import calculate_tissue_ws, reset_tissue_masks, tissue_mask_stats

    im = np.full((60, 60, 3), 240, np.uint8)
    im[10:30, 10:30] = (190, 140, 190)   # tissue
    im[40:50, 40:50] = (225, 225, 225)   # faint smudge: 15 from the background
    imwrite(tmp_path / "A.tif", im)
    calculate_tissue_ws(tmp_path)
    low = (imread(tmp_path / "TA" / "A.tif") > 0).sum()
    stats = tissue_mask_stats(tmp_path, ["A.tif", "B.tif"])
    assert stats[0]["fraction"] == low / 3600 and stats[1]["fraction"] is None and not stats[0]["odd"]
    assert reset_tissue_masks(tmp_path, ["a"], tmp_path / "bk") == ["A"]  # case-insensitive, no extension
    assert (tmp_path / "bk" / "A.tif").exists() and not (tmp_path / "TA" / "A.tif").exists()
    calculate_tissue_ws(tmp_path, threshold=20)
    high = (imread(tmp_path / "TA" / "A.tif") > 0).sum()
    assert high < low  # the smudge is no longer tissue


def test_cli_masks_redo(tmp_path, caplog):
    from coda import cli

    s = tmp_path / "S"
    im = np.full((60, 60, 3), 240, np.uint8)
    im[10:30, 10:30] = (190, 140, 190)
    for n in ("S 1", "S 2"):
        imwrite(s / "1x" / f"{n}.tif", im)
    cli.main(["init", str(s)])
    (s / "coda.toml").write_text((s / "coda.toml").read_text(encoding="utf-8")
                                 .replace('folders = ["10x", "5x", "1x"]', 'folders = ["1x"]')
                                 .replace("resolutions = [1, 2, 10]", "resolutions = [10]"), encoding="utf-8")
    assert cli.main(["masks", str(s), "--skip-downsample"]) in (0, None)
    assert (s / "1x" / "TA" / "S 1.tif").exists()
    assert cli.main(["masks", str(s), "--skip-downsample", "--redo", "S 2"]) in (0, None)
    assert list((s / "registration_backup").rglob("S 2.tif")) and (s / "1x" / "TA" / "S 2.tif").exists()
    assert cli.main(["masks", str(s), "--skip-downsample", "--redo", "nope"]) not in (0, None)
