import pytest

from coda import cli


def _sample(tmp_path, names=("S 2.ndpi", "S 1.ndpi", "S 10.ndpi")):
    for n in names:
        (tmp_path / n).write_bytes(b"")
    return tmp_path


def test_help_lists_steps(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for step in ("init", "masks", "register", "segment", "volume", "cells-calibrate", "cells", "visium-register"):
        assert step in out


def test_init_writes_config_and_order(tmp_path, capsys):
    s = _sample(tmp_path)
    assert cli.main(["init", str(s)]) == 0
    assert (s / cli.CONFIG_FILE).is_file()
    assert (s / "image_order.txt").read_text(encoding="utf-8").splitlines()[-3:] == ["S 1.ndpi", "S 2.ndpi", "S 10.ndpi"]
    assert cli.main(["init", str(s)]) == 2  # refuses to overwrite
    assert "already exists" in capsys.readouterr().out
    assert cli.main(["init", str(s), "--force"]) == 0


def test_template_settings_and_derived_paths(tmp_path):
    s = _sample(tmp_path)
    cli.main(["init", str(s)])
    smp = cli.Sample(s)
    assert smp.reg_images == s.resolve() / "1x"
    assert smp.images == s.resolve() / "10x"
    assert smp.scale == 10
    assert smp.classified == s.resolve() / "10x" / "classification_model1"
    assert smp.warps == s.resolve() / "1x" / "registered" / "elastic registration" / "save_warps"
    seg = smp.section("segmentation")
    n_layers = len(seg["combine_classes"])
    assert len(seg["annotation_whitespace"]) == len(seg["nesting_order"]) == n_layers
    assert len(seg["classes"]) == max(seg["combine_classes"])
    # umpix = 0 (or missing): the resolution of the images folder
    smp.update({"segmentation": {"umpix": 0, "images": "5x"}})
    assert smp.umpix == 2 and smp.scale == 5
    assert smp.annotation_status() == "todo"


def test_segmentation_config_from_template(tmp_path):
    pytest.importorskip("cv2")
    s = _sample(tmp_path)
    cli.main(["init", str(s)])
    cfg = cli.Sample(s).segmentation_config()
    assert cfg.classNames == ["epithelium", "stroma", "fat", "background"]
    assert cfg.nwhite == 4 and cfg.cmap.shape == (4, 3)


def test_missing_config_explains_init(tmp_path, capsys):
    assert cli.main(["register", str(tmp_path)]) == 2
    out = capsys.readouterr().out
    assert "ERROR" in out and "coda init" in out
    assert "ERROR" in (tmp_path / cli.LOG_FILE).read_text(encoding="utf-8")


def test_log_file_records_debug_details_and_levels(tmp_path, capsys):
    s = _sample(tmp_path)
    assert cli.main(["init", str(s), "-q"]) == 0
    assert capsys.readouterr().out == ""  # quiet: nothing below WARNING on the console
    text = (s / cli.LOG_FILE).read_text(encoding="utf-8")
    assert "DEBUG" in text and "packages:" in text and "INFO" in text and "section order" in text
    cli.main(["order", str(s), "-v"])
    assert "DEBUG" in capsys.readouterr().out
    cli.main(["order", str(s), "--no-log-file"])
    assert (s / cli.LOG_FILE).read_text(encoding="utf-8").count("command: coda") == 2


def test_unexpected_error_is_logged_with_traceback(tmp_path, capsys, monkeypatch):
    s = _sample(tmp_path)
    cli.main(["init", str(s)])

    def boom(a):
        raise ValueError("synthetic failure")

    monkeypatch.setattr(cli, "cmd_order", boom)
    assert cli.main(["order", str(s)]) == 1
    out = capsys.readouterr().out
    assert "synthetic failure" in out and "Traceback" not in out and cli.LOG_FILE in out
    assert "Traceback" in (s / cli.LOG_FILE).read_text(encoding="utf-8")


def test_update_config_keeps_comments_and_classes(tmp_path):
    pytest.importorskip("tomlkit")
    from coda.project import Sample, write_config_template

    write_config_template(tmp_path)
    s = Sample(tmp_path)
    s.update({"registration": {"tile": 301, "ihc": True},
              "segmentation": {"classes": [{"name": "a", "color": [1, 2, 3]}]},
              "newsection": {"key": "value"}})
    text = (tmp_path / cli.CONFIG_FILE).read_text(encoding="utf-8")
    assert "tile = 301" in text and "ihc = true" in text and "# elastic registration: tile size" in text
    assert "# microns per pixel of the tif images to create" in text  # untouched sections keep comments
    assert s.classes == [{"name": "a", "color": [1, 2, 3]}] and s.section("newsection") == {"key": "value"}


def test_path_with_trailing_backslash_and_quotes(tmp_path):
    # what Windows hands over for 'C:\...\folder\' typed in PowerShell, and quotes kept by cmd.exe
    s = _sample(tmp_path)
    assert cli.main(["init", str(s) + "\\\""]) == 0
    assert (s / cli.CONFIG_FILE).is_file()
    assert cli.main(["order", f"'{s}'"]) == 0
    assert cli.path_arg('  "C:\Data\Sample A\\"  ') == "C:\Data\Sample A\\"
    assert cli.path_arg("C:\Data\it's") == "C:\Data\it's"  # a lone quote in a name is kept
