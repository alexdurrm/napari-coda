from coda import io


NAMES = ["MT12MG4L 11.tif", "MT12MG4L 2.tif", "mt12mg4l 3.tif", "MT12MG4L 1.tif", "MT12MG4L 10.tif"]
EXPECTED = ["MT12MG4L 1.tif", "MT12MG4L 2.tif", "mt12mg4l 3.tif", "MT12MG4L 10.tif", "MT12MG4L 11.tif"]


def test_sort_like_file_explorer_numbers_by_value():
    assert [p.name for p in io.sort_like_file_explorer(NAMES)] == EXPECTED


def test_natural_fallback_matches_explorer(monkeypatch):
    monkeypatch.setattr(io, "_EXPLORER_CMP", None)
    assert [p.name for p in io.sort_like_file_explorer(NAMES)] == EXPECTED
    assert [p.name for p in io.sort_like_file_explorer(["s_010.tif", "s_9.tif", "s_001.tif"])] == \
        ["s_001.tif", "s_9.tif", "s_010.tif"]


def test_list_images_uses_explorer_order(tmp_path):
    for n in NAMES + ["notes.txt"]:
        (tmp_path / n).write_bytes(b"")
    assert [p.name for p in io.list_images(tmp_path, ("tif",))] == EXPECTED


def _touch(folder, names):
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        (folder / n).write_bytes(b"")


def test_ensure_image_order_writes_file_then_follows_edits(tmp_path):
    _touch(tmp_path, ["s 1.ndpi", "s 2.ndpi", "s 10.ndpi"])
    files = io.ensure_image_order(tmp_path, ("ndpi",))
    assert [p.name for p in files] == ["s 1.ndpi", "s 2.ndpi", "s 10.ndpi"]
    order = tmp_path / io.ORDER_FILE
    assert order.is_file() and io.read_order_file(order) == ["s 1", "s 2", "s 10"]

    # the user reorders the lines: every listing follows, including derived folders
    order.write_text("# my order\ns 10.ndpi\n\ns 1.ndpi\ns 2.ndpi\n", encoding="utf-8")
    assert [p.name for p in io.ensure_image_order(tmp_path, ("ndpi",))] == ["s 10.ndpi", "s 1.ndpi", "s 2.ndpi"]
    _touch(tmp_path / "1x" / "registered", ["s 1.tif", "s 2.tif", "s 10.tif"])
    assert [p.name for p in io.list_images(tmp_path / "1x" / "registered")] == ["s 10.tif", "s 1.tif", "s 2.tif"]
    assert not (tmp_path / "1x" / io.ORDER_FILE).exists()  # parent's file is reused


def test_unlisted_files_go_last(tmp_path, caplog):
    _touch(tmp_path, ["b.tif", "a.tif", "new 2.tif", "new 1.tif"])
    (tmp_path / io.ORDER_FILE).write_text("b.tif\na.tif\n", encoding="utf-8")
    assert [p.name for p in io.list_images(tmp_path)] == ["b.tif", "a.tif", "new 1.tif", "new 2.tif"]
    assert any(r.levelname == "WARNING" and "placed last" in r.message for r in caplog.records)


def test_unrelated_order_file_is_ignored(tmp_path):
    (tmp_path / io.ORDER_FILE).write_text("other.ndpi\n", encoding="utf-8")
    _touch(tmp_path / "sample", ["x 2.tif", "x 1.tif"])
    files = io.ensure_image_order(tmp_path / "sample")
    assert [p.name for p in files] == ["x 1.tif", "x 2.tif"]
    assert (tmp_path / "sample" / io.ORDER_FILE).is_file()  # own file written next to the images


def test_progress_reports_eta_and_skips(caplog):
    import logging

    from coda.log import Progress, format_duration

    log = logging.getLogger("coda.test")
    with caplog.at_level(logging.INFO, logger="coda"):
        prog = Progress(log, 3, "testing")
        prog.start("a"); prog.skip()
        prog.start("b"); prog.done("2 cells")
        prog.start("c"); prog.done()
        prog.finish()
    text = caplog.text
    assert "testing 1/3: a" in text and "already done" in text and "2 cells" in text and "left)" in text
    assert "finished 3/3" in text and "(1 already done)" in text
    assert format_duration(75) == "1m15s" and format_duration(3725) == "1h02m"


def _plain(s):
    """Console output without ANSI codes (rich colours numbers inside messages)."""
    import re

    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", s)


def test_progress_bar_replaces_per_image_lines(tmp_path, capsys):
    import logging

    from coda.log import Progress, setup_logging, teardown_logging

    log = logging.getLogger("coda.test")
    setup_logging("INFO", log_file=tmp_path / "coda.log", progress_bar=True, color=True)
    try:
        prog = Progress(log, 3, "testing")
        prog.start("a.tif"); prog.skip()
        prog.start("b.tif"); log.warning("something to check"); prog.done("12 cells")
        prog.start("c.tif"); prog.done()
        prog.finish()
    finally:
        teardown_logging()
    raw = capsys.readouterr().out
    assert "\x1b[" in raw  # coloured
    out = _plain(raw)
    assert "testing" in out and "3/3" in out and "100%" in out
    assert "something to check" in out and "finished 3/3" in out
    assert "done in" not in out and "testing 2/3: b.tif" not in out  # per-image lines: log file only
    text = (tmp_path / "coda.log").read_text(encoding="utf-8")
    assert "testing 2/3: b.tif" in text and "done in" in text and "12 cells" in text
    assert "\x1b[" not in text  # log file stays plain


def test_progress_bar_off_when_not_a_terminal(capsys):
    import logging

    from coda.log import Progress, setup_logging, teardown_logging

    setup_logging("INFO")  # pytest's captured stdout is not a terminal
    try:
        prog = Progress(logging.getLogger("coda.test"), 1, "testing")
        prog.start("a.tif"); prog.done()
        prog.finish()
    finally:
        teardown_logging()
    out = capsys.readouterr().out
    assert "\x1b[" not in out and "testing 1/1: a.tif" in out and "done in" in out


def test_console_colors_by_level(tmp_path, capsys, monkeypatch):
    import logging

    from coda.log import setup_logging, teardown_logging

    log = logging.getLogger("coda.test")
    setup_logging("DEBUG", log_file=tmp_path / "coda.log", progress_bar=False, color=True)
    try:
        log.info("progress"); log.warning("check this"); log.error("failed")
    finally:
        teardown_logging()
    out = capsys.readouterr().out
    lines = [l for l in out.splitlines() if l.strip()]
    warning = next(l for l in lines if "check this" in l)
    error = next(l for l in lines if "failed" in l)
    assert "\x1b[33m" in warning  # yellow
    assert "\x1b[1;31m" in error  # bold red
    assert "\x1b[" not in (tmp_path / "coda.log").read_text(encoding="utf-8")

    monkeypatch.setenv("NO_COLOR", "1")
    setup_logging("INFO", progress_bar=False)
    try:
        log.warning("plain")
    finally:
        teardown_logging()
    assert "\x1b[" not in capsys.readouterr().out

    setup_logging("INFO", progress_bar=False, color=False)
    try:
        log.warning("plain too")
    finally:
        teardown_logging()
    assert "\x1b[" not in capsys.readouterr().out


def test_excluded_sections_are_dropped_everywhere(tmp_path):
    _touch(tmp_path, ["s 1.ndpi", "s 2.ndpi", "s 3.ndpi"])
    io.write_order_file(tmp_path, ["s 3.ndpi", "s 1.ndpi", "s 2.ndpi"], excluded=["s 1.ndpi"])
    assert io.read_order_entries(tmp_path / io.ORDER_FILE) == [("s 3.ndpi", False), ("s 1.ndpi", True),
                                                               ("s 2.ndpi", False)]
    assert [p.name for p in io.list_images(tmp_path, ("ndpi",))] == ["s 3.ndpi", "s 2.ndpi"]
    _touch(tmp_path / "1x", ["s 1.tif", "s 2.tif", "s 3.tif"])
    assert [p.name for p in io.list_images(tmp_path / "1x")] == ["s 3.tif", "s 2.tif"]
    # an order file whose only match is excluded still applies (no new file written)
    _touch(tmp_path / "only", ["s 1.tif"])
    assert io.ensure_image_order(tmp_path / "only") == []
    assert not (tmp_path / "only" / io.ORDER_FILE).exists()
