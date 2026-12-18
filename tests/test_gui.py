"""Tests of the napari GUI on a small synthetic sample (skipped when napari is not installed)."""
import time

import numpy as np
import pytest

napari = pytest.importorskip("napari")
pytest.importorskip("pytestqt")

from qtpy.QtCore import Qt  # noqa: E402
from qtpy.QtWidgets import QMessageBox  # noqa: E402

from coda.gui.layers import crop_from_rectangle, rectangle_from_crop  # noqa: E402
from coda.gui.panel import CodaPanel  # noqa: E402
from coda.gui.steps.cells import MANUAL, REGIONS, manual_points_file, points_to_regions  # noqa: E402
from coda.gui.steps.volume import CROP_LAYER  # noqa: E402
from coda.io import imread, imwrite, read_order_entries, save_mat, write_order_file  # noqa: E402
from coda.project import write_config_template  # noqa: E402

from conftest import make_tissue_rgb  # noqa: E402

NAMES = ["S 1", "S 2", "S 10"]


def _make_sample(root, with_settings=True):
    """3 sections with every result of the pipeline, at tiny sizes."""
    rng = np.random.default_rng(0)
    s = root / "sample"
    (s / "1x" / "TA").mkdir(parents=True)
    reg = s / "1x" / "registered" / "elastic registration"
    (reg / "save_warps" / "D").mkdir(parents=True)
    for k, name in enumerate(NAMES):
        im10 = make_tissue_rgb(rng, n=200)
        imwrite(s / f"{name}.tif", im10[::10, ::10])          # the "slides" of the sample folder
        imwrite(s / "10x" / f"{name}.tif", im10)
        imwrite(s / "5x" / f"{name}.tif", im10[::2, ::2])
        im1 = im10[::10, ::10]
        imwrite(s / "1x" / f"{name}.tif", im1)
        imwrite(s / "1x" / "TA" / f"{name}.tif", (im1.mean(axis=2) < 230).astype(np.uint8))
        imwrite(reg / f"{name}.jpg", im1)
        save_mat(reg / "save_warps" / "D" / f"{name}.mat", D=np.zeros((4, 4, 2)))
        if k == 1:  # reference section
            save_mat(reg / "save_warps" / f"{name}.mat", zc=1, szz=np.array([20, 20]), padall=5)
        else:
            save_mat(reg / "save_warps" / f"{name}.mat", T=np.eye(3), f=0, cent=np.zeros(2), szz=np.array([20, 20]),
                     padall=5, krf=1, score=0.95 if k == 0 else 0.6)
        labels = np.ones((200, 200), np.uint8)
        labels[50:150, 50:150] = 2
        labels[:20] = 4
        imwrite(s / "10x" / "classification_model1" / f"{name}.tif", labels)
        imwrite(s / "10x" / "classification_model1" / "registeredE" / f"{name}.tif", labels)
    vol = np.ones((50, 50, 3), np.uint8)
    vol[10:40, 10:40] = 2
    (s / "volume").mkdir()
    np.savez(s / "volume" / "volume.npz", vol=vol, rr=np.array([0, 0, 50, 50]), sk=4)
    write_order_file(s, [f"{n}.tif" for n in NAMES])
    if with_settings:
        write_config_template(s)
    return s


def _wait_idle(qtbot, panel, timeout=60000):
    qtbot.waitUntil(lambda: not panel.runner.busy, timeout=timeout)


@pytest.fixture
def panel(make_napari_viewer, qtbot, tmp_path):
    viewer = make_napari_viewer()
    p = CodaPanel(viewer, _make_sample(tmp_path))
    _wait_idle(qtbot, p)  # thumbnails
    yield p
    p.runner.close()


def test_panel_opens_sample_with_step_status(panel):
    assert panel.sample is not None
    assert all(tab.isEnabled() for tab in panel.step_tabs.values())
    status = panel.sample.status()
    assert status["sections"] == "done" and status["registration"] == "done"
    assert status["segmentation"] == "done" and status["volume"] == "done" and status["cells"] == "todo"
    assert panel.tabs.tabText(0).startswith("✔")


def test_create_settings_in_a_new_folder(make_napari_viewer, qtbot, tmp_path):
    s = _make_sample(tmp_path, with_settings=False)
    p = CodaPanel(make_napari_viewer(), s)
    _wait_idle(qtbot, p)
    assert p.sample is None and not p.init_btn.isHidden() and not p.step_tabs["registration"].isEnabled()
    p.create_settings()
    assert (s / "coda.toml").exists() and p.sample is not None and p.step_tabs["registration"].isEnabled()
    p.runner.close()


def test_sections_reorder_and_exclude(panel, monkeypatch):
    tab = panel.step_tabs["sections"]
    assert [tab.list.item(i).text() for i in range(3)] == ["1. S 1", "2. S 2", "3. S 10"]
    assert all(tab.list.item(i).icon().isNull() is False for i in range(3))  # thumbnails made
    item = tab.list.takeItem(0)
    tab.list.insertItem(2, item)
    tab.list.item(0).setCheckState(Qt.CheckState.Unchecked)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    tab.save()
    assert read_order_entries(panel.folder / "image_order.txt") == [("S 2.tif", True), ("S 10.tif", False),
                                                                   ("S 1.tif", False)]


def test_sections_single_column_and_double_click_opens_original(panel, qtbot):
    from qtpy.QtWidgets import QGroupBox, QListWidget

    tab = panel.step_tabs["sections"]
    assert tab.list.viewMode() == QListWidget.ViewMode.ListMode and not tab.list.isWrapping()
    titles = [b.title() for b in tab.findChildren(QGroupBox)]
    assert "Loading order" in titles and "Sections" not in titles
    assert not any(b.text() == "Show in viewer" for b in tab.findChildren(type(tab.button("x", lambda: None))))
    tab.list.itemDoubleClicked.emit(tab.list.item(1))
    layer = panel.viewer.layers["original: S 2"]
    assert np.array_equal(np.asarray(layer.data), imread(panel.folder / "S 2.tif"))  # the file, not the thumbnail
    tab.list.itemDoubleClicked.emit(tab.list.item(2))
    names = [ly.name for ly in panel.viewer.layers]
    assert "original: S 10" in names and "original: S 2" not in names  # the previous one is closed


def test_original_slide_is_a_lazy_pyramid(tmp_path, monkeypatch):
    import sys

    import tifffile

    from coda.gui.layers import original_image

    rng = np.random.default_rng(1)
    im = rng.integers(0, 256, (600, 500, 3), dtype=np.uint8)
    path = tmp_path / "slide.svs"
    with tifffile.TiffWriter(path) as tw:
        tw.write(im, tile=(128, 128), subifds=2, photometric="rgb")
        tw.write(im[::2, ::2], tile=(128, 128), subfiletype=1, photometric="rgb")
        tw.write(im[::4, ::4], tile=(128, 128), subfiletype=1, photometric="rgb")
    import coda.gui.layers as layers

    layers._open_slide.cache_clear()
    monkeypatch.setitem(sys.modules, "openslide", None)  # without openslide: tifffile, level by level
    data, multiscale = original_image(path, chunk=256)
    assert multiscale and [d.shape for d in data] == [(600, 500, 3), (300, 250, 3), (150, 125, 3)]
    assert np.array_equal(np.asarray(data[0]), im) and np.array_equal(np.asarray(data[2]), im[::4, ::4])
    assert np.array_equal(np.asarray(data[0][300:400, 100:450]), im[300:400, 100:450])  # across chunks


def test_original_slide_read_region_by_region_with_openslide(tmp_path, monkeypatch):
    """With openslide, each chunk is one read_region of the visible part (a fake openslide here)."""
    import sys
    import types

    from PIL import Image

    from coda.gui import layers

    rng = np.random.default_rng(2)
    levels = [rng.integers(0, 256, (700, 500, 3), dtype=np.uint8)]
    levels.append(levels[0][::4, ::4].copy())
    reads = []

    class FakeSlide:
        def __init__(self, path):
            self.level_dimensions = [(lv.shape[1], lv.shape[0]) for lv in levels]
            self.level_downsamples = [1.0, 4.0]

        def read_region(self, location, level, size):  # location in level-0 pixels, like openslide
            x, y = (int(v / self.level_downsamples[level]) for v in location)
            reads.append((level, x, y, *size))
            rgba = np.full((size[1], size[0], 4), 255, np.uint8)
            part = levels[level][y:y + size[1], x:x + size[0]]
            rgba[: part.shape[0], : part.shape[1], :3] = part
            return Image.fromarray(rgba, "RGBA")

    monkeypatch.setitem(sys.modules, "openslide", types.SimpleNamespace(OpenSlide=FakeSlide))
    layers._open_slide.cache_clear()
    path = tmp_path / "slide.ndpi"
    path.write_bytes(b"")
    data, multiscale = layers.original_image(path, openslide_chunk=256)
    assert multiscale and [d.shape for d in data] == [(700, 500, 3), (175, 125, 3)]
    assert reads == []  # nothing read yet
    assert np.array_equal(np.asarray(data[0][300:400, 100:200]), levels[0][300:400, 100:200])
    assert reads == [(0, 0, 256, 256, 256)]  # only the chunk holding the visible part
    assert np.array_equal(np.asarray(data[0]), levels[0]) and np.array_equal(np.asarray(data[1]), levels[1])
    layers._open_slide.cache_clear()


def test_settings_form_keeps_comments(panel):
    tab = panel.step_tabs["registration"]
    tab.forms[0].widgets[("registration", "tile")].setValue(301)
    assert tab.save_forms()
    text = (panel.folder / "coda.toml").read_text(encoding="utf-8")
    assert "tile = 301" in text and "# elastic registration: tile size" in text
    assert panel.sample.section("registration")["tile"] == 301


def test_registration_scores_and_layers(panel, qtbot):
    tab = panel.step_tabs["registration"]
    assert tab.table.rowCount() == 3
    assert tab.table.item(1, 1).text() == "(reference)"
    assert tab.table.item(2, 2).text() == "0.60"
    assert tab.table.item(2, 2).foreground().color().name() == "#ff5555"  # low score in red
    tab.show_registered()
    assert panel.viewer.layers["registered"].data.shape[:3] == (3, 20, 20)
    tab.show_masks()  # the 1x sections and masks: the (padded) registered images are closed
    assert "registered" not in panel.viewer.layers and "tissue masks" in panel.viewer.layers
    tab.show_displacement()
    _wait_idle(qtbot, panel)
    vec = panel.viewer.layers["displacement"]
    assert vec.data.shape[1:] == (2, 3) and len(vec.data) > 0
    assert set(vec.data[:, 0, 0]) == {0, 2} and np.allclose(vec.data[:, 1], 0)  # identity registration
    assert "elastic part (x5)" in panel.viewer.layers and "sections 1x" in panel.viewer.layers


def test_segmentation_classes_and_section(panel, qtbot):
    ann = panel.step_tabs["annotation"]
    assert [c["name"] for c in ann.class_rows()] == ["epithelium", "stroma", "fat", "background"]
    ann.classes.item(0, 0).setText("tumour cells")
    assert ann.save_classes()
    assert panel.sample.classes[0]["name"] == "tumour_cells"
    tab = panel.step_tabs["segmentation"]
    tab.refresh()
    assert "no training annotations" in tab.status.text() and "not trained yet" in tab.status.text()
    tab.section.setCurrentText("S 2")
    tab.show_section()
    _wait_idle(qtbot, panel)
    assert "H&E S 2" in panel.viewer.layers and "classification S 2" in panel.viewer.layers
    assert panel.viewer.layers["classification S 2"].data.shape == (100, 100)


def test_volume_crop_and_3d(panel, qtbot):
    tab = panel.step_tabs["volume"]
    tab.draw_crop()
    _wait_idle(qtbot, panel)
    assert CROP_LAYER in panel.viewer.layers
    panel.viewer.layers[CROP_LAYER].add_rectangles([rectangle_from_crop([5, 6, 20, 30])])
    assert tab.current_crop() == [5, 6, 20, 30]
    tab.show_volume()
    _wait_idle(qtbot, panel)
    layer = panel.viewer.layers["tissue volume"]
    assert layer.data.shape == (3, 50, 50) and panel.viewer.dims.ndisplay == 3
    assert tuple(layer.scale) == (4.0, 4.0, 4.0)
    assert not panel.viewer.layers[CROP_LAYER].visible  # the 2-D crop helpers are hidden in 3D

    # display controls: height stretch, opacity (see-through below 100%), classes shown
    tab.z_stretch.setValue(5)
    assert tuple(layer.scale) == (20.0, 4.0, 4.0)
    tab.opacity.setValue(40)
    assert layer.opacity == 0.4 and layer.rendering == "translucent"
    tab.opacity.setValue(100)
    assert layer.rendering == "iso_categorical"
    names = [c.text() for c in tab.class_checks]
    assert names == [c["name"] for c in panel.sample.classes]
    assert not tab.class_checks[panel.sample.nwhite - 1].isChecked()  # background hidden by default
    tab.class_checks[1].setChecked(False)
    assert layer.colormap.map(2)[-1] == 0 and layer.colormap.map(1)[-1] == 1  # class 2 now transparent


def test_cell_volume_button_is_in_the_cells_tab(panel, qtbot):
    import numpy as np

    assert not hasattr(panel.step_tabs["volume"], "show_cells")
    tab = panel.step_tabs["cells"]
    vol = np.zeros((50, 50, 3), np.uint16)
    vol[10:20, 10:20, 1] = 5
    np.savez(panel.sample.volume / "volcell.npz", volcell=vol)
    tab.show_cells()
    layer = panel.viewer.layers["cell volume"]
    assert layer.data.shape == (3, 50, 50) and tuple(layer.scale) == (4.0, 4.0, 4.0)


def test_cells_mosaic_count_and_save(panel, qtbot):
    tab = panel.step_tabs["cells"]
    panel.sample.update({"cells": {"mosaic_grid": 1, "mosaic_half_size": 30}})
    tab.on_sample(panel.sample)
    tab.pick_regions()
    _wait_idle(qtbot, panel)
    assert REGIONS in panel.viewer.layers and len(tab._picked) == 1
    panel.viewer.layers[REGIONS].add([[0, 10, 10]])
    tab.build_mosaic()
    _wait_idle(qtbot, panel)
    assert (panel.sample.mosaic_folder / "mosaic.tif").exists()
    assert MANUAL in panel.viewer.layers  # count opened automatically
    panel.viewer.layers[MANUAL].add([[5, 7], [20, 30]])
    assert tab.save_count()
    from coda.io import load_mat

    xym = load_mat(manual_points_file(panel.sample))["xym"].reshape(-1, 2)
    assert xym.tolist() == [[7, 5], [30, 20]]  # saved as (x, y)


def test_runner_runs_a_cli_step_in_a_process(panel, qtbot):
    lines = []
    panel.runner.line.connect(lines.append)
    with qtbot.waitSignal(panel.runner.finished, timeout=60000) as blocker:
        panel.run_cli(["order", panel.folder], "section order")
    assert blocker.args == ["section order", 0]
    assert any("section order taken from" in line for line in lines)


def test_cancel_stops_a_task_between_images(panel, qtbot):
    import logging

    from coda.log import Progress

    def slow():
        prog = Progress(logging.getLogger("coda.test"), 100, "slow loop")
        for i in range(100):
            prog.start(str(i))
            time.sleep(0.02)
            prog.done()
        prog.finish()

    events = []
    panel.runner.progress.connect(events.append)
    with qtbot.waitSignal(panel.runner.finished, timeout=30000) as blocker:
        panel.run_task(slow, (), "slow loop")
        qtbot.waitUntil(lambda: len(events) > 3, timeout=10000)
        panel.runner.cancel()
    assert blocker.args == ["slow loop", 130]
    assert events[-1]["completed"] < 100
    assert panel.logpanel.title.text().startswith("Cancelled")


def test_points_to_regions_and_crop_helpers():
    regions, missing = points_to_regions(np.array([[0, 5, 6], [2, 7, 8], [0, 1, 2]]), ["a.tif", "b.tif", "c.tif"])
    assert regions == [("a.tif", 2.0, 1.0), ("c.tif", 8.0, 7.0)] and missing == [2]
    assert crop_from_rectangle(rectangle_from_crop([3, 4, 10, 20])) == [3, 4, 10, 20]


def test_progress_of_a_cli_process_reaches_the_panel(panel, qtbot):
    events = []
    panel.runner.progress.connect(events.append)
    with qtbot.waitSignal(panel.runner.finished, timeout=120000) as blocker:
        panel.run_cli(["register", panel.folder, "--skip-downsample"], "registration")
    assert blocker.args == ["registration", 0]  # everything already done: all images skipped
    whats = {e["what"] for e in events}
    assert "tissue mask" in whats and "registering" in whats
    assert any(e["event"] == "finish" and e["completed"] == e["total"] for e in events)
    assert panel.logpanel.bar.value() == panel.logpanel.bar.maximum()


def test_auto_device_choice_round_trip(panel):
    tab = panel.step_tabs["segmentation"]
    combo = tab.forms[0].widgets[("segmentation", "device")]
    assert combo.currentText() == "auto"
    assert tab.forms[0].values()["segmentation"]["device"] == ""
    combo.setCurrentText("cpu")
    assert tab.save_forms() and panel.sample.section("segmentation")["device"] == "cpu"


def test_registration_fixes_and_redo(panel, monkeypatch):
    tab = panel.step_tabs["registration"]
    tab.table.setCurrentCell(1, 0)  # the reference: no fixes
    assert not tab.fix_onto.isEnabled() and "reference" in tab.fix_section.text()
    tab.table.setCurrentCell(2, 0)
    assert tab.fix_onto.isEnabled()
    assert [tab.fix_onto.itemText(i) for i in range(tab.fix_onto.count())] == ["auto", "S 2"]
    tab.fix_onto.setCurrentText("S 2")
    tab.fix_flip.setCurrentText("no flip")
    tab.fix_rot_on.setChecked(True)
    tab.fix_rot.setValue(180)
    tab.fix_elastic.setChecked(False)
    assert tab.save_fixes()
    assert panel.sample.registration_fixes == {"S 10": {"onto": "S 2", "flip": False, "rotation": 180.0,
                                                        "elastic": False}}
    assert tab.table.item(2, 3).text() == "onto S 2, no flip, rotation 180, no elastic"
    tab.table.setCurrentCell(0, 0)
    assert tab.fix_onto.currentText() == "auto" and tab.fix_elastic.isChecked()
    tab.table.setCurrentCell(2, 0)
    assert tab.fix_rot.value() == 180 and not tab.fix_elastic.isChecked()  # saved fixes shown again

    calls = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(panel, "run_cli", lambda args, desc: calls.append(args))
    tab.table.selectRow(2)
    tab.redo()
    assert calls == [["register", panel.sample.path, "--redo", "S 10"]]
    tab.clear_fixes()
    assert panel.sample.registration_fixes == {}


def test_edit_and_save_tissue_mask(panel, monkeypatch):
    infos = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: infos.append(a[2]))
    tab = panel.step_tabs["masks"]
    tab.refresh()
    assert tab.table.rowCount() == 3 and tab.table.item(2, 0).text() == "3. S 10"
    assert tab.table.item(2, 1).text().endswith("%") and tab.table.item(2, 3).text() == "yes"
    tab.table.setCurrentCell(2, 0)
    tab.edit_mask()
    layer = panel.viewer.layers["edit mask: S 10"]
    assert layer.mode == "paint" and layer.data.shape == (20, 20)
    layer.data[:] = 0
    layer.data[:5, :5] = 1
    tab.save_mask()
    from coda.io import imread
    saved = imread(panel.folder / "1x" / "TA" / "S 10.tif")
    assert saved.sum() == 25
    assert list((panel.folder / "registration_backup").rglob("S 10.tif"))  # old mask kept
    assert "Redo selected sections" in infos[-1]  # registered with the old mask

    calls = []
    monkeypatch.setattr(panel, "run_cli", lambda args, desc: calls.append(args))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    tab.forms[0].widgets[("masks", "threshold")].setValue(25)
    tab.table.clearSelection()
    tab.table.selectRow(0)
    tab.recompute()
    assert calls == [["masks", panel.sample.path, "--skip-downsample", "--redo", "S 1"]]
    assert panel.sample.mask_threshold == 25


def test_annotate_in_napari(panel, qtbot, monkeypatch):
    from coda.gui import annotate
    from coda.segmentation import annotation_sources, read_label_annotations

    tab = panel.step_tabs["annotation"]
    tab.refresh()
    assert tab.ann_folder.currentData() == "5x"  # ~2 um/px by default
    assert tab.ann_legend.text().startswith("Label values: 1 → epithelium")
    tab.ann_section.setCurrentText("S 2")
    tab.open_annotation()
    _wait_idle(qtbot, panel)
    layer = panel.viewer.layers["annotations: S 2 (training)"]
    assert layer.data.shape == (100, 100) and layer.mode == "paint" and layer.data.max() == 0

    layer.data[10:30, 10:30] = 1
    other = np.zeros((50, 50), np.uint8)      # e.g. an APOC result at another resolution
    other[30:40, 30:40] = 2
    panel.viewer.add_labels(other, name="apoc result")
    tab._refresh_merge_sources()
    assert [tab.merge_source.itemText(i) for i in range(tab.merge_source.count())] == ["apoc result"]
    tab.merge_annotation()                    # keep its values
    assert (layer.data == 2).sum() == 400
    tab.merge_mode.setCurrentIndex(3)         # as layer 3
    tab.merge_annotation()
    assert (layer.data == 3).sum() == 400 and (layer.data == 2).sum() == 0

    tab.save_annotation()
    train = panel.folder / "annotation"
    saved = read_label_annotations(train / "labels" / "S 2.tif")
    assert saved.shape == (100, 100) and (saved == 1).sum() == 400 and (saved == 3).sum() == 400
    assert annotation_sources(train) == {"S 2": train / "labels" / "S 2.tif"}
    assert "S 2 (painted" in tab.summary.text() and "Annotate one or two testing" in tab.summary.text()
    assert panel.sample.status()["annotation"] == "partial"
    seg = panel.step_tabs["segmentation"]
    seg.refresh()
    assert "1 training section(s), no testing section" in seg.status.text()

    # reopening reads the saved annotations back, here on the 10x images
    tab.ann_folder.setCurrentIndex(tab.ann_folder.findData("10x"))
    tab.open_annotation()
    _wait_idle(qtbot, panel)
    assert panel.viewer.layers["annotations: S 2 (training)"].data.shape == (200, 200)
    assert (panel.viewer.layers["annotations: S 2 (training)"].data == 3).sum() == 1600

    # helper plugins: listed when installed, opened as napari dock widgets
    monkeypatch.setattr(annotate, "assistant_widgets", lambda: [("micro-sam", "Annotator 2d")])
    tab.refresh()
    assert tab.assistant.itemText(0) == "micro-sam: Annotator 2d" and "APOC" in tab.assistant_help.text()
    opened = []
    monkeypatch.setattr(panel.viewer.window, "add_plugin_dock_widget", lambda p, w: opened.append((p, w)))
    tab.open_assistant()
    assert opened == [("micro-sam", "Annotator 2d")]


def test_import_annotations(panel, tmp_path, monkeypatch):
    from coda.io import imwrite
    from coda.segmentation import annotation_sources

    tab = panel.step_tabs["annotation"]
    tab.refresh()
    src = tmp_path / "elsewhere"
    src.mkdir()
    (src / "s 1.xml").write_text("<Annotations></Annotations>")  # case-insensitive section name
    lab = np.zeros((40, 40), np.uint8)
    lab[5:10, 5:10] = 2
    imwrite(src / "S 2.png", lab)
    bad = np.full((40, 40), 9, np.uint8)
    imwrite(src / "S 10.tif", bad)
    (src / "unknown.xml").write_text("<Annotations/>")
    tab.imp_set.setCurrentText("testing")
    import coda.gui.steps.annotation as mod
    warned = []
    monkeypatch.setattr(mod.QMessageBox, "warning", lambda *a: warned.append(a[2]))
    tab.import_files([str(src / n) for n in ("s 1.xml", "S 2.png", "S 10.tif", "unknown.xml")])
    test = panel.folder / "annotation" / "testing"
    assert annotation_sources(test) == {"S 1": test / "S 1.xml", "S 2": test / "labels" / "S 2.tif"}
    assert "S 10.tif: values up to 9" in warned[0] and "unknown.xml: no section image" in warned[0]
    assert "S 1 (xml)" in tab.summary.text()


def test_new_training_moves_the_model(panel, monkeypatch):
    from coda.segmentation import archive_model

    tab = panel.step_tabs["segmentation"]
    folder = panel.sample.model_folder
    (folder / "training" / "big_tiles").mkdir(parents=True)
    (folder / "net.pt").write_bytes(b"x")
    tab.refresh()
    assert "trained on" in tab.status.text()
    out = archive_model(folder)
    assert not folder.exists() and (out / "net.pt").exists() and out.name.startswith(folder.name + "_backup_")
    assert archive_model(folder) is None


def test_cells_import_counts_optimise_and_prefill(panel, qtbot, monkeypatch, tmp_path):
    from qtpy.QtWidgets import QFileDialog

    from coda.cells import validation as val
    from coda.gui.steps.cells import ALL_COUNTS
    from test_cell_counts_reuse import _count_folder

    rng = np.random.default_rng(3)
    other = tmp_path / "other sample"
    _count_folder(other / "10x" / "cell_detection_validation", rng, k=30)
    tab = panel.step_tabs["cells"]
    tab.refresh()
    assert tab.counts_label.text() == "No imported counts."
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(other)))
    tab.import_other()
    assert "other sample (30 nuclei)" in tab.counts_label.text() and "no count yet" in tab.counts_label.text()
    tab.optimise()  # on the imported count only
    _wait_idle(qtbot, panel)
    assert (panel.sample.mosaic_folder / "automatic detection" / "optimized_params.mat").exists()
    assert "Green:" in tab.check_label.text()

    # this sample's mosaic, counted from the automatic detection, then optimised with the imported count
    _count_folder(panel.sample.mosaic_folder, rng, k=25)
    manual_points_file(panel.sample).unlink()
    tab.prefill_count()
    _wait_idle(qtbot, panel)
    n = len(panel.viewer.layers[MANUAL].data)
    assert n >= 20 and f"{n} nuclei counted" in tab.count_label.text()
    tab.optimise()
    _wait_idle(qtbot, panel)
    assert ALL_COUNTS in panel.viewer.layers and "on all the counts" in tab.check_label.text()
    assert len(val.counted_mosaics(panel.sample.mosaic_folder)) == 2
    tab.forget_imported()
    assert tab.counts_label.text() == "No imported counts."


def test_each_view_closes_the_previous_one_but_not_unsaved_edits(panel, qtbot, monkeypatch):
    from coda.gui.layers import CODA_LAYER

    infos = []  # no modal dialog (it would wait for a click)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: infos.append(a[2]))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)

    def coda_layers():
        return sorted(ly.name for ly in panel.viewer.layers if ly.metadata.get(CODA_LAYER))

    user = panel.viewer.add_image(np.zeros((5, 5)), name="my own layer")  # never touched
    secs = panel.step_tabs["sections"]
    secs.show_original(secs.list.item(0))
    assert coda_layers() == ["original: S 1"]
    masks = panel.step_tabs["masks"]
    masks.show_masks()
    assert coda_layers() == ["sections 1x", "tissue masks"]
    seg = panel.step_tabs["segmentation"]
    seg.section.setCurrentText("S 2")
    seg.show_section()
    _wait_idle(qtbot, panel)
    assert coda_layers() == ["H&E S 2", "classification S 2"]
    seg.section.setCurrentText("S 1")
    seg.show_section()
    _wait_idle(qtbot, panel)
    assert coda_layers() == ["H&E S 1", "classification S 1"]  # the previous section is closed
    vol = panel.step_tabs["volume"]
    vol.show_volume()
    _wait_idle(qtbot, panel)
    assert coda_layers() == ["tissue volume"] and panel.viewer.dims.ndisplay == 3

    # an edited mask is not lost when another view opens: hidden, reopened as it is, closed once saved
    from coda.gui.steps.masks import MASK_LAYER

    masks.table.selectRow(0)
    masks.edit_mask()
    name = MASK_LAYER + masks.selected_sections()[0]
    mask = panel.viewer.layers[name]
    mask.data[:3, :3] = 1 - mask.data[:3, :3]
    edited = mask.data.copy()
    seg.show_section()
    _wait_idle(qtbot, panel)
    assert name in panel.viewer.layers and not panel.viewer.layers[name].visible
    masks.table.selectRow(0)
    masks.edit_mask()  # the same section again: the unsaved edit is still there
    assert np.array_equal(panel.viewer.layers[name].data, edited) and panel.viewer.layers[name].visible
    masks.save_mask()
    seg.show_section()
    _wait_idle(qtbot, panel)
    assert name not in panel.viewer.layers  # saved: closed
    assert "my own layer" in panel.viewer.layers  # a layer added by the user is never closed


def test_classification_correction(panel, qtbot, monkeypatch):
    """Segmentation tab, Correct: edit a classified section by hand, keep unsaved edits across views,
    save it (previous one and its registered copy to the backup, so the Volume step registers it again)."""
    from coda.gui.steps.segmentation import EDIT_LAYER

    infos = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: infos.append(a[2]))
    seg = panel.step_tabs["segmentation"]
    sample = panel.sample
    cls = sample.classified / "S 2.tif"
    before = imread(cls)
    seg.section.setCurrentText("S 2")
    assert seg.paint_class.count() == len(sample.classes)
    seg.paint_class.setCurrentIndex(2)
    seg.edit_classification()
    _wait_idle(qtbot, panel)
    name = EDIT_LAYER + "S 2"
    layer = panel.viewer.layers[name]
    assert layer.data.shape == before.shape and layer.selected_label == 3 and layer.mode == "paint"
    assert "H&E S 2" in panel.viewer.layers
    seg.paint_class.setCurrentIndex(1)
    assert layer.selected_label == 2  # the class chosen in the panel is the brush class
    layer.data[60:80, 60:80] = 3
    layer.refresh()
    edited = np.asarray(layer.data).copy()

    seg.show_section()  # another view: the unsaved edit is hidden, not lost
    _wait_idle(qtbot, panel)
    assert name in panel.viewer.layers and not panel.viewer.layers[name].visible
    seg.edit_classification()
    _wait_idle(qtbot, panel)
    assert np.array_equal(panel.viewer.layers[name].data, edited) and panel.viewer.layers[name].visible

    registered = sample.classified / "registeredE" / "S 2.tif"
    assert registered.exists()
    seg.save_classification()
    assert np.array_equal(imread(cls), edited)
    assert not registered.exists()  # registered again by the Volume step
    backups = list((sample.path / "segmentation_backup").glob("*/*"))
    assert len(backups) == 1 and np.array_equal(imread(backups[0] / "S 2.tif"), before)
    assert (backups[0] / "registeredE" / "S 2.tif").exists()
    assert "Volume tab" in infos[-1]
    seg.show_section()
    _wait_idle(qtbot, panel)
    assert name not in panel.viewer.layers  # saved: closed with the view


def test_save_classification_refuses_another_size(tmp_path):
    from coda.segmentation.correction import save_classification

    imwrite(tmp_path / "a.tif", np.ones((20, 30), np.uint8))
    with pytest.raises(ValueError, match="30 x 20"):
        save_classification(tmp_path, "a", np.ones((10, 10), np.uint8))
    save_classification(tmp_path, "a", np.full((20, 30), 2, np.uint8))  # no backup: just replaced
    assert (imread(tmp_path / "a.tif") == 2).all()
