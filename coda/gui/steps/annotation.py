"""Annotation tab: the tissue classes, and annotations for the segmentation model, made in napari or
imported from elsewhere (Aperio ImageScope .xml, label images)."""
from __future__ import annotations

import numpy as np
from qtpy.QtCore import QUrl
from qtpy.QtGui import QBrush, QColor, QDesktopServices
from qtpy.QtWidgets import (QColorDialog, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel,
                            QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QWidget)

from ...io import list_images
from .. import annotate
from ..forms import Field, SettingsForm, StepTab
from ..layers import has_unsaved_edits, lazy_image, mark_saved, replace_layer


def annotation_summary(sample) -> dict:
    """Annotated images (.xml or label image) for training and testing, and annotated pixels per
    class (once loaded by a run)."""
    from ...segmentation import annotation_sources

    folders = sample.annotation_folders()
    out = {"train": {k: v.suffix for k, v in annotation_sources(folders["training"]).items()},
           "test": {k: v.suffix for k, v in annotation_sources(folders["testing"]).items()},
           "pixels": None}
    data = folders["training"] / "data"
    if data.is_dir():
        total = None
        for f in data.glob("*/annotations.npz"):
            with np.load(f, allow_pickle=True) as z:
                if "numann" in z.files:
                    n = np.asarray(z["numann"], np.float64).reshape(-1, len(sample.classes) or 1).sum(axis=0)
                    total = n if total is None else total + n
        out["pixels"] = total
    return out


def _row(*widgets) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    for x in widgets:
        if isinstance(x, tuple):
            lay.addWidget(*x)
        else:
            lay.addWidget(x)
    return w


def _compact(*combos) -> None:
    for combo in combos:  # long entries must not widen the panel
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(6)


class AnnotationTab(StepTab):
    def __init__(self, panel):
        super().__init__(panel, "Tell CODA which tissue types to recognise (1), then annotate representative "
                                "regions of each type on 5 to 10 sections spread through the stack, one or two "
                                "of them for testing: import annotations made elsewhere (2) or paint them in "
                                "napari (3). Then go to the Segmentation tab.")
        # 1. classes and annotation layers
        self.classes = QTableWidget(0, 2)
        self.classes.setHorizontalHeaderLabels(["Class name", "Colour"])
        self.classes.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.classes.cellDoubleClicked.connect(self._pick_color)
        self.classes.setMinimumHeight(160)
        buttons = [QPushButton(t) for t in ("Add class", "Remove class", "Save classes")]
        for b, slot in zip(buttons, (self._add_class, self._remove_class, self.save_classes)):
            b.clicked.connect(slot)
        self.group("1. Tissue classes (class 1 first; double-click a colour to change it)",
                   "The classes the model will recognise. The last one is usually the background (white).",
                   self.classes, _row(*buttons))
        self.add_form(SettingsForm(
            "1b. Annotation layers (one value per layer: an ImageScope layer, or a label value painted in napari)", [
                Field("segmentation", "combine_classes", "Class of each layer", "ints", [1, 2, 3, 4],
                      "class number of annotation layer 1, 2, ...; the same number merges layers"),
                Field("segmentation", "annotation_whitespace", "Whitespace", "ints", [0, 0, 0, 2],
                      "per layer: 0 remove the whitespace from it, 1 keep only its whitespace, 2 keep both"),
                Field("segmentation", "add_whitespace_to", "Whitespace goes to", "ints", [4, 3],
                      "[layer receiving the removed whitespace, layer receiving the removed tissue]"),
                Field("segmentation", "nesting_order", "Nesting order", "ints", [4, 1, 2, 3],
                      "which layer wins where layers overlap, bottom -> top"),
            ]))
        self.add_form(SettingsForm("Annotation folders (in the sample folder)", [
            Field("segmentation", "train_annotations", "Training", "str", "annotation"),
            Field("segmentation", "test_annotations", "Testing", "str", "annotation/testing"),
        ]))

        # 2. import
        self.imp_set = QComboBox()
        self.imp_set.addItems(["training", "testing"])
        _compact(self.imp_set)
        self.group("2. Import annotations made elsewhere",
                   "Aperio ImageScope .xml files (one annotation layer per tissue type, drawn on the images of "
                   "the segmentation folder), or label images from any tool (QuPath, ...): value k = annotation "
                   "layer k, 0 = not annotated, any size proportional to the image. Each file must be named "
                   "like its section image (e.g. 'MT12MG4L 12.xml').",
                   _row(QLabel("Set:"), (self.imp_set, 1),
                        self.button("Import files…", self.import_files, "copy the files into the annotation folder"),
                        self.button("Open folder", self.open_folder, "show the annotation folder")))

        # 3. annotate in napari
        self._build_annotation_box()

        # annotated sections
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.group("Annotated sections", self.summary, self.button("Refresh", self.refresh))
        self.finish_layout()

    # ------------------------------------------------------------------ annotating in napari
    def _build_annotation_box(self) -> None:
        form = QWidget()
        fl = QFormLayout(form)
        fl.setContentsMargins(0, 0, 0, 0)
        self.ann_section = QComboBox()
        self.ann_set = QComboBox()
        self.ann_set.addItems(["training", "testing"])
        self.ann_set.setToolTip("annotate different sections for training and for testing")
        self.ann_folder = QComboBox()
        self.ann_folder.setToolTip("image resolution to paint on: about 2 µm/px is fine for tissue types and "
                                   "much lighter than the full-resolution images; the annotations are "
                                   "resized to the segmentation images when loaded")
        fl.addRow("Section", self.ann_section)
        fl.addRow("Set", self.ann_set)
        fl.addRow("Paint on", self.ann_folder)
        self.ann_legend = QLabel("")
        self.ann_legend.setWordWrap(True)

        self.merge_source = QComboBox()
        self.merge_source.setToolTip("a Labels layer made by hand or by a plugin (APOC, micro-sam, ...)")
        self.merge_mode = QComboBox()
        self.merge_mode.setToolTip("keep its values: they are annotation layers (e.g. APOC classes); "
                                   "as layer k: every labelled pixel goes to layer k (e.g. micro-sam objects)")
        refresh = QPushButton("↻")
        refresh.setToolTip("list the Labels layers of the viewer")
        refresh.setMaximumWidth(30)
        refresh.clicked.connect(self._refresh_merge_sources)
        merge = _row((self.merge_source, 2), refresh, (self.merge_mode, 1),
                     self.button("Add", self.merge_annotation, "add the labelled pixels of that layer to the "
                                 "annotations of the open section (they replace what is under them)"))
        self.assistant = QComboBox()
        _compact(self.ann_section, self.ann_set, self.ann_folder, self.merge_source, self.merge_mode, self.assistant)
        assist = _row((self.assistant, 1), self.button("Open", self.open_assistant,
                                                       "open this plugin's panel in napari"))
        self.assistant_help = QLabel("")
        self.assistant_help.setWordWrap(True)
        self.group("3. Annotate in napari",
                   "a. Choose a section and the set it goes to, then click 'Open for annotation' (its saved "
                   "annotations, or its imported .xml, are shown).",
                   form, self.button("Open for annotation", self.open_annotation,
                                     "show the section with its annotations"),
                   "b. In the layer controls (top left), pick the label value of a tissue type, then paint with "
                   "the brush; the eraser (or value 0) removes. Outline representative regions of every type: "
                   "you do not need to annotate everything.",
                   self.ann_legend,
                   "c. Save, then open the next section.",
                   self.button("Save annotations", self.save_annotation,
                               "write <annotation folder>/labels/<section>.tif, used by the next training"),
                   "Optional: add a Labels layer to the annotations (e.g. made with a helper plugin):", merge,
                   "Helper plugins:", assist, self.assistant_help)

    def _sections(self) -> list[str]:
        return [f.stem for f in list_images(self.sample.images, ("tif",))] if self.sample else []

    def _refresh_annotation_choices(self) -> None:
        current = self.ann_section.currentText()
        self.ann_section.clear()
        self.ann_section.addItems(self._sections())
        if current:
            self.ann_section.setCurrentText(current)
        folder = self.ann_folder.currentData()
        self.ann_folder.clear()
        for f, r in annotate.image_folders(self.sample):
            if r >= self.sample.umpix - 1e-9:
                self.ann_folder.addItem(f"{f} ({r:g} µm/px)", f)
        idx = self.ann_folder.findData(folder or annotate.default_annotation_folder(self.sample))
        self.ann_folder.setCurrentIndex(max(idx, 0))
        names = annotate.annotation_layer_names(self.sample)
        self.ann_legend.setText("Label values: " + ", ".join(names) if names else "")
        self.merge_mode.clear()
        self.merge_mode.addItem("keep its values", None)
        for k, n in enumerate(names, 1):
            self.merge_mode.addItem(f"as layer {n}", k)
        self._refresh_merge_sources()
        widgets = annotate.assistant_widgets()
        self.assistant.clear()
        for plugin, widget in widgets:
            self.assistant.addItem(f"{annotate.ASSISTANT_PLUGINS[plugin][0]}: {widget}", (plugin, widget))
        installed = {p for p, _ in widgets}
        missing = [f"{short}: {how}" for name, (short, how) in annotate.ASSISTANT_PLUGINS.items()
                   if name not in installed]
        self.assistant.setEnabled(bool(widgets))
        self.assistant_help.setText(("Not installed: " + "; ".join(missing)) if missing else "")

    def _refresh_merge_sources(self) -> None:
        from napari.layers import Labels

        self.merge_source.clear()
        for layer in self.viewer.layers:
            if isinstance(layer, Labels) and not layer.name.startswith(annotate.ANNOTATION_LAYER):
                self.merge_source.addItem(layer.name)

    def _annotation_layer(self):
        layers = [ly for ly in self.viewer.layers if ly.name.startswith(annotate.ANNOTATION_LAYER) and ly.visible]
        layers = layers or [ly for ly in self.viewer.layers if ly.name.startswith(annotate.ANNOTATION_LAYER)]
        return layers[-1] if layers else None

    def open_annotation(self) -> None:
        stem, folder, which = self.ann_section.currentText(), self.ann_folder.currentData(), self.ann_set.currentText()
        if not stem or not folder:
            QMessageBox.information(self, "CODA", "No section to annotate (no images in "
                                                  f"{self.sample.images}: run the registration step first).")
            return
        if not (self.sample.path / folder / f"{stem}.tif").exists():
            QMessageBox.information(self, "CODA", f"No {stem}.tif in {folder}: run the registration step first "
                                                  "(it makes the downsampled images).")
            return
        sample, um = self.sample, dict(annotate.image_folders(self.sample))[folder]

        def show(result):
            labels, origin = result
            levels = []
            for f, r in annotate.image_folders(sample):
                path = sample.path / f / f"{stem}.tif"
                if r >= um - 1e-9 and path.exists():
                    levels.append(lazy_image(path))
            name = f"{annotate.ANNOTATION_LAYER}{stem} ({which})"
            unsaved = name in self.viewer.layers and has_unsaved_edits(self.viewer.layers[name])
            # only this section and its annotations (unsaved ones of other sections are kept, hidden)
            self.new_view(keep=(name,) if unsaved else ())
            replace_layer(self.viewer, f"annotate H&E {stem}", self.viewer.add_image,
                          levels if len(levels) > 1 else levels[0], rgb=True, multiscale=len(levels) > 1,
                          scale=(um, um))
            if unsaved:  # edits not saved yet: carry on with them
                layer = self.viewer.layers[name]
                layer.visible = True
                self.viewer.layers.move(self.viewer.layers.index(name), len(self.viewer.layers))
                origin = "your unsaved annotations"
            else:
                layer = replace_layer(self.viewer, name, self.viewer.add_labels, labels, scale=(um, um), opacity=0.5,
                                      colormap=annotate.annotation_colormap(sample), editable=True)
            layer.metadata.update({"coda_stem": stem, "coda_set": which, "coda_folder": folder})
            layer.selected_label = 1
            layer.brush_size = 30
            layer.mode = "paint"
            self.viewer.dims.ndisplay = 2
            self.viewer.reset_view()
            self.viewer.layers.selection.active = layer
            self.panel.log_info(f"annotating {stem} ({which}) on {folder}: "
                                + (f"loaded from {origin}" if origin else "no annotations yet"))

        self.panel.run_task(annotate.load_annotations, (sample, stem, folder, which),
                            f"opening {stem} for annotation", on_result=show)

    def save_annotation(self) -> None:
        from ...segmentation import save_label_annotations

        layer = self._annotation_layer()
        if layer is None:
            QMessageBox.information(self, "CODA", "Click 'Open for annotation' first.")
            return
        md = layer.metadata
        folder = annotate.annotation_folders(self.sample)[md["coda_set"]]
        data = np.asarray(layer.data)
        n_layers = len(annotate.annotation_layer_names(self.sample))
        bad = sorted(int(v) for v in np.unique(data) if v > n_layers)
        if bad:
            QMessageBox.warning(self, "CODA", f"Label values {bad} are not annotation layers (1 to {n_layers}): "
                                              "repaint them, or add layers in the settings.")
            return
        out = save_label_annotations(folder, md["coda_stem"], data)
        mark_saved(layer)
        xml = folder / f"{md['coda_stem']}.xml"
        self.panel.log_info(f"annotations saved to {out}" + (f" (used instead of {xml.name})" if xml.exists() else ""))
        self.panel.refresh_status()
        self.refresh()

    def merge_annotation(self) -> None:
        target = self._annotation_layer()
        name = self.merge_source.currentText()
        if target is None or not name or name not in self.viewer.layers:
            QMessageBox.information(self, "CODA", "Open a section for annotation, and choose a Labels layer to add.")
            return
        try:
            n = annotate.merge_labels(target.data, self.viewer.layers[name].data, self.merge_mode.currentData())
        except ValueError as e:
            QMessageBox.warning(self, "CODA", str(e))
            return
        target.refresh()
        self.panel.log_info(f"{n:,} pixels of '{name}' added to the annotations (not saved yet)")

    def open_assistant(self) -> None:
        choice = self.assistant.currentData()
        if not choice:
            return
        plugin, widget = choice
        try:
            self.viewer.window.add_plugin_dock_widget(plugin, widget)
        except Exception as e:  # the plugin's own errors
            QMessageBox.warning(self, "CODA", f"Could not open {widget} of {plugin}: {e}")

    # ------------------------------------------------------------------ import
    def import_files(self, files=None) -> None:
        which = self.imp_set.currentText()
        folder = annotate.annotation_folders(self.sample)[which]
        if files is None:
            files, _ = QFileDialog.getOpenFileNames(self, f"Annotations for {which}", str(self.sample.path),
                                                    "Annotations (*.xml *.tif *.tiff *.png)")
        if not files:
            return
        n_layers = len(annotate.annotation_layer_names(self.sample))
        done, problems = annotate.import_annotation_files(files, folder, self._sections(), n_layers)
        if done:
            self.panel.log_info(f"{len(done)} annotation file(s) imported for {which} into {folder}: "
                                + ", ".join(done))
        if problems:
            QMessageBox.warning(self, "CODA", "Not imported:\n" + "\n".join(problems))
        self.panel.refresh_status()
        self.refresh()

    def open_folder(self) -> None:
        folder = annotate.annotation_folders(self.sample)[self.imp_set.currentText()]
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    # ------------------------------------------------------------------ classes
    def _set_color_cell(self, row: int, rgb) -> None:
        item = QTableWidgetItem(f"{rgb[0]}, {rgb[1]}, {rgb[2]}")
        item.setBackground(QBrush(QColor(*rgb)))
        item.setForeground(QBrush(QColor("black" if sum(rgb) > 380 else "white")))
        self.classes.setItem(row, 1, item)

    def _load_classes(self) -> None:
        self.classes.setRowCount(0)
        for c in (self.sample.classes if self.sample else []):
            r = self.classes.rowCount()
            self.classes.insertRow(r)
            self.classes.setItem(r, 0, QTableWidgetItem(str(c["name"])))
            self._set_color_cell(r, [int(v) for v in c["color"]])

    def class_rows(self) -> list[dict]:
        out = []
        for r in range(self.classes.rowCount()):
            name = (self.classes.item(r, 0).text() if self.classes.item(r, 0) else "").strip().replace(" ", "_")
            rgb = [int(v) for v in self.classes.item(r, 1).text().split(",")]
            out.append({"name": name or f"class{r + 1}", "color": rgb})
        return out

    def _pick_color(self, row: int, col: int) -> None:
        if col != 1:
            return
        rgb = [int(v) for v in self.classes.item(row, 1).text().split(",")]
        c = QColorDialog.getColor(QColor(*rgb), self, "Class colour")
        if c.isValid():
            self._set_color_cell(row, [c.red(), c.green(), c.blue()])

    def _add_class(self) -> None:
        r = self.classes.rowCount()
        self.classes.insertRow(r)
        self.classes.setItem(r, 0, QTableWidgetItem(f"class{r + 1}"))
        self._set_color_cell(r, [128, 128, 128])

    def _remove_class(self) -> None:
        r = self.classes.currentRow()
        if r >= 0:
            self.classes.removeRow(r)

    def save_classes(self) -> bool:
        if self.sample is None:
            return False
        self.sample.update({"segmentation": {"classes": self.class_rows()}})
        self.panel.settings_changed()
        return True

    def save_forms(self) -> bool:
        return super().save_forms() and self.save_classes()

    def on_sample(self, sample) -> None:
        super().on_sample(sample)
        self._load_classes()

    # ------------------------------------------------------------------ summary
    def refresh(self) -> None:
        if self.sample is None:
            self.summary.setText("")
            return
        a = annotation_summary(self.sample)

        def describe(d):
            if not d:
                return "none"
            names = ", ".join(f"{k} ({'xml' if v == '.xml' else 'painted/label image'})" for k, v in sorted(d.items()))
            return f"{len(d)} section(s): {names}"

        lines = [f"<b>Training</b>: {describe(a['train'])}", f"<b>Testing</b>: {describe(a['test'])}"]
        if not a["train"]:
            lines.append("<b style='color:#e0a000'>Annotate (or import) a few training sections.</b>")
        elif not a["test"]:
            lines.append("<b style='color:#e0a000'>Annotate one or two testing sections too, to check the "
                         "model.</b>")
        if a["pixels"] is not None:
            for c, n in zip(self.sample.classes, a["pixels"]):
                flag = "  <b style='color:#e0a000'>no annotations</b>" if n == 0 else ""
                lines.append(f"&nbsp;&nbsp;{c['name']}: {int(n):,} annotated pixels{flag}")
        else:
            lines.append("(annotated pixels per class are shown once a training has loaded the annotations)")
        self.summary.setText("<br>".join(lines))
        self._refresh_annotation_choices()
