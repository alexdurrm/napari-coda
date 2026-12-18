"""Segmentation tab: train the model on the annotations (Annotation tab), test it, classify every
section (coda segment), and look at the results over the H&E."""
from __future__ import annotations

import time
from pathlib import Path

from qtpy.QtWidgets import QComboBox, QHBoxLayout, QLabel, QMessageBox, QWidget

from ...io import imread, imread_subsampled, list_images
from ..forms import Field, SettingsForm, StepTab
from ..layers import class_colormap, class_legend, has_unsaved_edits, lazy_image, mark_saved, replace_layer
from .annotation import annotation_summary

OK, WARN, BAD = "#3a3", "#e0a000", "#e55"
EDIT_LAYER = "edit classification: "


def _backends() -> list[str]:
    from ...segmentation.backends import available_backends

    return available_backends()


def torch_status() -> tuple[str, str]:
    """(colour, text) about PyTorch and the GPU (imports torch: run it in a thread)."""
    try:
        import torch
    except ImportError:
        return BAD, "PyTorch is not installed: pip install torch torchvision (see pytorch.org for the GPU build)"
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 2**30
        return OK, f"PyTorch {torch.__version__} uses the GPU: {name} ({mem:.0f} GB)"
    why = "a CPU-only build" if torch.version.cuda is None else f"built for CUDA {torch.version.cuda}, no usable GPU"
    return WARN, (f"PyTorch {torch.__version__} ({why}): training and classification will run on the CPU, "
                  "which is very slow")


def model_status(sample) -> tuple[str, str]:
    """(colour, text) about the trained model."""
    from ...segmentation.model import MODEL_FILE

    f = sample.model_folder / MODEL_FILE
    if not f.exists():
        tiles = (sample.model_folder / "training" / "big_tiles").is_dir()
        return WARN, ("not trained yet" + (" (training tiles already built: they are reused)" if tiles else ""))
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime))
    return OK, (f"trained on {when} ({f}). Training again reuses it: after changing the annotations, click "
                "'New training'.")


def _line(colour: str, label: str, text: str) -> str:
    return f"<b>{label}</b>: <span style='color:{colour}'>{text}</span>"


class SegmentationTab(StepTab):
    def __init__(self, panel):
        super().__init__(panel, "Train a model on the annotations (Annotation tab), check it on the testing "
                                "sections, then classify every section. Suggested order: 'Train and test', look "
                                "at the confusion matrix and a few sections, then 'Classify all sections'.")
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.gpu = QLabel("")
        self.gpu.setWordWrap(True)
        self.group("Ready?", self.status, self.gpu,
                   self._row(self.button("Check PyTorch and GPU", self.check_torch,
                                         "see whether PyTorch is installed and uses the GPU"),
                             self.button("Refresh", self.refresh)))

        self.add_form(SettingsForm("Model", [
            Field("segmentation", "name", "Model name", "str", "model1",
                  "a new name trains a new model; classification goes to <images>/classification_<name>"),
            Field("segmentation", "images", "Images", "str", "10x", "folder of the images to train on and classify"),
            Field("segmentation", "umpix", "Image resolution (µm/px)", "float", 0,
                  "microns per pixel of those images; auto (0) = the resolution of that folder"),
            Field("segmentation", "tile_size", "Tile size (px)", "int", 1000),
            Field("segmentation", "ntrain", "Large training images", "int", 15, "5 to 20", minimum=1),
            Field("segmentation", "device", "Device", "choice", "", "auto = the GPU if PyTorch sees one, else the CPU",
                  choices=("", "cuda", "cpu")),
            Field("segmentation", "backend", "Model", "choice", "deeplab",
                  "segmentation model; others can be installed as plugins (see the README)",
                  choices=tuple(_backends())),
        ]))
        self.forms[-1].widgets[("segmentation", "umpix")].setSpecialValueText("auto")

        self.group("Run (the progress and messages are shown below)",
                   "<b>Train and test</b>: build training tiles from the annotations, train the model (or reuse "
                   "the trained one), classify the testing sections and compare them with their annotations "
                   "(accuracy and confusion matrix).",
                   self.button("Train and test", lambda: self.run(["--no-classify"]),
                               "coda segment SAMPLE --no-classify"),
                   "<b>Classify all sections</b> with the trained model (sections already classified with it are "
                   "skipped, so an interrupted run resumes).",
                   self.button("Classify all sections", lambda: self.run(["--no-train", "--no-test"]),
                               "coda segment SAMPLE --no-train --no-test"),
                   self._row(self.button("Everything", lambda: self.run([]),
                                         "train, test and classify: coda segment SAMPLE"),
                             self.button("Test only", lambda: self.run(["--no-train", "--no-classify"]),
                                         "evaluate the trained model on the testing annotations"),
                             self.button("New training…", self.new_training,
                                         "train a new model from the current annotations")))

        self.section = QComboBox()
        self.section.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.section.setMinimumContentsLength(6)
        self.legend = QLabel("")
        self.group("Results",
                   self._row(self.button("Training curve", self.show_training_curve),
                             self.button("Confusion matrix", self.show_confusion_matrix)),
                   "Classified section over its H&E:", self.section,
                   self.button("Show section", self.show_section), self.legend)

        self.paint_class = QComboBox()
        self.paint_class.currentIndexChanged.connect(self._set_paint_class)
        self.group("Correct",
                   "Correct the classification of the section chosen above by hand: 'Edit classification' "
                   "opens it at full resolution over its H&E; paint with the napari brush (or fill a region with "
                   "the bucket) in the class chosen here, then 'Save classification'. The previous "
                   "classification goes to segmentation_backup. Then redo the Volume tab (1. register the "
                   "classification, 3. build): only the corrected sections are registered again. A new "
                   "training classifies every section again, corrected ones included.",
                   self._row(QLabel("Paint class:"), self.paint_class),
                   self._row(self.button("Edit classification", self.edit_classification,
                                         "correct the classification of the section chosen above"),
                             self.button("Save classification", self.save_classification,
                                         "replace the classification with the edited one")))
        self.finish_layout()

    @staticmethod
    def _row(*widgets) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        for x in widgets:
            lay.addWidget(x)
        return w

    # ------------------------------------------------------------------ status
    def check_torch(self) -> None:
        self.gpu.setText("checking PyTorch…")

        def show(result):
            colour, text = result
            self.gpu.setText(_line(colour, "PyTorch", text))

        self.panel.run_task(torch_status, (), "checking PyTorch", on_result=show)

    def refresh(self) -> None:
        if self.sample is None:
            self.status.setText("")
            return
        a = annotation_summary(self.sample)
        ntrain, ntest = len(a["train"]), len(a["test"])
        if ntrain == 0:
            ann = _line(BAD, "Annotations", "no training annotations: see the Annotation tab")
        elif ntest == 0:
            ann = _line(WARN, "Annotations", f"{ntrain} training section(s), no testing section: the model can't "
                                             "be tested (Annotation tab)")
        else:
            ann = _line(OK, "Annotations", f"{ntrain} training, {ntest} testing section(s)")
        sections = list_images(self.sample.images, ("tif",))
        n_cls = len(list(self.sample.classified.glob("*.tif"))) if self.sample.classified.is_dir() else 0
        images = _line(OK if sections else BAD, "Images",
                       f"{len(sections)} in {self.sample.images}" if sections else
                       f"none in {self.sample.images}: run the registration step first")
        colour, text = model_status(self.sample)
        lines = [ann, images, _line(colour, "Model", text),
                 _line(OK if sections and n_cls >= len(sections) else WARN, "Classified",
                       f"{n_cls}/{len(sections)} section(s)")]
        self.status.setText("<br>".join(lines))

        current = self.section.currentText()
        self.section.clear()
        self.section.addItems([f.stem for f in sections])
        if current:
            self.section.setCurrentText(current)
        self.legend.setText(class_legend(self.sample.classes))
        current = self.paint_class.currentIndex()
        self.paint_class.blockSignals(True)
        self.paint_class.clear()
        self.paint_class.addItems([f"{i}. {c['name']}" for i, c in enumerate(self.sample.classes, 1)])
        self.paint_class.setCurrentIndex(current if 0 <= current < self.paint_class.count() else 0)
        self.paint_class.blockSignals(False)

    # ------------------------------------------------------------------ run
    def save_forms(self) -> bool:
        annotation = self.panel.step_tabs.get("annotation")  # classes and layers edited there
        return super().save_forms() and (annotation is None or annotation.save_forms())

    def run(self, flags: list[str]) -> None:
        if not self.save_forms():
            return
        self.panel.run_cli(["segment", self.sample.path, *flags], "segmentation")

    def new_training(self) -> None:
        from ...segmentation.model import MODEL_FILE

        folder = self.sample.model_folder
        if (folder / MODEL_FILE).exists() or (folder / "training").is_dir():
            answer = QMessageBox.question(
                self, "CODA", f"Train a new model '{self.sample.model_name}' from the current annotations?\n\n"
                              f"The current model and its training tiles are moved to a backup folder next to "
                              f"{folder}, and the sections are classified again with the new model.")
            if answer != QMessageBox.StandardButton.Yes:
                return
        if not self.save_forms():
            return
        self.panel.run_cli(["segment", self.sample.path, "--retrain", "--no-classify"], "segmentation")

    # ------------------------------------------------------------------ results
    def _show_png(self, path: Path, name: str) -> None:
        if not path.exists():
            QMessageBox.information(self, "CODA", f"{path} does not exist yet.")
            return
        self.new_view()
        replace_layer(self.viewer, name, self.viewer.add_image, imread(path), rgb=True)
        self.viewer.reset_view()

    def show_training_curve(self) -> None:
        self._show_png(self.sample.model_folder / "training_process.png", "training curve")

    def show_confusion_matrix(self) -> None:
        self._show_png(self.sample.classified / "confusion_matrix.png", "confusion matrix")

    def _he_levels(self, stem: str) -> list:
        """The H&E of a section at the resolution of the classification and coarser (multiscale)."""
        um = self.sample.umpix
        levels = []
        for r, folder in sorted(zip(self.sample.resolutions, self.sample.folders), key=lambda t: float(t[0])):
            f = self.sample.path / folder / f"{stem}.tif"
            if f.exists() and float(r) >= um:
                levels.append(lazy_image(f))
        if not levels:
            QMessageBox.information(self, "CODA", f"No image {stem}.tif in {self.sample.images}.")
        return levels

    def _add_he(self, stem: str, levels: list) -> None:
        um = self.sample.umpix
        replace_layer(self.viewer, f"H&E {stem}", self.viewer.add_image, levels if len(levels) > 1 else levels[0],
                      rgb=True, multiscale=len(levels) > 1, scale=(um, um))

    def show_section(self) -> None:
        stem = self.section.currentText()
        if not stem:
            return
        cls = self.sample.classified / f"{stem}.tif"
        um = self.sample.umpix
        levels = self._he_levels(stem)
        if not levels:
            return
        self.new_view()
        self._add_he(stem, levels)
        self.viewer.reset_view()
        if not cls.exists():
            self.panel.log_info(f"{stem} is not classified yet ({cls} missing)")
            return
        classes, nwhite = self.sample.classes, self.sample.nwhite

        def show(labels):
            replace_layer(self.viewer, f"classification {stem}", self.viewer.add_labels, labels,
                          colormap=class_colormap(classes, hide=(nwhite,)), opacity=0.5, scale=(2 * um, 2 * um))
            self.viewer.reset_view()

        self.panel.run_task(imread_subsampled, (cls, 2), f"loading the classification of {stem}", on_result=show)

    # ------------------------------------------------------------------ correction
    def _set_paint_class(self, index: int) -> None:
        for layer in self.viewer.layers:
            if layer.name.startswith(EDIT_LAYER) and index >= 0:
                layer.selected_label = index + 1

    def edit_classification(self) -> None:
        stem = self.section.currentText()
        if not stem:
            QMessageBox.information(self, "CODA", "Choose a section first.")
            return
        cls = self.sample.classified / f"{stem}.tif"
        if not cls.exists():
            QMessageBox.information(self, "CODA", f"{stem} is not classified yet ({cls} missing).")
            return
        levels = self._he_levels(stem)
        if not levels:
            return
        name = f"{EDIT_LAYER}{stem}"
        unsaved = name in self.viewer.layers and has_unsaved_edits(self.viewer.layers[name])
        self.new_view(keep=(name,) if unsaved else ())  # only the section and its classification while editing
        self._add_he(stem, levels)
        um = self.sample.umpix

        def edit(layer):
            layer.visible = True
            self.viewer.layers.move(self.viewer.layers.index(layer.name), len(self.viewer.layers))
            layer.selected_label = self.paint_class.currentIndex() + 1
            layer.brush_size = 30
            layer.mode = "paint"
            self.viewer.layers.selection.active = layer
            self.viewer.reset_view()
            self.panel.log_info(f"editing the classification of {stem}: paint in the chosen class (or fill a "
                                "region with the bucket), then Save classification")

        if unsaved:  # edits not saved yet: carry on with them
            edit(self.viewer.layers[name])
            return

        def show(labels):
            layer = replace_layer(self.viewer, name, self.viewer.add_labels, labels, editable=True,
                                  colormap=class_colormap(self.sample.classes), opacity=0.5, scale=(um, um))
            edit(layer)

        self.panel.run_task(imread, (cls,), f"loading the classification of {stem}", on_result=show)

    def save_classification(self) -> None:
        import numpy as np

        from ...segmentation.correction import save_classification

        layers = [ly for ly in self.viewer.layers if ly.name.startswith(EDIT_LAYER)]
        layers = [ly for ly in layers if ly.visible] or layers  # the one being edited
        if not layers:
            QMessageBox.information(self, "CODA", "Click 'Edit classification' first.")
            return
        layer = layers[-1]
        stem = layer.name[len(EDIT_LAYER):]
        backup = (self.sample.path / "segmentation_backup" / time.strftime("%Y-%m-%d_%H-%M-%S")
                  / self.sample.classified.name)
        try:
            save_classification(self.sample.classified, stem, np.asarray(layer.data), backup=backup)
        except ValueError as e:
            QMessageBox.warning(self, "CODA", str(e))
            return
        mark_saved(layer)
        self.panel.refresh_status()
        self.refresh()
        if (self.sample.volume / "volume.npz").exists():
            QMessageBox.information(self, "CODA", f"Classification of {stem} saved. The volume was built with the "
                                                  "old one: in the Volume tab, click '1. Register the "
                                                  "classification' (only this section is registered again), "
                                                  "then build the volume again.")
