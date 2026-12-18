"""Tissue masks tab: downsampled images and tissue masks (coda masks), checked and corrected before the
registration, which relies on them (overlap score, choice of angle and flip, elastic tiles)."""
from __future__ import annotations

import logging
import time

import numpy as np
from qtpy.QtGui import QBrush, QColor
from qtpy.QtWidgets import QCheckBox, QHBoxLayout, QHeaderView, QMessageBox, QTableWidget, QTableWidgetItem, QWidget

from ...io import list_images
from ..forms import Field, SettingsForm, StepTab
from ..layers import has_unsaved_edits, lazy_stack, mark_saved, replace_layer

ODD = "#e0a000"
MASK_LAYER = "edit mask: "


def _row(*widgets) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    for x in widgets:
        lay.addWidget(x)
    return w


class MasksTab(StepTab):
    def __init__(self, panel):
        super().__init__(panel, "Makes the downsampled images and a tissue mask per section (coda masks). The "
                                "registration aligns these masks (its overlap score is their overlap), so check "
                                "them before registering: a mask holding a fold, debris or a pen mark, or "
                                "missing tissue, leads to a wrong or poor registration.")
        self.add_form(SettingsForm("Settings", [
            Field("downsample", "resolutions", "Resolutions (µm/px)", "floats", [1, 2, 10],
                  "tif images created from the slides; the last one is used for registration"),
            Field("downsample", "folders", "Folders", "strs", ["10x", "5x", "1x"], "one per resolution"),
            Field("masks", "threshold", "Tissue threshold", "float", 10,
                  "a pixel is tissue when its colour differs from the background by more than this (0-255): "
                  "higher = less debris and faint tissue, lower = more", maximum=255),
        ]))
        self.skip_downsample = QCheckBox("Skip downsampling (tif folders already made)")
        self.group("Run", "Masks already made are kept: to make some again (e.g. with another threshold), "
                          "select them below and click 'Recompute selected'.",
                   self.skip_downsample, self.button("Make images and masks", self.run, "coda masks SAMPLE"))

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Section", "Tissue", "Neighbours", "Registered"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.table.setMinimumHeight(220)
        self.table.cellClicked.connect(self._go_to_row)
        self._rows: list[dict] = []
        self.group("Check",
                   self.button("Show sections and masks", self.show_masks, "the 1x sections with their masks"),
                   "Part of the image covered by the mask, and the median of the neighbouring sections. In "
                   "orange: more than twice larger or smaller than its neighbours, look at it. Click a row to "
                   "go to that section.", self.table)

        self.group("Correct",
                   "Select one or more sections (Ctrl/Shift+click), then either recompute their masks with the "
                   "threshold above, or edit one by hand: the napari brush paints tissue (label 1), the eraser "
                   "removes. Previous masks are moved to registration_backup. Sections already registered "
                   "must then be registered again (Registration tab, 'Redo selected sections').",
                   _row(self.button("Recompute selected", self.recompute,
                                    "coda masks SAMPLE --redo SECTIONS (with the threshold above)"),
                        self.button("Edit mask", self.edit_mask, "correct the mask of the selected section"),
                        self.button("Save mask", self.save_mask, "replace the mask with the edited one")))
        self.finish_layout()

    # ------------------------------------------------------------------ run
    def run(self) -> None:
        if not self.save_forms():
            return
        args = ["masks", self.sample.path]
        if self.skip_downsample.isChecked():
            args.append("--skip-downsample")
        self.panel.run_cli(args, "tissue masks")

    def selected_sections(self) -> list[str]:
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
        if not rows and 0 <= self.table.currentRow() < len(self._rows):
            rows = [self.table.currentRow()]
        return [self._rows[r]["section"] for r in rows if 0 <= r < len(self._rows)]

    def recompute(self) -> None:
        names = self.selected_sections()
        if not names:
            QMessageBox.information(self, "CODA", "Select the sections in the table first.")
            return
        if not self.save_forms():
            return
        text = (f"Compute the masks of {', '.join(names)} again with threshold {self.sample.mask_threshold:g}?"
                "\n\nThe previous masks are moved to registration_backup in the sample folder.")
        if QMessageBox.question(self, "CODA", text) != QMessageBox.StandardButton.Yes:
            return
        self.panel.run_cli(["masks", self.sample.path, "--skip-downsample", "--redo", *names],
                           "new masks of " + ", ".join(names))

    # ------------------------------------------------------------------ table
    def refresh(self) -> None:
        from ...registration import tissue_mask_stats

        self.table.setRowCount(0)
        self._rows = []
        if self.sample is None:
            return
        files = list_images(self.sample.reg_images, ("tif",))
        if not files:
            return
        stats = tissue_mask_stats(self.sample.reg_images, [f.name for f in files])
        D = self.sample.warps / "D"
        self.table.setRowCount(len(files))
        for i, (f, st) in enumerate(zip(files, stats)):
            reg = (D / f"{f.stem}.mat").exists()
            self._rows.append({"section": f.stem, **st, "registered": reg})
            pct = "(no mask)" if st["fraction"] is None else f"{st['fraction'] * 100:.1f}%"
            med = "" if st["median"] is None else f"{st['median'] * 100:.1f}%"
            for j, text in enumerate((f"{i + 1}. {f.stem}", pct, med, "yes" if reg else "")):
                item = QTableWidgetItem(text)
                if st["odd"]:
                    item.setForeground(QBrush(QColor(ODD)))
                    item.setToolTip("much larger or smaller than its neighbours: check it")
                self.table.setItem(i, j, item)

    def _go_to_row(self, row: int, col: int) -> None:
        if self.viewer.dims.ndim >= 3:
            self.viewer.dims.set_current_step(0, row)

    # ------------------------------------------------------------------ views
    def _um(self) -> float:
        return float(self.sample.resolutions[-1])

    def _need(self, folder, what) -> list:
        files = list_images(folder, ("tif", "jpg"))
        if not files:
            QMessageBox.information(self, "CODA", f"No {what} yet in {folder}: click 'Make images and masks' "
                                                  "(Tissue masks tab) first.")
        return files

    def show_sections(self, keep=()) -> None:
        """The 1x sections (with their tissue masks if shown; ``keep``: more layers to keep)."""
        files = self._need(self.sample.reg_images, "1x images")
        if files:
            self.new_view(keep=("tissue masks", *keep))
            replace_layer(self.viewer, "sections 1x", self.viewer.add_image, lazy_stack(files),
                          rgb=True, scale=(1, self._um(), self._um()))
            if "tissue masks" in self.viewer.layers:  # on top
                self.viewer.layers.move(self.viewer.layers.index("tissue masks"), len(self.viewer.layers))
            self.viewer.reset_view()

    def show_masks(self, keep=()) -> None:
        """The tissue masks over the 1x sections."""
        files = self._need(self.sample.reg_images / "TA", "tissue masks")
        if not files:
            return
        self.new_view(keep=("sections 1x", *keep))
        if "sections 1x" not in self.viewer.layers:
            self.show_sections(keep=keep)
        um = self._um()
        masks = (lazy_stack(files, fill=0) > 0).astype(np.uint8)
        replace_layer(self.viewer, "tissue masks", self.viewer.add_labels, masks, scale=(1, um, um), opacity=0.4)
        self.viewer.layers["sections 1x"].visible = True

    # ------------------------------------------------------------------ editing
    def edit_mask(self) -> None:
        from ...io import imread

        names = self.selected_sections()
        if not names:
            QMessageBox.information(self, "CODA", "Select a section in the table first.")
            return
        stem = names[0]
        files = [f for f in list_images(self.sample.reg_images, ("tif", "jpg")) if f.stem == stem]
        if not files:
            QMessageBox.information(self, "CODA", f"No 1x image of {stem}.")
            return
        im = imread(files[0])
        ta = self.sample.reg_images / "TA" / f"{stem}.tif"
        mask = (imread(ta) > 0).astype(np.uint8) if ta.exists() else np.zeros(im.shape[:2], np.uint8)
        um = self._um()
        name = f"{MASK_LAYER}{stem}"
        unsaved = name in self.viewer.layers and has_unsaved_edits(self.viewer.layers[name])
        self.new_view(keep=(name,) if unsaved else ())  # only the section and its mask while editing
        replace_layer(self.viewer, f"section: {stem}", self.viewer.add_image, im, rgb=im.ndim == 3, scale=(um, um))
        if unsaved:  # edits not saved yet: carry on with them
            labels = self.viewer.layers[name]
            labels.visible = True
            self.viewer.layers.move(self.viewer.layers.index(name), len(self.viewer.layers))
        else:
            labels = replace_layer(self.viewer, name, self.viewer.add_labels, mask, scale=(um, um), opacity=0.4,
                                   editable=True)
        labels.selected_label = 1
        labels.brush_size = 20
        labels.mode = "paint"
        self.viewer.dims.ndisplay = 2
        self.viewer.reset_view()
        self.viewer.layers.selection.active = labels
        logging.getLogger("coda.gui").info(
            f"editing the tissue mask of {stem}: paint the tissue with label 1, erase the rest "
            f"(eraser, or fill a region with label 0), then Save mask")

    def save_mask(self) -> None:
        from ...registration import check_tissue_masks, save_tissue_mask

        layers = [ly for ly in self.viewer.layers if ly.name.startswith(MASK_LAYER)]
        layers = [ly for ly in layers if ly.visible] or layers  # the one being edited
        if not layers:
            QMessageBox.information(self, "CODA", "Click 'Edit mask' first.")
            return
        layer = layers[-1]
        stem = layer.name[len(MASK_LAYER):]
        backup = (self.sample.path / "registration_backup" / time.strftime("%Y-%m-%d_%H-%M-%S")
                  / self.sample.reg_images.name / "TA")
        save_tissue_mask(self.sample.reg_images, stem, np.asarray(layer.data), backup=backup)
        mark_saved(layer)
        names = [f"{f.stem}.tif" for f in list_images(self.sample.reg_images, ("tif",))]
        check_tissue_masks(self.sample.reg_images, names)
        if "tissue masks" in self.viewer.layers:
            self.show_masks()
        self.panel.refresh_status()
        self.refresh()
        if not (self.sample.warps / "D" / f"{stem}.mat").exists():
            return
        d = self.sample.warps / f"{stem}.mat"
        from ...io import load_mat

        if d.exists() and "T" not in load_mat(d):
            QMessageBox.information(self, "CODA", f"Mask of {stem} saved. It is the reference section: to use "
                                                  "the new mask, register the whole stack again (delete the "
                                                  "1x/registered folder, then Run registration).")
        else:
            QMessageBox.information(self, "CODA", f"Mask of {stem} saved. It was registered with the old mask: "
                                                  "in the Registration tab, select it and click 'Redo selected "
                                                  "sections...'.")
