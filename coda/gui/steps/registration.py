"""Registration tab: settings, run (coda register), and checks of masks and registration."""
from __future__ import annotations

import logging

import numpy as np
from qtpy.QtCore import QLocale
from qtpy.QtGui import QBrush, QColor
from qtpy.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QHeaderView, QLabel,
                            QMessageBox, QTableWidget, QTableWidgetItem, QWidget)

from ...io import list_images, load_mat
from ..forms import Field, SettingsForm, StepTab
from ..layers import lazy_stack, replace_layer

ELASTIC_ZOOM = 5  # the elastic part is a few pixels: drawn this many times longer

LOW_SCORE = 0.8


AUTO = "auto"
FLIP_CHOICES = {AUTO: None, "flip": True, "no flip": False}


def registration_scores(sample) -> list[dict]:
    """One row per section: name, the section it was registered onto, overlap score."""
    stems_all = [f.stem for f in list_images(sample.reg_images, ("tif", "jpg"))]
    rows = []
    for z, stem in enumerate(stems_all):
        mat = sample.warps / f"{stem}.mat"
        row = {"z": z, "section": stem, "onto": "(not registered)", "score": None}
        if mat.exists() and (sample.warps / "D" / f"{stem}.mat").exists():
            d = load_mat(mat)
            if "T" not in d:
                row["onto"] = "(reference)"
            else:
                krf = int(np.asarray(d.get("krf", -1)).ravel()[0])
                row["onto"] = stems_all[krf] if 0 <= krf < len(stems_all) else "?"
                if "score" in d:
                    row["score"] = float(np.asarray(d["score"]).ravel()[0])
        rows.append(row)
    return rows


class RegistrationTab(StepTab):
    def __init__(self, panel):
        super().__init__(panel, "Aligns every section onto its neighbours (coda register), using the images "
                                "and tissue masks of the Tissue masks tab. Then check the registration below.")
        self.add_form(SettingsForm("Settings", [
            Field("registration", "ihc", "IHC stack", "bool", False, "tick if the stack contains IHC sections"),
            Field("registration", "reference", "Reference section", "int", 0,
                  "1 = first section of the order; 0 = middle of the stack"),
            Field("registration", "method", "Method", "choice", "coda",
                  "coda: CODA's elastic registration (cross-correlation of tiles). simpleitk: CODA's "
                  "rotation/flip search, then SimpleITK refines the alignment and adds a smooth B-spline "
                  "deformation (needs: pip install SimpleITK)", choices=("coda", "simpleitk")),
            Field("registration", "tile", "Elastic tile size (px)", "int", 251, "coda method"),
            Field("registration", "buffer", "Elastic tile buffer (px)", "int", 200, "coda method"),
            Field("registration", "spacing", "Elastic tile spacing (px)", "int", 100, "coda method"),
            Field("registration", "sitk_grid", "B-spline grid (px)", "int", 100,
                  "simpleitk method: distance between control points; smaller = more local deformation"),
            Field("registration", "sitk_iterations", "B-spline iterations", "int", 100, "simpleitk method"),
            Field("registration", "orientations", "Section orientations (°)", "floats", [0, 90, 180, 270],
                  "how the sections can be turned relative to each other on the slides; the registration "
                  "searches starting angles around these only. 0 = all mounted the same way up (~3x faster)"),
            Field("registration", "flip_search", "Try flipped sections", "bool", True,
                  "also try each section flipped vertically (mounted upside down); untick to go faster"),
            Field("registration", "device", "Device", "choice", "",
                  "auto = the GPU if PyTorch sees one (several times faster), else the CPU",
                  choices=("", "cuda", "cpu")),
        ]))
        self.group("Run", "Sections already registered are kept (see 'Fix and redo' below).",
                   self.button("Run registration", self.run, "coda register SAMPLE --skip-downsample"))

        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        for text, slot, tip in (("Sections", self.show_sections, "the 1x images before registration"),
                                ("Tissue masks", self.show_masks, "masks over the 1x images"),
                                ("Registered", self.show_registered, "the registered stack"),
                                ("Displacement", self.show_displacement,
                                 "arrows on the 1x sections: where the registration moves each part of "
                                 "the tissue; dots = tiles used by the elastic registration")):
            rl.addWidget(self.button(text, slot, tip))
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Section", "Registered onto", "Overlap", "Fixes"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.table.setMinimumHeight(220)
        self.table.cellClicked.connect(self._go_to_row)
        self.table.currentCellChanged.connect(lambda row, *_: self._load_fixes(row))
        self.group("Check", row, f"Overlap of the tissue after global registration (below {LOW_SCORE} in red: "
                                 "look at that section). Click a row to show the section.", self.table)
        self._rows: list[dict] = []

        # fixes of the current section, and new registration of the selected ones
        fixes = QWidget()
        fl = QFormLayout(fixes)
        fl.setContentsMargins(0, 0, 0, 0)
        self.fix_section = QLabel("(select a section in the table)")
        self.fix_onto = QComboBox()
        self.fix_onto.setToolTip("section to register onto, between this one and the reference; "
                                 "auto = its neighbour, or one of the next two if the overlap is low")
        self.fix_flip = QComboBox()
        self.fix_flip.addItems(list(FLIP_CHOICES))
        self.fix_flip.setToolTip("auto = flipped vertically if that matches better")
        self.fix_rot_on = QCheckBox("Start rotation (°)")
        self.fix_rot_on.setToolTip("starting angle, counter-clockwise, instead of trying a set of angles "
                                   "around 0, 90, 180 and 270; the registration refines it")
        self.fix_rot = QDoubleSpinBox()
        self.fix_rot.setRange(-360, 360)
        self.fix_rot.setDecimals(1)
        self.fix_rot.setLocale(QLocale.c())
        self.fix_rot_on.toggled.connect(self.fix_rot.setEnabled)
        self.fix_rot.setEnabled(False)
        self.fix_elastic = QCheckBox("Elastic registration")
        self.fix_elastic.setToolTip("untick to keep only the rotation and shift (if the elastic step distorts "
                                    "the tissue)")
        rot = QWidget()
        rl2 = QHBoxLayout(rot)
        rl2.setContentsMargins(0, 0, 0, 0)
        rl2.addWidget(self.fix_rot_on)
        rl2.addWidget(self.fix_rot)
        fl.addRow("Section", self.fix_section)
        fl.addRow("Register onto", self.fix_onto)
        fl.addRow("Flip", self.fix_flip)
        fl.addRow(rot)
        fl.addRow(self.fix_elastic)
        buttons = QWidget()
        bl = QHBoxLayout(buttons)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.addWidget(self.button("Save fixes", self.save_fixes, "write these fixes to coda.toml"))
        bl.addWidget(self.button("Clear fixes", self.clear_fixes, "back to the automatic registration"))
        self.group("Fix and redo",
                   "Fixes are used the next time the section is registered. Select one or more sections "
                   "(Ctrl/Shift+click) and redo them: the sections farther from the reference on the same "
                   "side are redone too, as they were registered onto them.",
                   fixes, buttons,
                   "A wrong tissue mask (fold, debris, pen mark, missing tissue) also gives a wrong "
                   "registration: correct it in the Tissue masks tab first, then redo the section.",
                   self.button("Redo selected sections...", self.redo,
                               "coda register SAMPLE --redo SECTIONS; the previous results are moved to "
                               "SAMPLE/registration_backup"))
        self._set_fix_editor_enabled(False)
        self.finish_layout()

    # ------------------------------------------------------------------ run
    def run(self) -> None:
        if not self.save_forms():
            return
        if self.sample.status()["masks"] == "todo":
            QMessageBox.information(self, "CODA", "Make the images and tissue masks first, and check them "
                                                  "(Tissue masks tab).")
            return
        self.panel.run_cli(["register", self.sample.path, "--skip-downsample"], "registration")

    # ------------------------------------------------------------------ fixes and redo
    def _reference_row(self) -> int | None:
        return next((i for i, r in enumerate(self._rows) if r["onto"] == "(reference)"), None)

    def _set_fix_editor_enabled(self, on: bool) -> None:
        for w in (self.fix_onto, self.fix_flip, self.fix_rot_on, self.fix_elastic):
            w.setEnabled(on)
        self.fix_rot.setEnabled(on and self.fix_rot_on.isChecked())

    def _current_section(self) -> str | None:
        row = self.table.currentRow()
        return self._rows[row]["section"] if 0 <= row < len(self._rows) else None

    def _load_fixes(self, row: int) -> None:
        """Show the saved fixes of the section on ``row`` in the editor."""
        ref = self._reference_row()
        if not (0 <= row < len(self._rows)) or self.sample is None:
            self.fix_section.setText("(select a section in the table)")
            self._set_fix_editor_enabled(False)
            return
        stem = self._rows[row]["section"]
        if ref is None or row == ref:
            self.fix_section.setText(f"{stem} (reference: not moved)" if row == ref else
                                     f"{stem} (run the registration first)")
            self._set_fix_editor_enabled(False)
            return
        self.fix_section.setText(stem)
        fx = next((v for k, v in self.sample.registration_fixes.items() if k.casefold() == stem.casefold()), {})
        # possible targets: from the reference to the section before this one
        step = 1 if row > ref else -1
        targets = [self._rows[i]["section"] for i in range(ref, row, step)]
        self.fix_onto.clear()
        self.fix_onto.addItems([AUTO] + targets)
        onto = str(fx.get("onto", AUTO))
        match = [t for t in targets if t.casefold() == onto.casefold()]
        self.fix_onto.setCurrentText(match[0] if match else AUTO)
        self.fix_flip.setCurrentText({True: "flip", False: "no flip"}.get(fx.get("flip"), AUTO))
        self.fix_rot_on.setChecked("rotation" in fx)
        self.fix_rot.setValue(float(fx.get("rotation", 0)))
        self.fix_elastic.setChecked(bool(fx.get("elastic", True)))
        self._set_fix_editor_enabled(True)

    def editor_fixes(self) -> dict:
        """The fixes shown in the editor, as written in coda.toml."""
        fx = {}
        if self.fix_onto.currentText() not in ("", AUTO):
            fx["onto"] = self.fix_onto.currentText()
        flip = FLIP_CHOICES.get(self.fix_flip.currentText())
        if flip is not None:
            fx["flip"] = flip
        if self.fix_rot_on.isChecked():
            fx["rotation"] = round(float(self.fix_rot.value()), 1)
        if not self.fix_elastic.isChecked():
            fx["elastic"] = False
        return fx

    def save_fixes(self) -> bool:
        stem = self._current_section()
        if stem is None or not self.fix_onto.isEnabled():
            return False
        old = [k for k in self.sample.registration_fixes if k.casefold() == stem.casefold() and k != stem]
        for k in old:  # same section written with another case
            self.sample.set_registration_fixes(k, None)
        self.sample.set_registration_fixes(stem, self.editor_fixes())
        self.refresh_fixes_column()
        return True

    def clear_fixes(self) -> None:
        if self._current_section() is None:
            return
        self.fix_onto.setCurrentText(AUTO)
        self.fix_flip.setCurrentText(AUTO)
        self.fix_rot_on.setChecked(False)
        self.fix_elastic.setChecked(True)
        self.save_fixes()

    def selected_sections(self) -> list[str]:
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
        return [self._rows[r]["section"] for r in rows if 0 <= r < len(self._rows)]

    def redo(self) -> None:
        from ...registration import RegistrationSettingsError, sections_to_redo

        names = self.selected_sections()
        if not names:
            QMessageBox.information(self, "CODA", "Select the sections to redo in the table first.")
            return
        if self.fix_onto.isEnabled():
            self.save_fixes()  # what the editor shows is what will be used
        try:
            todo = sections_to_redo(self.sample.reg_images, names)
        except RegistrationSettingsError as e:
            QMessageBox.warning(self, "CODA", str(e))
            return
        extra = [t for t in todo if t not in names]
        text = (f"Register again: {', '.join(todo)}."
                + (f"\n\n{', '.join(extra)} depend on the selected section(s), so they are redone too."
                   if extra else "")
                + "\n\nTheir previous results are moved to registration_backup in the sample folder. "
                  "Afterwards, run the volume step again to update the registered classification.")
        if QMessageBox.question(self, "CODA", text) != QMessageBox.StandardButton.Yes:
            return
        self.panel.run_cli(["register", self.sample.path, "--redo", *names], "new registration of "
                           + ", ".join(names))

    def refresh_fixes_column(self) -> None:
        from ...registration import describe_fixes

        fixes = {k.casefold(): v for k, v in (self.sample.registration_fixes if self.sample else {}).items()}
        for i, r in enumerate(self._rows):
            text = describe_fixes(fixes.get(r["section"].casefold(), {}))
            item = QTableWidgetItem(text)
            item.setToolTip(text)
            self.table.setItem(i, 3, item)

    # ------------------------------------------------------------------ results
    def refresh(self) -> None:
        self.table.setRowCount(0)
        self._rows = []
        self._load_fixes(-1)
        if self.sample is None or not self.sample.warps.is_dir():
            return
        rows = self._rows = registration_scores(self.sample)
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            score = "" if r["score"] is None else f"{r['score']:.2f}"
            for j, text in enumerate((f"{r['z'] + 1}. {r['section']}", r["onto"], score)):
                item = QTableWidgetItem(text)
                if r["score"] is not None and r["score"] < LOW_SCORE:
                    item.setForeground(QBrush(QColor("#ff5555")))
                self.table.setItem(i, j, item)
        self.refresh_fixes_column()

    def _go_to_row(self, row: int, col: int) -> None:
        if self.viewer.dims.ndim >= 3:
            self.viewer.dims.set_current_step(0, row)

    def _um(self) -> float:
        return float(self.sample.resolutions[-1])

    def _need(self, folder, what) -> list:
        files = list_images(folder, ("tif", "jpg"))
        if not files:
            QMessageBox.information(self, "CODA", f"No {what} yet in {folder}: run the registration first.")
        return files

    _OVERLAYS = ("displacement", f"elastic part (x{ELASTIC_ZOOM})", "elastic tiles")  # drawn on the 1x sections

    def show_sections(self) -> None:
        self.panel.step_tabs["masks"].show_sections(keep=self._OVERLAYS)

    def show_masks(self) -> None:
        self.panel.step_tabs["masks"].show_masks(keep=self._OVERLAYS)

    def show_registered(self) -> None:
        files = self._need(self.sample.registered, "registered images")
        if files:
            um = self._um()
            self.new_view()  # registered images are padded: other layers would not line up
            replace_layer(self.viewer, "registered", self.viewer.add_image, lazy_stack(files),
                          rgb=True, scale=(1, um, um))
            self.viewer.reset_view()

    def show_displacement(self) -> None:
        files = self._need(self.sample.reg_images, "1x images")
        if not files:
            return
        if not self.sample.warps.is_dir():
            QMessageBox.information(self, "CODA", "No registration yet: run the registration first.")
            return
        um = self._um()
        warps = self.sample.warps

        def compute(files):
            from ...registration.check import section_displacement

            results = [section_displacement(f, warps) for f in files]
            flipped = [f.stem for f, d in zip(files, results) if d is not None and d.flipped]
            if flipped:
                logging.getLogger("coda.gui").warning(
                    "flipped by the registration (mounted upside down?), hence their long arrows: "
                    + ", ".join(flipped))
            return results

        def show(results):
            total, elastic, tiles = [], [], []
            for z, d in enumerate(results):
                if d is None:
                    continue
                zs = np.full((len(d.points), 1), z, np.float64)
                start = np.hstack([zs, d.points[:, ::-1]])
                for out, vec in ((total, d.total), (elastic, d.elastic)):
                    out.append(np.stack([start, np.hstack([np.zeros_like(zs), vec[:, ::-1]])], axis=1))
                tiles.append(np.hstack([np.full((len(d.tiles), 1), z, np.float64), d.tiles[:, ::-1]]))
            if not total or not sum(len(v) for v in total):
                QMessageBox.information(self, "CODA", "No registered tissue to show (only the reference?).")
                return
            self.new_view(keep=("sections 1x", "tissue masks"))
            if "sections 1x" not in self.viewer.layers:
                self.show_sections()
            for name, parts, zoom, visible in (("displacement", total, 1, True),
                                               (f"elastic part (x{ELASTIC_ZOOM})", elastic, ELASTIC_ZOOM, False)):
                data = np.concatenate(parts)
                length = np.linalg.norm(data[:, 1, 1:], axis=1)
                replace_layer(self.viewer, name, self.viewer.add_vectors, data, scale=(1, um, um),
                              features={"length (px)": length}, edge_color="length (px)",
                              edge_colormap="turbo", edge_width=1.5, length=zoom, vector_style="arrow",
                              visible=visible)
            tiles = np.concatenate(tiles)
            if len(tiles):
                replace_layer(self.viewer, "elastic tiles", self.viewer.add_points, tiles, scale=(1, um, um),
                              size=4, face_color="yellow", border_color="black", visible=False)

        self.panel.run_task(compute, (files,), "displacement of the registration", on_result=show)
