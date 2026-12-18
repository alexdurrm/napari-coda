"""Main CODA panel docked in napari: sample folder, step status, one tab per step, log and progress."""
from __future__ import annotations

import logging
import time
from pathlib import Path

from qtpy.QtCore import Qt, QUrl
from qtpy.QtGui import QDesktopServices
from qtpy.QtWidgets import (QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QSplitter,
                            QTabWidget, QVBoxLayout, QWidget)

from ..io import ensure_image_order
from ..project import CONFIG_FILE, STEPS, CodaError, Sample, write_config_template
from .logpanel import LogPanel
from .runner import StepRunner
from .steps.annotation import AnnotationTab
from .steps.cells import CellsTab
from .steps.masks import MasksTab
from .steps.registration import RegistrationTab
from .steps.sections import SectionsTab, section_files
from .steps.segmentation import SegmentationTab
from .steps.volume import VolumeTab

log = logging.getLogger("coda.gui")

STATUS_TEXT = {"done": "✔", "partial": "◐", "todo": "○"}
STATUS_TIP = {"done": "done", "partial": "partly done", "todo": "to do"}
TAB_TITLES = {"sections": "Sections", "masks": "Tissue masks", "registration": "Registration",
              "annotation": "Annotation",
              "segmentation": "Segmentation",
              "volume": "Volume", "cells": "Cells"}


class CodaPanel(QWidget):
    """The CODA pipeline in napari. ``napari_viewer`` is passed by napari (plugin) or :func:`launch`."""

    def __init__(self, napari_viewer, sample=None):
        super().__init__()
        self.viewer = napari_viewer
        self.folder: Path | None = None
        self.sample: Sample | None = None
        self.runner = StepRunner(self)

        # sample folder
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("sample folder (the slides of one stack)")
        self.path_edit.returnPressed.connect(lambda: self.open_sample(self.path_edit.text()))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        top = QHBoxLayout()
        top.addWidget(self.path_edit, 1)
        top.addWidget(browse)
        self.init_btn = QPushButton(f"Create settings ({CONFIG_FILE})")
        self.init_btn.setToolTip("Write a commented coda.toml and image_order.txt in the sample folder (coda init)")
        self.init_btn.clicked.connect(self.create_settings)
        self.edit_btn = QPushButton(f"Edit {CONFIG_FILE}")
        self.edit_btn.setToolTip("Open the settings file in your text editor (reloaded after each step)")
        self.edit_btn.clicked.connect(self._edit_config)
        self.reload_btn = QPushButton("Reload")
        self.reload_btn.setToolTip("Read coda.toml and the results on disk again")
        self.reload_btn.clicked.connect(lambda: self.open_sample(self.folder) if self.folder else None)
        actions = QHBoxLayout()
        actions.addWidget(self.init_btn)
        actions.addWidget(self.edit_btn)
        actions.addWidget(self.reload_btn)
        actions.addStretch(1)
        self.info = QLabel("Choose a sample folder.")
        self.info.setWordWrap(True)

        # tabs
        self.tabs = QTabWidget()
        self.step_tabs = {"sections": SectionsTab(self), "masks": MasksTab(self),
                          "registration": RegistrationTab(self),
                          "annotation": AnnotationTab(self), "segmentation": SegmentationTab(self), "volume": VolumeTab(self),
                          "cells": CellsTab(self)}
        for key, tab in self.step_tabs.items():
            self.tabs.addTab(tab, TAB_TITLES[key])
        self.logpanel = LogPanel(self.runner)

        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.tabs)
        split.addWidget(self.logpanel)
        split.setSizes([600, 300])

        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addLayout(actions)
        lay.addWidget(self.info)
        lay.addWidget(split, 1)
        self.setMinimumWidth(460)

        self.runner.finished.connect(self._step_finished)
        self._update_buttons()
        if sample:
            self.open_sample(sample)

    # ------------------------------------------------------------------ sample
    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Sample folder", str(self.folder or Path.home()))
        if folder:
            self.open_sample(folder)

    def open_sample(self, folder) -> None:
        folder = Path(folder).expanduser().resolve() if folder else None
        if folder is None or not folder.is_dir():
            QMessageBox.warning(self, "CODA", f"{folder} is not a folder.")
            return
        self.folder = folder
        self.path_edit.setText(str(folder))
        try:
            self.sample = Sample(folder)
        except CodaError:
            self.sample = None
        n = len(section_files(folder))
        if self.sample is None:
            self.info.setText(f"{n} section file(s). No {CONFIG_FILE} yet: create the settings to start.")
            self.info.setToolTip("")
        else:
            self.info.setText(f"{n} section file(s). Step status in the tab titles: "
                              f"{STATUS_TEXT['done']} done, {STATUS_TEXT['partial']} partly done, "
                              f"{STATUS_TEXT['todo']} to do.")
            self.info.setToolTip(f"Settings: {self.sample.config_file}")
        self._update_buttons()
        for tab in self.step_tabs.values():
            tab.on_sample(self.sample)
        self.refresh_status()

    def create_settings(self) -> None:
        if self.folder is None:
            return
        try:
            write_config_template(self.folder)
        except CodaError as e:
            QMessageBox.warning(self, "CODA", str(e))
            return
        for ext in ("ndpi", "svs", "scn", "tif", "jpg"):
            if ensure_image_order(self.folder, (ext,)):
                break
        self.log_info(f"settings written to {self.folder / CONFIG_FILE}; check the section order, then the "
                      "settings of each tab")
        self.open_sample(self.folder)
        self.tabs.setCurrentWidget(self.step_tabs["sections"])

    def _edit_config(self) -> None:
        if self.sample is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.sample.config_file)))

    def _update_buttons(self) -> None:
        has_folder, has_sample = self.folder is not None, self.sample is not None
        self.init_btn.setVisible(has_folder and not has_sample)
        self.edit_btn.setEnabled(has_sample)
        self.reload_btn.setEnabled(has_folder)
        for key, tab in self.step_tabs.items():
            tab.setEnabled(has_sample or (key == "sections" and has_folder))

    def settings_changed(self) -> None:
        """A tab saved settings: reload them everywhere."""
        if self.sample is not None:
            self.sample.reload()
        self.refresh_status()

    def refresh_status(self) -> None:
        if self.sample is None:
            for i, k in enumerate(STEPS):
                self.tabs.setTabText(i, TAB_TITLES[k])
            return
        status = self.sample.status()
        for i, k in enumerate(STEPS):
            self.tabs.setTabText(i, f"{STATUS_TEXT[status[k]]} {TAB_TITLES[k]}")
            self.tabs.setTabToolTip(i, f"{TAB_TITLES[k]}: {STATUS_TIP[status[k]]}")

    # ------------------------------------------------------------------ running steps
    def guard(self, slot) -> None:
        """Run a button action, reporting problems in a dialog rather than a traceback."""
        try:
            slot()
        except CodaError as e:
            QMessageBox.warning(self, "CODA", str(e))
        except Exception as e:
            log.error(f"{type(e).__name__}: {e}")
            log.debug("traceback:", exc_info=True)
            QMessageBox.warning(self, "CODA", f"{type(e).__name__}: {e}")

    def _check_idle(self) -> bool:
        if self.runner.busy:
            QMessageBox.information(self, "CODA", f"'{self.runner.description}' is still running; wait for it "
                                                  "or cancel it.")
            return False
        return True

    def run_cli(self, args, description: str) -> None:
        """Run ``coda <args>`` in a separate process (log and progress shown below)."""
        if self._check_idle():
            self.runner.run_command(args, self.folder, description)

    def run_task(self, fn, args=(), description: str = "", on_result=None, log_folder=None) -> None:
        """Run ``fn(*args)`` in a background thread, then ``on_result(value)`` in the GUI."""
        if self._check_idle():
            self.runner.run_task(fn, args, description, log_folder=log_folder, on_result=on_result)

    def _step_finished(self, description: str, code: int) -> None:
        if self.sample is not None:
            self.sample.reload()
        self.refresh_status()
        for key, tab in self.step_tabs.items():
            if key != "sections":  # keep unsaved changes of the section order
                tab.refresh()
        if code not in (0, 130):
            QMessageBox.warning(self, "CODA", f"{description} failed: see the messages below "
                                              f"(full details in {self.folder / 'coda.log'}).")

    def log_info(self, message: str) -> None:
        self.logpanel.add_line(time.strftime("%H:%M:%S") + " INFO    " + message)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt name)
        self.runner.close()
        super().closeEvent(event)
