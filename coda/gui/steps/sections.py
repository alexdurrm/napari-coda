"""Sections tab: order of the sections (image_order.txt), with thumbnails, drag-and-drop and
exclusion of damaged sections."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from qtpy.QtCore import QSize, Qt
from qtpy.QtGui import QIcon, QImage, QPixmap
from qtpy.QtWidgets import QAbstractItemView, QListWidget, QListWidgetItem, QMessageBox

from ...io import find_order_file, read_order_entries, sort_like_file_explorer, write_order_file
from ..forms import StepTab
from ..layers import original_image, replace_layer, thumbnail

SECTION_EXTS = ("ndpi", "svs", "scn", "tif", "jpg")


def section_files(folder: Path) -> list[Path]:
    """Every section file of a sample folder (whole-slide images, else tifs), excluded ones included."""
    folder = Path(folder)
    for ext in SECTION_EXTS:
        files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == "." + ext]
        if files:
            return sort_like_file_explorer(files)
    return []


def ordered_entries(folder: Path) -> list[tuple[Path, bool]]:
    """``(file, excluded)`` in image_order.txt order; files not listed come last."""
    files = section_files(folder)
    order = find_order_file(folder)
    if order is None:
        return [(f, False) for f in files]
    by_key = {f.stem.casefold(): f for f in files}
    out, seen = [], set()
    for name, excluded in read_order_entries(order):
        f = by_key.get(Path(name).stem.casefold())
        if f is not None and f not in seen:
            out.append((f, excluded))
            seen.add(f)
    out += [(f, False) for f in files if f not in seen]
    return out


def _icon(rgb: np.ndarray) -> QIcon:
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    return QIcon(QPixmap.fromImage(img))


class SectionsTab(StepTab):
    def __init__(self, panel):
        super().__init__(panel, "Order of the sections in the stack, first at the top: drag a thumbnail "
                                "up or down to move it, untick a section to leave it out of every step (e.g. "
                                "a damaged one), then save. The order is stored in image_order.txt. "
                                "Double-click a thumbnail to open the original image.")
        self.list = QListWidget()
        self.list.setViewMode(QListWidget.ViewMode.ListMode)  # one column: the order is unambiguous
        self.list.setFlow(QListWidget.Flow.TopToBottom)
        self.list.setWrapping(False)
        self.list.setIconSize(QSize(120, 120))
        self.list.setSpacing(2)
        self.list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.list.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.setMinimumHeight(260)
        self.list.model().rowsMoved.connect(self._renumber)
        self.list.itemDoubleClicked.connect(lambda item: self.panel.guard(lambda: self.show_original(item)))
        box = self.group("Loading order", self.list,
                         self.button("Save order", self.save, "Write the order and exclusions to image_order.txt"),
                         self.button("Reload", self.refresh, "Discard the changes and read image_order.txt again"))
        self.column.setStretchFactor(box, 1)  # the list takes all the height left
        self._thumbs: dict[Path, np.ndarray] = {}

    # ------------------------------------------------------------------ list
    def refresh(self) -> None:
        self.list.clear()
        if self.panel.folder is None:
            return
        for f, excluded in ordered_entries(self.panel.folder):
            item = QListWidgetItem(f.stem)
            item.setData(Qt.ItemDataRole.UserRole, str(f))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsDragEnabled)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsDropEnabled)
            item.setCheckState(Qt.CheckState.Unchecked if excluded else Qt.CheckState.Checked)
            if f in self._thumbs:
                item.setIcon(_icon(self._thumbs[f]))
            self.list.addItem(item)
        self._renumber()
        missing = [f for f, _ in ordered_entries(self.panel.folder) if f not in self._thumbs]
        if missing and not self.panel.runner.busy:
            self.panel.runner.run_task(self._make_thumbnails, (missing,), "section thumbnails",
                                       on_result=self._set_thumbnails)

    def _renumber(self, *args) -> None:
        for i in range(self.list.count()):
            item = self.list.item(i)
            item.setText(f"{i + 1}. {Path(item.data(Qt.ItemDataRole.UserRole)).stem}")

    def entries(self) -> list[tuple[Path, bool]]:
        out = []
        for i in range(self.list.count()):
            item = self.list.item(i)
            out.append((Path(item.data(Qt.ItemDataRole.UserRole)),
                        item.checkState() != Qt.CheckState.Checked))
        return out

    @staticmethod
    def _make_thumbnails(files):
        from ...log import Progress

        import logging

        prog = Progress(logging.getLogger("coda.gui"), len(files), "thumbnails")
        out = {}
        for f in files:
            prog.start(f.name)
            try:
                out[f] = thumbnail(f)
            except Exception as e:  # unreadable file: no icon, the rest still works
                logging.getLogger("coda.gui").warning(f"  no thumbnail for {f.name}: {e}")
            prog.done()
        prog.finish()
        return out

    def _set_thumbnails(self, thumbs: dict) -> None:
        self._thumbs.update(thumbs)
        for i in range(self.list.count()):
            item = self.list.item(i)
            f = Path(item.data(Qt.ItemDataRole.UserRole))
            if f in self._thumbs:
                item.setIcon(_icon(self._thumbs[f]))

    # ------------------------------------------------------------------ actions
    def save(self) -> None:
        folder = self.panel.folder
        if folder is None:
            return
        entries = self.entries()
        if not any(not ex for _, ex in entries):
            QMessageBox.warning(self, "CODA", "Keep at least one section.")
            return
        before = [(f, ex) for f, ex in ordered_entries(folder)]
        if before != entries and self.sample is not None and self.panel.sample.status()["registration"] != "todo":
            answer = QMessageBox.question(
                self, "CODA", "The sections are already registered. Changing the order or the excluded "
                              "sections means registering again (delete the registered folder of the 1x "
                              "images, then run the registration). Save anyway?")
            if answer != QMessageBox.StandardButton.Yes:
                return
        path = write_order_file(folder, [f for f, _ in entries], excluded=[f for f, ex in entries if ex])
        n_out = sum(ex for _, ex in entries)
        self.panel.log_info(f"section order saved to {path}: {len(entries) - n_out} sections"
                            + (f", {n_out} excluded" if n_out else ""))
        self.panel.refresh_status()

    def show_original(self, item) -> None:
        """The original image of the double-clicked section (the previously opened one is closed)."""
        f = Path(item.data(Qt.ItemDataRole.UserRole))
        data, multiscale = original_image(f)
        self.new_view()
        rgb = (data[0] if multiscale else data).shape[-1] in (3, 4)
        replace_layer(self.viewer, f"original: {f.stem}", self.viewer.add_image, data, rgb=rgb,
                      multiscale=multiscale)
        self.viewer.reset_view()
        self.panel.log_info(f"opened {f}")
