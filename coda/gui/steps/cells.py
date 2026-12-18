"""Cells tab: calibration of nuclear detection in napari (mosaic regions, manual count, check of the
optimised detection, counts imported from other samples), then detection on every section (coda cells)."""
from __future__ import annotations

import numpy as np
from qtpy.QtWidgets import QFileDialog, QLabel, QMessageBox

from ...cells.validation import (cell_cell_dist, counted_mosaics, detect_on_mosaic,
                                 get_nuclear_detection_parameters, import_counts, make_cell_detection_mosaic,
                                 pick_mosaic_sections, remove_imported_counts)
from ...io import ensure_dir, imread, load_mat, save_mat
from ..forms import Field, SettingsForm, StepTab
from ..layers import has_unsaved_edits, mark_saved, replace_layer, stack
from .volume import volume_scale

REGIONS = "mosaic regions (one point per section)"
SECTIONS = "mosaic sections"
MOSAIC = "calibration mosaic"
MANUAL = "manual nuclei"
CHECK = ("found (true positives)", "extra (false positives)", "missed (false negatives)")
ALL_COUNTS = "all hand counts (this sample and imported)"


def points_to_regions(points: np.ndarray, names: list[str]) -> tuple[list, list[int]]:
    """``(regions, sections without a point)`` from (z, row, col) points: the last point of each plane."""
    chosen = {}
    for z, r, c in np.asarray(points, np.float64).reshape(-1, 3):
        chosen[int(round(z))] = (float(c), float(r))
    regions, missing = [], []
    for i, name in enumerate(names):
        if i in chosen:
            regions.append((name, *chosen[i]))
        else:
            missing.append(i + 1)
    return regions, missing


def manual_points_file(sample):
    return sample.mosaic_folder / "manual detection" / "mosaic.mat"


def load_xy(path, key) -> np.ndarray:
    """(N, 2) x, y coordinates from a .mat file, empty if missing."""
    if not path.exists():
        return np.zeros((0, 2))
    return np.asarray(load_mat(path).get(key, np.zeros((0, 2))), np.float64).reshape(-1, 2)


def xy_to_points(xy: np.ndarray) -> np.ndarray:
    return np.asarray(xy, np.float64).reshape(-1, 2)[:, ::-1]  # (x, y) -> napari (row, col)


class CellsTab(StepTab):
    def __init__(self, panel):
        super().__init__(panel, "Optional. Tune the nuclear detection on a mosaic of regions you count by "
                                "hand, then detect the nuclei of every section and build the cell volume. Counts "
                                "made on other samples can be reused: import them, then go to step 4.")
        self.add_form(SettingsForm("Settings", [
            Field("cells", "stain", "Stain", "choice", "HE", choices=("HE", "IHC")),
            Field("cells", "mosaic_grid", "Mosaic grid (n x n regions)", "int", 3, minimum=1, maximum=10),
            Field("cells", "mosaic_half_size", "Region half-size (px)", "int", 100, minimum=10),
        ]))
        self.count_label = QLabel("")
        self.check_label = QLabel("")
        self.check_label.setWordWrap(True)
        self.counts_label = QLabel("")
        self.counts_label.setWordWrap(True)
        self.group("Counts of other samples",
                   "Nuclei already counted on other samples (stained the same way) can be used for this "
                   "one, alone or with a count of this sample: step 4 tunes the detection on all of them.",
                   self.counts_label,
                   self.button("Import the counts of another sample…", self.import_other,
                               "choose the folder of a sample whose nuclei were counted (step 3)"),
                   self.button("Forget the imported counts", self.forget_imported))
        self.group("Calibration",
                   self.button("1. Pick the regions", self.pick_regions,
                               "sections chosen at random; click one point on each (z slider)"),
                   self.button("2. Build the mosaic", self.build_mosaic),
                   self.button("3. Count nuclei", self.count, "click every nucleus of the mosaic"),
                   self.button("Start the count from the automatic detection", self.prefill_count,
                               "after step 4 (or with imported counts): only correct the detected nuclei"),
                   self.count_label,
                   self.button("Save the count", self.save_count),
                   self.button("4. Optimise the detection", self.optimise,
                               "find the detection parameters that best match your count"),
                   self.check_label)
        self.group("All sections",
                   self.button("5. Detect nuclei on every section", self.detect_all,
                               "coda cells SAMPLE (also builds the cell volume after the Volume step)"),
                   self.button("Cell volume in 3D", self.show_cells, "after step 5 and the Volume step"))
        self.finish_layout()
        self._picked: list[str] = []

    def refresh(self) -> None:
        if self.sample is None:
            return
        sources = counted_mosaics(self.sample.mosaic_folder)
        imported = [(n, f) for n, f in sources if n != "this sample"]
        own = "" if any(n == "this sample" for n, _ in sources) else " This sample has no count yet."
        if imported:
            from ...cells.validation import load_count

            text = ", ".join(f"{n} ({len(load_count(f)[1])} nuclei)" for n, f in imported)
            self.counts_label.setText(f"Imported: {text}.{own}")
        else:
            self.counts_label.setText("No imported counts.")

    def import_other(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Sample whose nuclei were counted",
                                                  str(self.sample.path.parent))
        if not folder:
            return
        try:
            done = import_counts(folder, self.sample.mosaic_folder)
        except FileNotFoundError as e:
            QMessageBox.information(self, "CODA", str(e))
            return
        self.refresh()
        if done:
            self.panel.log_info("imported " + ", ".join(f"{n} ({k} nuclei)" for n, k in done)
                                + ": optimise the detection (button 4)")

    def forget_imported(self) -> None:
        remove_imported_counts(self.sample.mosaic_folder)
        self.refresh()

    def _grid(self) -> tuple[int, int]:
        c = self.sample.section("cells")
        return int(c.get("mosaic_grid", 3)), int(c.get("mosaic_half_size", 100))

    # ------------------------------------------------------------------ 1-2 mosaic
    def pick_regions(self) -> None:
        if not self.save_forms():
            return
        num, _ = self._grid()
        try:
            picked = pick_mosaic_sections(self.sample.images, num)
        except FileNotFoundError as e:
            QMessageBox.information(self, "CODA", f"{e}: run the registration first.")
            return
        self._picked = [f.name for f in picked]
        low = [self.sample.reg_images / n for n in self._picked]

        def show(images):
            self.new_view()
            replace_layer(self.viewer, SECTIONS, self.viewer.add_image, images, rgb=True)
            pts = replace_layer(self.viewer, REGIONS, self.viewer.add_points, ndim=3, size=20,
                                face_color="cyan", border_color="black", editable=True)
            pts.mode = "add"
            self.viewer.layers.selection.active = pts
            self.viewer.dims.set_current_step(0, 0)
            self.viewer.reset_view()

        self.panel.run_task(stack, (low,), "loading the sections of the mosaic", on_result=show)
        self.panel.log_info(f"{len(self._picked)} sections picked: click one region on each (move the z slider), "
                            "then build the mosaic")

    def build_mosaic(self) -> None:
        if not self._picked or REGIONS not in self.viewer.layers:
            QMessageBox.information(self, "CODA", "Pick the regions first (button 1).")
            return
        regions, missing = points_to_regions(self.viewer.layers[REGIONS].data, self._picked)
        if missing:
            QMessageBox.information(self, "CODA", "No point yet on section(s) "
                                    + ", ".join(map(str, missing)) + " of the mosaic (z slider).")
            return
        num, sxy = self._grid()
        mark_saved(self.viewer.layers[REGIONS])  # used for the mosaic
        args = (self.sample.images, self.sample.reg_images, num, sxy, None, regions)
        self.panel.run_task(make_cell_detection_mosaic, args, "building the calibration mosaic",
                            log_folder=self.sample.path, on_result=lambda _: self.count())

    # ------------------------------------------------------------------ 3 manual count
    def count(self) -> None:
        mosaic = self.sample.mosaic_folder / "mosaic.tif"
        if not mosaic.exists():
            QMessageBox.information(self, "CODA", "Build the mosaic first (button 2).")
            return
        self.new_view(keep=(MANUAL,))
        replace_layer(self.viewer, MOSAIC, self.viewer.add_image, imread(mosaic), rgb=True)
        if MANUAL in self.viewer.layers and has_unsaved_edits(self.viewer.layers[MANUAL]):
            pts = self.viewer.layers[MANUAL]  # a count in progress: kept as it is
            self.viewer.layers.move(self.viewer.layers.index(MANUAL), len(self.viewer.layers))
        else:
            pts = replace_layer(self.viewer, MANUAL, self.viewer.add_points,
                                xy_to_points(load_xy(manual_points_file(self.sample), "xym")), ndim=2, size=8,
                                face_color="transparent", border_color="cyan", border_width=0.15, editable=True)
            pts.events.data.connect(lambda e: self._update_count())
        pts.visible = True
        pts.mode = "add"
        self.viewer.layers.selection.active = pts
        self.viewer.dims.ndisplay = 2
        self.viewer.reset_view()
        self._update_count()

    def prefill_count(self) -> None:
        """Fill the count with the nuclei found by the current detection, to correct them by hand."""
        params = self.sample.mosaic_folder / "automatic detection" / "optimized_params.mat"
        if not (self.sample.mosaic_folder / "mosaic.tif").exists():
            QMessageBox.information(self, "CODA", "Build the mosaic first (button 2).")
            return
        if not params.exists():
            QMessageBox.information(self, "CODA", "Optimise the detection first (button 4, for example on "
                                    "imported counts).")
            return
        if manual_points_file(self.sample).exists() and QMessageBox.question(
                self, "CODA", "Replace the saved count of this sample by the automatic detection?") \
                != QMessageBox.StandardButton.Yes:
            return

        def show(xy):
            self.count()
            self.viewer.layers[MANUAL].data = xy_to_points(xy)
            self._update_count()
            self.panel.log_info(f"{len(xy)} nuclei detected: delete the wrong ones, add the missed ones, then "
                                "save the count and optimise again")

        self.panel.run_task(detect_on_mosaic, (self.sample.mosaic_folder,), "detecting the nuclei of the mosaic",
                            on_result=show)

    def _update_count(self) -> None:
        n = len(self.viewer.layers[MANUAL].data) if MANUAL in self.viewer.layers else 0
        self.count_label.setText(f"{n} nuclei counted (a few hundred is best). Click to add; select and press "
                                 "Delete to remove; then save.")

    def save_count(self) -> bool:
        if MANUAL not in self.viewer.layers:
            QMessageBox.information(self, "CODA", "Count the nuclei first (button 3).")
            return False
        pts = np.asarray(self.viewer.layers[MANUAL].data, np.float64).reshape(-1, 2)
        out = manual_points_file(self.sample)
        ensure_dir(out.parent)
        save_mat(out, xym=np.round(pts[:, ::-1]))  # (row, col) -> (x, y)
        mark_saved(self.viewer.layers[MANUAL])
        self.panel.log_info(f"{len(pts)} manually counted nuclei saved to {out}")
        return True

    # ------------------------------------------------------------------ 4 optimise
    def optimise(self) -> None:
        if MANUAL in self.viewer.layers and not self.save_count():
            return
        if not counted_mosaics(self.sample.mosaic_folder):
            QMessageBox.information(self, "CODA", "Count and save the nuclei first (button 3), or import the "
                                    "counts of another sample.")
            return
        self.panel.run_task(get_nuclear_detection_parameters, (self.sample.mosaic_folder, False),
                            "optimising nuclear detection", log_folder=self.sample.path,
                            on_result=lambda _: self.show_check())

    def show_check(self) -> None:
        out = self.sample.mosaic_folder / "automatic detection"
        several = (out / "all counts.tif").exists()  # optimised with imported counts
        self.new_view(keep=(MOSAIC, MANUAL))
        if several:  # every count, side by side, as optimised
            auto, manual = load_xy(out / "all counts.mat", "xya"), load_xy(out / "all counts.mat", "xym")
            if MOSAIC in self.viewer.layers:
                self.viewer.layers[MOSAIC].visible = False
            replace_layer(self.viewer, ALL_COUNTS, self.viewer.add_image, imread(out / "all counts.tif"), rgb=True)
        else:
            auto = load_xy(out / "mosaic.mat", "xya")
            manual = load_xy(manual_points_file(self.sample), "xym")
            if ALL_COUNTS in self.viewer.layers:
                self.viewer.layers.remove(ALL_COUNTS)
            if MOSAIC not in self.viewer.layers:
                replace_layer(self.viewer, MOSAIC, self.viewer.add_image,
                              imread(self.sample.mosaic_folder / "mosaic.tif"), rgb=True)
            self.viewer.layers[MOSAIC].visible = True
        if MANUAL in self.viewer.layers:
            self.viewer.layers[MANUAL].visible = False
        found, extra, missed, _ = cell_cell_dist(auto, manual)
        for name, xy, color in zip(CHECK, (found, extra, missed), ("lime", "red", "yellow")):
            replace_layer(self.viewer, name, self.viewer.add_points, xy_to_points(xy), ndim=2, size=8,
                          face_color="transparent", border_color=color, border_width=0.2)
        n = max(len(manual), 1)
        where = "on all the counts (this sample and imported), " if several else ""
        self.check_label.setText(
            where + f"Green: {len(found)} found ({len(found) / n:.0%}), red: {len(extra)} extra ({len(extra) / n:.0%}), "
            f"yellow: {len(missed)} missed ({len(missed) / n:.0%}) out of {len(manual)} counted by hand.")

    # ------------------------------------------------------------------ 5 all sections
    def detect_all(self) -> None:
        if not self.save_forms():
            return
        if not (self.sample.mosaic_folder / "automatic detection" / "optimized_params.mat").exists():
            QMessageBox.information(self, "CODA", "Optimise the detection first (button 4).")
            return
        self.panel.run_cli(["cells", self.sample.path], "nuclear detection")

    def show_cells(self) -> None:
        f = self.sample.volume / "volcell.npz"
        if not f.exists():
            QMessageBox.information(self, "CODA", f"{f} does not exist yet: build the tissue volume (Volume "
                                                  "step), then detect the nuclei (button 5).")
            return
        vt = self.panel.step_tabs.get("volume")
        scale = volume_scale(self.sample, vt.z_stretch.value() if vt is not None else 1.0)
        with np.load(f) as z:
            vol = np.ascontiguousarray(np.moveaxis(z["volcell"], 2, 0))
        hi = max(int(np.percentile(vol[vol > 0], 99)) if np.any(vol) else 1, 1)
        self.new_view(keep=("tissue volume",), ndisplay=3)  # the tissue volume lines up with it
        replace_layer(self.viewer, "cell volume", self.viewer.add_image, vol, colormap="magma",
                      blending="additive", scale=scale, contrast_limits=(0, hi))
        self.viewer.dims.ndisplay = 3
