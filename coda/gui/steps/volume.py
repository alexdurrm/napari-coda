"""Volume tab: register the classification, draw the crop, build the 3D tissue volume (coda volume)
and look at it in 3D."""
from __future__ import annotations

import numpy as np
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (QCheckBox, QDoubleSpinBox, QFormLayout, QLabel, QMessageBox, QSlider, QVBoxLayout,
                            QWidget)

from ...io import imread_subsampled, list_images
from ..forms import Field, SettingsForm, StepTab
from ..layers import class_colormap, crop_from_rectangle, mark_saved, rectangle_from_crop, replace_layer, tag_layer

CROP_LAYER = "volume crop"
CROP_IMAGE = "crop reference (first, middle, last section)"
TISSUE = "tissue volume"
CELLS = "cell volume"


def crop_composite(files, sk: int, nwhite: int) -> np.ndarray:
    """First, middle and last classified sections as the R, G, B channels (as build_tissue_volume shows them)."""
    ims = []
    for f in (files[0], files[len(files) // 2], files[-1]):
        im = imread_subsampled(f, sk).astype(np.int64)
        im[im == nwhite] = 0
        ims.append(im)
    h = min(i.shape[0] for i in ims)
    w = min(i.shape[1] for i in ims)
    im = np.stack([i[:h, :w] for i in ims], axis=2)
    return (im * (255 // max(int(im.max()), 1))).astype(np.uint8)


def volume_scale(sample, z_stretch: float = 1.0) -> tuple[float, float, float]:
    """Voxel size (z, y, x) in µm of the tissue and cell volumes, for the 3D display; ``z_stretch``
    exaggerates the height (display only)."""
    v = sample.section("volume")
    xy = float(v.get("downsample", 4)) * sample.umpix
    return float(v.get("section_spacing", 4)) * float(z_stretch), xy, xy


class VolumeTab(StepTab):
    def __init__(self, panel):
        super().__init__(panel, "Stacks the registered classified sections into a 3D label volume. "
                                "1. register the classification, 2. draw the region to keep, 3. build.")
        self.add_form(SettingsForm("Settings", [
            Field("volume", "downsample", "xy downsampling", "int", 4,
                  "4 on 1 µm/px images -> 4 µm voxels in xy", minimum=1),
            Field("volume", "section_spacing", "Section spacing (µm)", "float", 4,
                  "distance between two consecutive sections, for the 3D display", minimum=0.01),
        ]))
        self.crop_label = QLabel("")
        self.group("Build",
                   self.button("1. Register the classification", self.register,
                               "coda volume SAMPLE --register-only"),
                   self.button("2. Draw the crop", self.draw_crop,
                               "show the first, middle and last sections; draw one rectangle"),
                   self.crop_label,
                   self.button("3. Build the volume", self.build, "coda volume SAMPLE --crop X Y W H"))
        # 3D view: the button, then display controls acting on the view at once (not saved)
        self.z_stretch = QDoubleSpinBox()
        self.z_stretch.setRange(0.1, 200)
        self.z_stretch.setValue(1.0)
        self.z_stretch.setSingleStep(1.0)
        self.z_stretch.setSuffix(" x")
        self.z_stretch.setToolTip("exaggerate the height of the volume (display only; 1 = real proportions)")
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(5, 100)
        self.opacity.setValue(100)
        self.opacity.setToolTip("below 100%: see-through rendering, to see inside the volume")
        self.class_box = QWidget()
        self.class_layout = QVBoxLayout(self.class_box)
        self.class_layout.setContentsMargins(0, 0, 0, 0)
        self.class_checks: list[QCheckBox] = []
        form = QWidget()
        fl = QFormLayout(form)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.addRow("Height stretch", self.z_stretch)
        fl.addRow("Opacity", self.opacity)
        self.group("3D view",
                   self.button("Tissue volume in 3D", self.show_volume),
                   "Display (applied at once, the volume file is not changed):",
                   form, "Classes shown:", self.class_box)
        self.z_stretch.valueChanged.connect(lambda _: self.update_display())
        self.opacity.valueChanged.connect(lambda _: self.update_display())
        self.finish_layout()

    def refresh(self) -> None:
        if self.sample is None:
            return
        names = [c["name"] for c in self.sample.classes]
        if [c.text() for c in self.class_checks] == names:
            return
        for c in self.class_checks:
            self.class_layout.removeWidget(c)
            c.deleteLater()
        self.class_checks = []
        for i, name in enumerate(names, 1):
            c = QCheckBox(name)
            c.setChecked(i != self.sample.nwhite)  # background: transparent by default
            c.toggled.connect(lambda _: self.update_display())
            self.class_layout.addWidget(c)
            self.class_checks.append(c)

    def hidden_classes(self) -> tuple[int, ...]:
        if not self.class_checks:
            return (self.sample.nwhite,)
        return tuple(i for i, c in enumerate(self.class_checks, 1) if not c.isChecked())

    def update_display(self) -> None:
        """Apply the height stretch, opacity and shown classes to the 3D layers."""
        if self.sample is None:
            return
        scale = self._scale()
        if TISSUE in self.viewer.layers:
            layer = self.viewer.layers[TISSUE]
            layer.colormap = class_colormap(self.sample.classes, hide=self.hidden_classes())
            layer.opacity = self.opacity.value() / 100
            layer.rendering = "translucent" if self.opacity.value() < 100 else "iso_categorical"
            layer.scale = scale
        if CELLS in self.viewer.layers:
            self.viewer.layers[CELLS].scale = scale

    def _sk(self) -> int:
        return int(self.sample.section("volume").get("downsample", 4))

    def register(self) -> None:
        if not self.save_forms():
            return
        self.panel.run_cli(["volume", self.sample.path, "--register-only"], "registering the classification")

    def draw_crop(self) -> None:
        if not self.save_forms():
            return
        files = list_images(self.sample.classified / "registeredE", ("tif",))
        if not files:
            QMessageBox.information(self, "CODA", "Register the classification first (button 1).")
            return
        sk, nwhite = self._sk(), self.sample.nwhite
        crop = list(self.sample.section("volume").get("crop", []))

        xy = self._scale()[1:]  # same xy scale as the 3D volume, so the two line up

        def show(composite):
            self.new_view()
            replace_layer(self.viewer, CROP_IMAGE, self.viewer.add_image, composite, rgb=True, scale=xy)
            shapes = replace_layer(self.viewer, CROP_LAYER, self.viewer.add_shapes, ndim=2, scale=xy,
                                   edge_color="yellow", face_color="transparent", edge_width=3)
            if len(crop) == 4:
                shapes.add_rectangles([rectangle_from_crop(crop)], edge_color="yellow", face_color="transparent")
            tag_layer(shapes, editable=True)  # the saved crop: a new rectangle is an unsaved edit
            shapes.mode = "add_rectangle"
            self.viewer.layers.selection.active = shapes
            self.viewer.reset_view()
            self.crop_label.setText("Draw one rectangle on the image (the last one drawn is used), then build.")

        self.panel.run_task(crop_composite, (files, sk, nwhite), "preparing the crop image", on_result=show)

    def current_crop(self) -> list[int] | None:
        if CROP_LAYER not in self.viewer.layers or not len(self.viewer.layers[CROP_LAYER].data):
            return None
        return crop_from_rectangle(self.viewer.layers[CROP_LAYER].data[-1])

    def build(self) -> None:
        if not self.save_forms():
            return
        crop = self.current_crop() or list(self.sample.section("volume").get("crop", []))
        if len(crop) != 4 or crop[2] <= 0 or crop[3] <= 0:
            QMessageBox.information(self, "CODA", "Draw the crop first (button 2).")
            return
        self.sample.update({"volume": {"crop": crop}})
        if CROP_LAYER in self.viewer.layers:
            mark_saved(self.viewer.layers[CROP_LAYER])
        self.crop_label.setText(f"crop x={crop[0]} y={crop[1]} w={crop[2]} h={crop[3]} (saved in coda.toml)")
        self.panel.run_cli(["volume", self.sample.path, "--crop", *crop], "building the volume")

    def _scale(self) -> tuple[float, float, float]:
        return volume_scale(self.sample, self.z_stretch.value())

    def show_volume(self) -> None:
        f = self.sample.volume / "volume.npz"
        if not f.exists():
            QMessageBox.information(self, "CODA", f"{f} does not exist yet.")
            return
        self.refresh()
        classes, nwhite, scale = self.sample.classes, self.sample.nwhite, self._scale()

        def load(path):
            with np.load(path) as z:
                vol = np.ascontiguousarray(np.moveaxis(z["vol"], 2, 0))  # (Z, H, W)
            return vol, np.bincount(vol.ravel(), minlength=len(classes) + 2)

        def show(result):
            vol, counts = result
            self.new_view(keep=(CELLS,), ndisplay=3)  # the cell volume lines up with it
            replace_layer(self.viewer, TISSUE, self.viewer.add_labels, vol,
                          colormap=class_colormap(classes, hide=self.hidden_classes()), scale=scale)
            self.update_display()
            self.viewer.dims.ndisplay = 3
            self.viewer.reset_view()
            total = max(int(counts.sum()), 1)
            parts = [f"{c['name']} {counts[i] / total:.1%}" for i, c in enumerate(classes, 1)]
            self.panel.log_info(f"tissue volume: {vol.shape[0]} sections of {vol.shape[2]} x {vol.shape[1]} voxels "
                                f"({scale[1]:g} x {scale[2]:g} x {scale[0]:g} um); " + ", ".join(parts)
                                + f" ({classes[nwhite - 1]['name']} is transparent)")
            shown = total - int(counts[0]) - int(counts[nwhite])
            if shown == 0:
                QMessageBox.information(
                    self, "CODA", "The volume contains only background (drawn transparent), so the 3D view is "
                    "empty. Check the crop (button 2) and the registered classified images "
                    f"({self.sample.classified / 'registeredE'}).")

        self.panel.run_task(load, (f,), "loading the tissue volume", on_result=show)
