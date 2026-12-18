"""Annotating sections in napari for the segmentation model, and the napari plugins that can help.

Annotations are a napari Labels layer: value *k* = annotation layer *k* (as the layers of an
ImageScope file), 0 = not annotated. They are saved as ``<annotation folder>/labels/<image>.tif``
and read by ``coda segment`` like the .xml files (see :mod:`coda.segmentation.annotations`).

Any Labels layer can be added to the annotations, so napari plugins that make labels help:

* APOC (napari-accelerated-pixel-and-object-classification): draw a few strokes per class, train its
  random-forest pixel classifier, and add its result as annotations ("keep its values");
* micro-sam (Segment Anything for microscopy): click on a structure to get its outline, and add the
  result as one annotation layer ("as layer k").
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("coda.gui")

ANNOTATION_LAYER = "annotations: "

#: napari plugins offered as annotation assistants: {plugin name: (short name, how to install)}
ASSISTANT_PLUGINS = {
    "napari-accelerated-pixel-and-object-classification": (
        "APOC", "pip install napari-accelerated-pixel-and-object-classification  (needs an OpenCL driver)"),
    "micro-sam": ("micro-sam", "conda install -c conda-forge micro_sam  (see the micro-sam documentation)"),
}


def annotation_layer_names(sample) -> list[str]:
    """Description of every annotation layer: ``"1 → epithelium"``, ... (from combine_classes)."""
    s = sample.section("segmentation")
    combine = list(s.get("combine_classes", []))
    ws = list(s.get("annotation_whitespace", []))
    classes = sample.classes
    rule = {0: "tissue only", 1: "whitespace only", 2: "tissue and whitespace"}
    out = []
    for k, c in enumerate(combine, 1):
        name = classes[c - 1]["name"] if 0 < c <= len(classes) else f"class {c}"
        w = rule.get(ws[k - 1], "") if k - 1 < len(ws) else ""
        out.append(f"{k} → {name}" + (f" ({w})" if w else ""))
    return out


def annotation_colormap(sample):
    """napari colormap of the annotation layers, in the colour of the class each one becomes."""
    from napari.utils.colormaps import DirectLabelColormap

    combine = list(sample.section("segmentation").get("combine_classes", []))
    classes = sample.classes
    colors = {None: (0, 0, 0, 0), 0: (0, 0, 0, 0)}
    for k, c in enumerate(combine, 1):
        if 0 < c <= len(classes):
            r, g, b = (int(v) for v in classes[c - 1]["color"])
            if min(r, g, b) > 220:  # white (background) would not show on the slide: grey instead
                r = g = b = 150
            colors[k] = (r / 255, g / 255, b / 255, 1.0)
    return DirectLabelColormap(color_dict=colors)


def annotation_folders(sample) -> dict[str, Path]:
    return sample.annotation_folders()


LABEL_SUFFIXES = (".tif", ".tiff", ".png")


def import_annotation_files(files, folder, sections, n_layers: int) -> tuple[list[str], list[str]]:
    """Copy annotations made elsewhere into the annotation ``folder``.

    ImageScope ``.xml`` files are copied as they are; label images (.tif/.png, value k = annotation
    layer k) are saved as ``labels/<name>.tif``. Each file must be named like a section image (one of
    ``sections``). Returns ``(imported section names, problems)``.
    """
    import shutil

    from ..io import imread
    from ..segmentation import save_label_annotations

    folder = Path(folder)
    by_name = {s.casefold(): s for s in sections}
    done, problems = [], []
    for f in map(Path, files):
        stem = by_name.get(f.stem.casefold())
        if stem is None:
            problems.append(f"{f.name}: no section image named {f.stem}")
            continue
        suffix = f.suffix.lower()
        try:
            if suffix == ".xml":
                folder.mkdir(parents=True, exist_ok=True)
                if f.resolve() != (folder / f"{stem}.xml").resolve():
                    shutil.copy2(f, folder / f"{stem}.xml")
            elif suffix in LABEL_SUFFIXES:
                lab = imread(f)
                if lab.ndim > 2:
                    problems.append(f"{f.name}: not a label image (it has colour channels)")
                    continue
                if lab.max(initial=0) > n_layers:
                    problems.append(f"{f.name}: values up to {int(lab.max())}, but only {n_layers} annotation "
                                    "layers are set")
                    continue
                save_label_annotations(folder, stem, lab)
            else:
                problems.append(f"{f.name}: not an .xml or label image file")
                continue
        except Exception as e:  # unreadable file
            problems.append(f"{f.name}: {e}")
            continue
        done.append(stem)
    return done, problems


def image_folders(sample) -> list[tuple[str, float]]:
    """(folder, microns per pixel) of the downsampled images, finest first."""
    return sorted(((str(f), float(r)) for r, f in zip(sample.resolutions, sample.folders)), key=lambda t: t[1])


def default_annotation_folder(sample) -> str:
    """The folder to annotate on: about 2 µm/px (fine enough for tissue types, and light enough to
    paint in napari), but not finer than the segmentation images."""
    folders = [(f, r) for f, r in image_folders(sample) if r >= sample.umpix - 1e-9]
    if not folders:
        return sample.folders[0]
    return min(folders, key=lambda t: abs(np.log(t[1] / 2.0)))[0]


def load_annotations(sample, stem: str, folder: str, which: str = "training") -> tuple[np.ndarray, str]:
    """Annotations of ``stem`` as a label image the size of ``folder/stem.tif``.

    From the saved label image if any, else from the ImageScope .xml, else empty. Returns
    ``(labels, where they came from)``.
    """
    from ..io import image_size
    from ..segmentation import labels_file, read_label_annotations, xml_to_labels

    image = sample.path / folder / f"{stem}.tif"
    shape = image_size(image)
    um = dict(image_folders(sample))[folder]
    ann = annotation_folders(sample)[which]
    lab = labels_file(ann, stem)
    if lab.exists():
        return read_label_annotations(lab, shape), str(lab)
    xml = ann / f"{stem}.xml"
    if xml.exists():
        order = sample.section("segmentation").get("nesting_order")
        return xml_to_labels(xml, shape, um, order), str(xml)
    return np.zeros(shape, np.uint8), ""


def merge_labels(target: np.ndarray, source, layer: int | None = None) -> int:
    """Copy the labelled pixels of ``source`` into ``target`` (in place), resized to its size.

    ``layer`` None keeps the values of ``source`` (e.g. APOC classes = annotation layers); a number
    puts every labelled pixel in that layer (e.g. objects from micro-sam). Returns the pixel count.
    """
    from ..imutils import imresize

    src = np.asarray(source)
    if src.ndim > 2:
        src = np.squeeze(src)
        if src.ndim > 2:
            raise ValueError("the labels layer has more than 2 dimensions: use a 2D one")
    if src.shape != target.shape:
        src = imresize(src.astype(np.int32), size=target.shape, method="nearest")
    mask = src > 0
    if layer is None:
        if src.max(initial=0) > 255:
            raise ValueError("values above 255 cannot be annotation layers: use 'as layer k'")
        target[mask] = src[mask].astype(target.dtype)
    else:
        target[mask] = layer
    return int(mask.sum())


def assistant_widgets() -> list[tuple[str, str]]:
    """``(plugin, widget)`` of every widget of the installed annotation-assistant plugins."""
    try:
        from npe2 import PluginManager

        pm = PluginManager.instance()
        out = []
        for mf in pm.iter_manifests():
            if mf.name in ASSISTANT_PLUGINS and mf.contributions and mf.contributions.widgets:
                out += [(mf.name, w.display_name) for w in mf.contributions.widgets]
        return out
    except Exception as e:  # npe2 missing or a broken plugin
        log.debug(f"could not list the napari plugins: {e}")
        return []
