"""Annotations -> label masks -> annotation bounding-box tiles
(ports of load_xml_file / xml2struct2, calculate_tissue_space, fill_annotations_file,
save_annotation_bounding_boxes and load_xml_loop).

Two annotation formats are read, per image of the annotation folder:

* ``<image>.xml``: Aperio ImageScope outlines, one ImageScope layer per annotation layer;
* ``labels/<image>.tif``: a label image (e.g. painted in napari, or exported from QuPath, APOC,
  micro-sam ...), where pixel value *k* means annotation layer *k* and 0 means not annotated. It
  can be smaller than the image (annotated on a lower-resolution copy): it is resized to the image.

Both go through the same rules (whitespace, nesting order, combined classes). When an image has
both, the label image is used.
"""
from __future__ import annotations

import logging
import shutil
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from ..imutils import bwareaopen, bwlabel, disk, imclose, imfill_holes
from ..io import ensure_dir, file_mtime_str, imread, imwrite, list_files
from ..log import Progress

log = logging.getLogger(__name__)

ANN_FILE = "annotations.npz"
LABELS_DIR = "labels"

# WS = (annotation_whitespace, add_whitespace_to, nesting_order, combine_classes); see
# coda.segmentation.pipeline.SegmentationConfig for the meaning of each list.


# ---------------------------------------------------------------------------
# per-image annotation datafile (replaces annotations.mat)
# ---------------------------------------------------------------------------
def load_annotation_data(outpth) -> dict:
    f = Path(outpth) / ANN_FILE
    if not f.exists():
        return {}
    out = {}
    with np.load(f, allow_pickle=True) as z:
        for k in z.files:
            v = z[k]
            if v.ndim == 0:
                v = v.item()
            elif v.dtype == object:
                v = list(v)
            out[k] = v
    return out


def save_annotation_data(outpth, **updates) -> None:
    data = load_annotation_data(outpth)
    data.update(updates)
    arrays = {}
    for k, v in data.items():
        if isinstance(v, (list, tuple)):
            v = np.array([str(s) for s in v], dtype=object)
        arrays[k] = np.asarray(v) if not isinstance(v, np.ndarray) else v
    np.savez(Path(outpth) / ANN_FILE, **arrays)


# ---------------------------------------------------------------------------
def load_xml_file(outpth, xmlfile, dm: str | None = None):
    """Read an ImageScope XML file. Returns ``(xyout, reduce_annotations)``.

    ``xyout`` is N x 4: [layer, region, x, y] with layer/region 1-based and the
    coordinates multiplied by the file's ``MicronsPerPixel`` (i.e. in microns).
    The result is stored in ``outpth/annotations.npz``.
    """
    log.debug(f"  1/3 reading annotations from {Path(xmlfile).name}")
    root = ET.parse(str(xmlfile)).getroot()
    try:
        reduce_annotations = float(root.get("MicronsPerPixel"))
        if not np.isfinite(reduce_annotations):
            raise ValueError
    except (TypeError, ValueError):
        reduce_annotations = 1.0
    rows = []
    for layer, ann in enumerate(root.findall("Annotation"), start=1):
        regions = ann.find("Regions")
        if regions is None:
            continue
        for kr, region in enumerate(regions.findall("Region"), start=1):
            verts = region.find("Vertices")
            if verts is None:
                continue
            for v in verts.findall("Vertex"):
                try:
                    rows.append([layer, kr, float(v.get("X")), float(v.get("Y"))])
                except (TypeError, ValueError):
                    continue
    xyout = np.array(rows, dtype=np.float64).reshape(-1, 4)
    if xyout.size:
        xyout[:, 2:4] *= reduce_annotations
    save_annotation_data(outpth, xyout=xyout, reduce_annotations=reduce_annotations, dm="" if dm is None else dm)
    return xyout, reduce_annotations


def calculate_tissue_space(pth, imnm: str):
    """Load image ``imnm`` (tif/jp2/jpg) from ``pth`` and load-or-create its tissue mask in ``pth/TA``."""
    pth = Path(pth)
    outpth = ensure_dir(pth / "TA")
    im0 = None
    for ext in ("tif", "jp2", "jpg"):
        f = pth / f"{imnm}.{ext}"
        if f.exists():
            im0 = imread(f)
            break
    if im0 is None:
        raise FileNotFoundError(f"{imnm}.(tif|jp2|jpg) not found in {pth}")
    ta_file = outpth / f"{imnm}.tif"
    if ta_file.exists():
        TA = imread(ta_file)
        log.debug(f"  tissue mask loaded from {ta_file}")
        return im0, TA, outpth
    TA = im0[..., 1] < 220
    TA = imclose(TA, disk(1))
    TA = bwareaopen(TA, 4)
    imwrite(ta_file, TA.astype(np.uint8))
    return im0, TA, outpth


def _format_white(J0: dict, Ig: np.ndarray, WS, szz) -> np.ndarray:
    ws, wsa0, wsorder, wsnew = WS
    wsa = int(wsa0[0])
    wsfat = int(wsa0[1]) if len(wsa0) > 1 else 0
    Jws = np.zeros(szz, dtype=np.int32)
    for k in wsorder:
        k = int(k)
        if k not in J0:
            continue
        ii = J0[k]
        iiNW = ii & ~Ig
        iiW = ii & Ig
        w = ws[k - 1]
        if w == 0:        # remove whitespace and add it to class wsa
            Jws[iiNW] = k
            Jws[iiW] = wsa
        elif w == 1:      # keep only whitespace
            Jws[iiW] = k
            Jws[iiNW] = wsfat
        elif w == 2:      # keep both
            Jws[ii] = k
        elif w > 10:
            Jws[iiW] = k
            Jws[iiNW] = w - 10
    J = np.zeros(szz, dtype=np.int32)
    for k in range(1, int(Jws.max()) + 1):
        J[Jws == k] = int(wsnew[k - 1])
    return J


def rasterize_outlines(xyout, szz, umpix: float, kpb: int = 1, name: str = "") -> dict[int, np.ndarray]:
    """Filled mask of every annotation layer: ``{layer: bool H x W}``.

    ``xyout`` is N x 4 [layer, region, x, y] in microns (:func:`load_xml_file`), ``umpix`` the
    microns per pixel of the image of size ``szz``.
    """
    xyout = np.asarray(xyout, np.float64).reshape(-1, 4).copy()
    xyout[:, 2:4] = np.round(xyout[:, 2:4] / umpix)
    H, W = szz
    outpth = Path(name)
    J = {}
    for k in np.unique(xyout[:, 0]).astype(int):
        bw = np.zeros(szz, dtype=bool)
        xyz = xyout[xyout[:, 0] == k]
        for pp in np.unique(xyz[:, 1]).astype(int):
            if pp == 0:
                continue
            pts = xyz[xyz[:, 1] == pp][:, 2:4]
            xyv = np.vstack([pts, pts[:1]])
            d = np.sqrt(np.sum(np.diff(xyv, axis=0) ** 2, axis=1))
            keep = np.concatenate([d != 0, [True]])
            xyv = xyv[keep]
            d = d[d != 0]
            if d.size == 0:
                continue
            ssd = np.concatenate([[0.0], np.cumsum(d)])
            ss0 = np.arange(1.0, np.ceil(ssd[-1]) + 1e-9, 0.49)
            ss0 = ss0[ss0 <= ssd[-1]]
            xnew = np.round(np.interp(ss0, ssd, xyv[:, 0])).astype(int)
            ynew = np.round(np.interp(ss0, ssd, xyv[:, 1])).astype(int)
            if xnew.size == 0:
                continue
            if xnew.min() < 0 or ynew.min() < 0 or xnew.max() >= W or ynew.max() >= H:
                log.warning(f"  an annotation of layer {k} in {outpth.name} goes outside the image "
                            f"({W} x {H} px at {umpix:g} um/px) and is ignored: is umpix right?")
                continue
            bw[ynew, xnew] = True
        bw = imfill_holes(bw)
        if not kpb:
            bw[:401, :] = False
            bw[:, :401] = False
            bw[-402:, :] = False
            bw[:, -402:] = False
        J[int(k)] = bw
    return J


def fill_annotations_file(I, outpth, WS, umpix: float, TA, kpb: int = 0, layers=None) -> np.ndarray:
    """Label image of the annotations, applying the whitespace rules in ``WS``.

    The annotation layers come from ``layers`` (``{layer: bool mask}``, e.g. a label image) or else
    from the XML outlines stored in ``outpth`` (in microns; ``umpix`` = microns per pixel of ``I``).
    """
    outpth = Path(outpth)
    log.debug("  2/3 interpolating and filling the annotated regions")
    szz = tuple(np.asarray(I).shape[:2])
    if layers is None:
        data = load_annotation_data(outpth)
        xyout = np.asarray(data.get("xyout", np.zeros((0, 4))), np.float64).reshape(-1, 4)
        if xyout.size == 0:
            return np.zeros(szz, dtype=np.int32)
        layers = rasterize_outlines(xyout, szz, umpix, kpb, outpth.name)
    TA = np.asarray(TA) > 0
    TA = bwareaopen(TA, 30)
    Ig = ~TA  # whitespace
    J = _format_white(layers, Ig, WS, szz)
    imwrite(outpth / "view_annotations_raw.tif", J.astype(np.uint8))
    return J


# ---------------------------------------------------------------------------
# label-image annotations
# ---------------------------------------------------------------------------
def labels_file(folder, stem: str) -> Path:
    """Where the label-image annotations of image ``stem`` are stored in an annotation folder."""
    return Path(folder) / LABELS_DIR / f"{stem}.tif"


def read_label_annotations(path, shape=None) -> np.ndarray:
    """Label image of annotation layers (0 = not annotated), resized to ``shape`` (H, W) if given."""
    from ..imutils import imresize

    lab = np.asarray(imread(path))
    if lab.ndim == 3:
        lab = lab[..., 0]
    lab = lab.astype(np.uint8, copy=False)
    if shape is not None and lab.shape[:2] != tuple(shape[:2]):
        lab = imresize(lab, size=tuple(shape[:2]), method="nearest")
    return lab


def label_layers(lab) -> dict[int, np.ndarray]:
    """``{layer: bool mask}`` of a label image (as :func:`rasterize_outlines` gives for XML)."""
    lab = np.asarray(lab)
    return {int(k): lab == k for k in np.unique(lab) if k > 0}


def save_label_annotations(folder, stem: str, labels) -> Path:
    """Write the label-image annotations of image ``stem`` (values = annotation layers)."""
    out = labels_file(folder, stem)
    ensure_dir(out.parent)
    lab = np.asarray(labels)
    if lab.max(initial=0) > 255:
        raise ValueError("annotation layers must be numbered 1 to 255")
    imwrite(out, lab.astype(np.uint8))
    n = int((lab > 0).sum())
    log.info(f"annotations of {stem} saved: {n:,} annotated pixels in layers "
             f"{sorted(int(k) for k in np.unique(lab) if k > 0)} -> {out}")
    return out


def xml_to_labels(xmlfile, shape, umpix: float, nesting_order=None) -> np.ndarray:
    """ImageScope XML outlines as a label image of ``shape`` (H, W) at ``umpix`` microns per pixel.

    Where layers overlap, the later one in ``nesting_order`` (bottom -> top) wins, as in training.
    Used to edit XML annotations in napari.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        xyout, _ = load_xml_file(tmp, xmlfile)
    layers = rasterize_outlines(xyout, tuple(shape[:2]), umpix, 1, Path(xmlfile).name)
    order = [int(k) for k in (nesting_order or sorted(layers))]
    order += [k for k in sorted(layers) if k not in order]
    lab = np.zeros(tuple(shape[:2]), np.uint8)
    for k in order:
        if k in layers:
            lab[layers[k]] = k
    return lab


def annotation_sources(pth) -> dict[str, Path]:
    """Annotation file of each image in an annotation folder: ``{image stem: .xml or labels/.tif}``.

    The label image wins when an image has both.
    """
    pth = Path(pth)
    out = {f.stem: f for f in list_files(pth, "xml")} if pth.is_dir() else {}
    lab_dir = pth / LABELS_DIR
    if lab_dir.is_dir():
        for f in list_files(lab_dir, "tif"):
            if f.stem in out:
                log.debug(f"  {f.stem}: label image {f.name} used instead of {out[f.stem].name}")
            out[f.stem] = f
    return out


def _as_uint8(a) -> np.ndarray:
    """``np.clip(a, 0, 255).astype(np.uint8)`` without a copy when ``a`` is already uint8."""
    a = np.asarray(a)
    return a if a.dtype == np.uint8 else np.clip(a, 0, 255).astype(np.uint8)


def save_annotation_bounding_boxes(im, outpth, nm0: str, numclass: int, pthcheck=None, imnm: str | None = None,
                                   classcheck: int | None = None):
    """Crop every connected annotation group of the label image into H&E / label tile pairs.

    Returns ``(numann, ctlist)``: pixel count of each class per tile (n_tiles x numclass)
    and the list of tile image paths. The groups are found in one labelling pass (their bounding boxes
    with ``ndimage.find_objects``), and the tiles are written in parallel threads.
    """
    outpth = Path(outpth)
    log.debug("  3/3 cutting bounding-box tiles around the annotations")
    outim = None
    if classcheck is not None and pthcheck is not None:
        outim = ensure_dir(Path(pthcheck) / f"checkclass_{classcheck}")

    im = np.asarray(im)  # no float copy of the whole slide: the crops are converted one by one
    lab_file = outpth / "view_annotations.tif"
    if not lab_file.exists():
        lab_file = outpth / "view_annotations_raw.tif"
    imlabel = _as_uint8(imread(lab_file))

    pthbb = outpth / f"{nm0}_boundbox"
    pthim = pthbb / "im"
    pthlabel = pthbb / "label"
    for p in (pthim, pthlabel):
        if p.exists():
            shutil.rmtree(p)
        ensure_dir(p)

    tmp = imclose(imlabel > 0, disk(10))
    tmp = imfill_holes(tmp)
    tmp = bwareaopen(tmp, 300)
    L, nL = bwlabel(tmp)
    del tmp
    numann = np.zeros((nL, numclass), dtype=np.int64)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = []
        for pk, sl in enumerate(ndi.find_objects(L), start=1):
            if sl is None:
                continue
            mask = L[sl] == pk
            tmplabel = imlabel[sl] * mask
            tmpim = _as_uint8(im[sl])
            nm = f"{pk:05d}"
            jobs.append(pool.submit(imwrite, pthim / f"{nm}.tif", tmpim))
            jobs.append(pool.submit(imwrite, pthlabel / f"{nm}.tif", tmplabel))
            if outim is not None and (tmplabel == classcheck).sum() > 0:
                nn = len(list(outim.glob(f"*{imnm}*"))) + 1
                imwrite(outim / f"{imnm}_{nn:03d}.jpg", tmpim)
            counts = np.bincount(tmplabel.ravel(), minlength=numclass + 1)
            numann[pk - 1] = counts[1: numclass + 1]
        for job in jobs:
            job.result()  # raise any writing error
    ctlist = list_files(pthim, "tif")
    save_annotation_data(outpth, numann=numann, ctlist=[str(p) for p in ctlist], bb=1)
    return numann, ctlist


CHECK_STYLE = 2  # version of the check images: older ones are drawn again


def _display_colors(cmap) -> np.ndarray:
    """Class colours for drawing over H&E: near-white classes (background) in grey, else invisible."""
    cols = np.asarray(cmap, np.float64).reshape(-1, 3).copy()
    cols[cols.min(axis=1) > 220] = 150
    return cols


def annotation_overlay(im, J, cmap, class_names=None, ds: int = 2, alpha: float = 0.5) -> np.ndarray:
    """Check image of annotations: the H&E (every ``ds``-th pixel) with each annotated pixel filled at
    ``alpha`` in the colour of its class, a thin dark outline around the annotated areas, and a legend band
    on top. ``J``: labels, class k = value k.

    Each pixel shows its own class, so a painted region split by the whitespace rules (e.g. part of it
    turned into background) shows as a mix of colours."""
    import cv2

    I = np.asarray(im)[::ds, ::ds]
    if I.ndim == 2:
        I = np.repeat(I[..., None], 3, axis=2)
    out = np.ascontiguousarray(I[..., :3] if I.dtype == np.uint8 else np.clip(I[..., :3], 0, 255).astype(np.uint8))
    Jd = np.asarray(J)[::ds, ::ds]
    cols = _display_colors(cmap)
    H, W = Jd.shape
    thick = max(1, int(round(max(H, W) / 3000)))
    present = np.bincount(Jd.ravel().astype(np.int64), minlength=len(cols) + 1)
    for k, col in enumerate(cols, start=1):
        if present[k]:
            m = Jd == k
            out[m] = (out[m] * (1 - alpha) + col * alpha).astype(np.uint8)
    # outline of the annotated areas (small gaps closed, so that speckles inside do not get outlined)
    area = imclose(Jd > 0, disk(3 * thick))
    contours, _ = cv2.findContours(area.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (40, 40, 40), thick)

    # legend: a white band with a swatch and the name of each class
    names = list(class_names) if class_names is not None else []
    band_h = max(40, H // 30)
    band = np.full((band_h, W, 3), 255, np.uint8)
    scale = band_h / 60
    x = band_h // 3
    for k, col in enumerate(cols, start=1):
        name = names[k - 1] if k - 1 < len(names) else f"class {k}"
        text = f"{k} {name}" + ("" if present[k] else " (none)")
        s0 = band_h // 2
        if x + s0 > W:
            break
        cv2.rectangle(band, (x, band_h // 4), (x + s0, band_h // 4 + s0), tuple(int(c) for c in col), -1)
        cv2.rectangle(band, (x, band_h // 4), (x + s0, band_h // 4 + s0), (0, 0, 0), max(1, thick // 2))
        cv2.putText(band, text, (x + s0 + band_h // 6, int(band_h * 0.68)), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (0, 0, 0), max(1, int(round(scale * 2))), cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, int(round(scale * 2))))
        x += s0 + band_h // 6 + tw + band_h // 2
    return np.vstack([band, out])


def load_annotation_loop(pth, pthim, WS, umpix: float, nm: str, numclass: int, cmap,
                         classcheck: int | None = None, class_names=None):
    """Load the annotations of every image in ``pth`` (.xml and ``labels/*.tif``), build label masks
    and bounding-box tiles.

    Returns ``(ctlist0, numann0)`` for all images: list of tile paths and the stacked per-tile class counts.
    A check image of each section (``check_annotations/<image>.jpg``: the annotations over the H&E, see
    :func:`annotation_overlay`) is written for checking them.
    """
    pth = Path(pth)
    pthim = Path(pthim)
    sources = annotation_sources(pth)
    numann0 = []
    ctlist0 = []
    outim = ensure_dir(pth / "check_annotations")
    if not sources:
        log.warning(f"no annotations in {pth} (.xml files, or label images in {pth / LABELS_DIR})")
    prog = Progress(log, len(sources), f"annotations in {pth.name}")
    for imnm, f in sources.items():
        prog.start(f.name)
        outpth = ensure_dir(pth / "data" / imnm)
        date_modified = f"{f.suffix}:{file_mtime_str(f)}"
        data = load_annotation_data(outpth)
        if data.get("dm", "") == date_modified and int(data.get("bb", 0)) == 1:
            check = outim / f"{imnm}.jpg"
            lab = outpth / "view_annotations.tif"
            if (int(data.get("check_style", 0)) != CHECK_STYLE or not check.exists()) and lab.exists():
                try:  # an older check image: draw it again (the annotations themselves are unchanged)
                    I0, _, _ = calculate_tissue_space(pthim, imnm)
                    imwrite(check, annotation_overlay(I0, imread(lab), cmap, class_names))
                    save_annotation_data(outpth, check_style=CHECK_STYLE)
                    del I0
                except FileNotFoundError:
                    pass
            prog.skip("annotations already loaded (file unchanged)")
            numann0.append(np.asarray(data["numann"]).reshape(-1, numclass))
            ctlist0.extend(Path(p) for p in data["ctlist"])
            continue

        try:
            I0, TA, _ = calculate_tissue_space(pthim, imnm)
        except FileNotFoundError:
            prog.skip("skipped")
            log.warning(f"  no image {imnm}.tif/.jp2/.jpg in {pthim} for {f.name}: annotation file skipped")
            continue
        if f.suffix.lower() == ".xml":
            load_xml_file(outpth, f, date_modified)
            J = fill_annotations_file(I0, outpth, WS, umpix, TA, 1)
        else:
            log.debug(f"  1/3 reading the label image {f}")
            lab = read_label_annotations(f, I0.shape)
            save_annotation_data(outpth, xyout=np.zeros((0, 4)), reduce_annotations=1.0, dm=date_modified)
            J = fill_annotations_file(I0, outpth, WS, umpix, TA, 1, layers=label_layers(lab))
            del lab
        imwrite(outpth / "view_annotations.tif", J.astype(np.uint8))

        # colour overlay for checking
        imwrite(outim / f"{imnm}.jpg", annotation_overlay(I0, J, cmap, class_names))
        save_annotation_data(outpth, check_style=CHECK_STYLE)

        numann, ctlist = save_annotation_bounding_boxes(I0, outpth, nm, numclass, pthim, imnm, classcheck)
        numann0.append(numann)
        ctlist0.extend(ctlist)
        prog.done(f"{len(ctlist)} annotation tiles, check image {outim / (imnm + '.jpg')}")
    prog.finish()
    numann0 = np.vstack(numann0) if numann0 else np.zeros((0, numclass), dtype=np.int64)
    return ctlist0, numann0


load_xml_loop = load_annotation_loop  # name of the MATLAB function
