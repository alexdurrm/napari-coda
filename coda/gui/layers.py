"""Loading CODA results as napari layers.

All layers of a sample share one coordinate system in microns (``scale`` = microns per pixel), so
images of different resolutions (10x, 5x, 1x, classification, volume) overlay correctly.
"""
from __future__ import annotations

import functools
from pathlib import Path
from typing import Sequence

import numpy as np

from ..io import SLIDE_EXTS, decode_tiff, image_size, imread


# ---------------------------------------------------------------------- images
def to_display(im: np.ndarray) -> np.ndarray:
    """uint8 grey (H, W) or RGB (H, W, 3) for display."""
    im = np.asarray(im)
    if im.ndim == 3 and im.shape[2] == 4:
        im = im[..., :3]
    if im.dtype == bool:
        im = im.astype(np.uint8) * 255
    elif im.dtype != np.uint8:
        hi = float(im.max()) if im.size else 1.0
        im = (im.astype(np.float64) / (hi or 1.0) * 255).astype(np.uint8)
    return im


def thumbnail(path, max_size: int = 256) -> np.ndarray:
    """Small RGB preview of a slide or image (smallest pyramid level of a whole-slide file)."""
    path = Path(path)
    if path.suffix.lower() in SLIDE_EXTS:
        import tifffile

        with tifffile.TiffFile(str(path)) as tf:
            level = tf.series[0].levels[-1]
            im = decode_tiff(level, path)
    else:
        im = imread(path)
    im = to_display(im)
    step = max(1, int(np.ceil(max(im.shape[:2]) / max_size)))
    im = im[::step, ::step]
    if im.ndim == 2:
        im = np.repeat(im[..., None], 3, axis=2)
    return np.ascontiguousarray(im)


def _read_padded(path, shape, step: int, fill):
    im = to_display(imread(path))[::step, ::step]
    out = np.full(shape, fill, dtype=np.uint8)
    h, w = min(im.shape[0], shape[0]), min(im.shape[1], shape[1])
    if im.ndim == 2 and len(shape) == 3:
        im = np.repeat(im[..., None], shape[2], axis=2)
    elif im.ndim == 3 and len(shape) == 2:
        im = im[..., 0]
    out[:h, :w] = im[:h, :w]
    return out


def lazy_stack(files: Sequence, step: int = 1, fill: int = 255):
    """Images as one (Z, H, W[, 3]) dask array, read only when displayed.

    Sections of different sizes are padded (bottom/right) to the largest one, so pixel coordinates
    of each section are unchanged.
    """
    import dask
    import dask.array as da

    files = [Path(f) for f in files]
    if not files:
        raise FileNotFoundError("no images to show")
    sizes = np.array([image_size(f) for f in files])
    h, w = (int(np.ceil(v / step)) for v in sizes.max(axis=0))
    first = to_display(imread(files[0]))
    shape = (h, w, 3) if first.ndim == 3 else (h, w)
    planes = [da.from_delayed(dask.delayed(_read_padded)(f, shape, step, fill), shape=shape, dtype=np.uint8)
              for f in files]
    return da.stack(planes)


def stack(files: Sequence, step: int = 1, fill: int = 255) -> np.ndarray:
    """Like :func:`lazy_stack` but read now (for small images, e.g. 1x sections)."""
    return np.asarray(lazy_stack(files, step, fill))


def lazy_image(path):
    """One image as a dask array read when displayed (for multiscale levels)."""
    import dask
    import dask.array as da

    path = Path(path)
    h, w = image_size(path)
    first_page = _peek_channels(path)
    shape = (h, w, first_page) if first_page > 1 else (h, w)
    return da.from_delayed(dask.delayed(lambda p: to_display(imread(p)))(path), shape=shape, dtype=np.uint8)


@functools.lru_cache(maxsize=2)  # the level being looked at (and the previous one when zooming)
def _slide_level(path: str, level: int) -> np.ndarray:
    import tifffile

    with tifffile.TiffFile(path) as tf:
        return to_display(np.squeeze(decode_tiff(tf.series[0].levels[level], path)))


@functools.lru_cache(maxsize=4)
def _open_slide(path: str):
    import openslide  # type: ignore

    return openslide.OpenSlide(path)


def _openslide_block(path: str, level: int, block_info=None) -> np.ndarray:
    """One chunk of a pyramid level, read by openslide (only the tiles of the file it covers)."""
    (r0, r1), (c0, c1) = block_info[None]["array-location"][:2]
    slide = _open_slide(path)
    down = slide.level_downsamples[level]
    region = slide.read_region((int(round(c0 * down)), int(round(r0 * down))), level, (c1 - c0, r1 - r0))
    return np.asarray(region.convert("RGB"))


def _openslide_pyramid(path: Path, chunk: int):
    """The levels of a slide as dask arrays read chunk by chunk with openslide, or None when openslide is
    not installed or cannot open the file."""
    import dask.array as da

    try:
        slide = _open_slide(str(path))
    except Exception:  # no openslide, or a file it does not read
        return None
    out = []
    for i, (w, h) in enumerate(slide.level_dimensions):
        shape = (h, w, 3)
        out.append(da.map_blocks(_openslide_block, dtype=np.uint8,
                                 chunks=da.core.normalize_chunks((chunk, chunk, 3), shape),
                                 path=str(path), level=i, meta=np.zeros((0, 0, 0), np.uint8)))
    return out


def original_image(path, chunk: int = 4096, openslide_chunk: int = 1024):
    """The original image of a section, without reading it now: a whole-slide file (.ndpi, .svs, .scn)
    as a multiscale pyramid (list of dask arrays, finest first), any other image as one dask array.
    Returns ``(data, multiscale)``.

    With openslide installed, a slide is read chunk by chunk: only the part napari shows is read. Without
    it, a whole pyramid level is decoded (tifffile) the first time napari shows any part of it."""
    import dask.array as da

    path = Path(path)
    if path.suffix.lower() not in SLIDE_EXTS:
        return lazy_image(path), False
    out = _openslide_pyramid(path, openslide_chunk)
    if out is not None:
        return (out, True) if len(out) > 1 else (out[0], False)
    import tifffile

    with tifffile.TiffFile(str(path)) as tf:
        levels = [(tuple(lv.shape), lv.axes) for lv in tf.series[0].levels]
    out = []
    for i, (shape, axes) in enumerate(levels):
        shape = tuple(n for n, a in zip(shape, axes) if a in "YXS")
        chunks = (chunk, chunk) + shape[2:]
        blocks = da.map_blocks(_slide_block, dtype=np.uint8, chunks=da.core.normalize_chunks(chunks, shape),
                               path=str(path), level=i, meta=np.zeros((0,) * len(shape), np.uint8))
        out.append(blocks)
    return (out, True) if len(out) > 1 else (out[0], False)


def _slide_block(path: str, level: int, block_info=None) -> np.ndarray:
    (r0, r1), (c0, c1) = block_info[None]["array-location"][:2]
    return _slide_level(path, level)[r0:r1, c0:c1]


def _peek_channels(path: Path) -> int:
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        with tifffile.TiffFile(str(path)) as tf:
            shape = tf.pages[0].shape
        return int(shape[2]) if len(shape) == 3 else 1
    im = imread(path)
    return int(im.shape[2]) if im.ndim == 3 else 1


# ---------------------------------------------------------------------- labels
def class_colormap(classes: Sequence[dict], hide: Sequence[int] = ()):
    """napari colormap for CODA class labels (1-based), from ``coda.toml`` classes.

    ``hide``: class numbers drawn transparent (e.g. the whitespace class over the H&E).
    """
    from napari.utils.colormaps import DirectLabelColormap

    colors = {None: (0, 0, 0, 0), 0: (0, 0, 0, 0)}
    for i, c in enumerate(classes, 1):
        r, g, b = (int(v) for v in c["color"])
        colors[i] = (0, 0, 0, 0) if i in hide else (r / 255, g / 255, b / 255, 1.0)
    colors[len(classes) + 1] = (0, 0, 0, 1.0)  # "black" class of the model
    return DirectLabelColormap(color_dict=colors)


def class_legend(classes: Sequence[dict]) -> str:
    """HTML legend of the classes with their colours."""
    rows = []
    for i, c in enumerate(classes, 1):
        r, g, b = (int(v) for v in c["color"])
        rows.append(f'<span style="background-color: rgb({r},{g},{b});">&nbsp;&nbsp;&nbsp;&nbsp;</span>'
                    f"&nbsp;{i}. {c['name']}")
    return "<br>".join(rows)


# ---------------------------------------------------------------------- viewer helpers
CODA_LAYER = "coda_layer"   # metadata flag of the layers added by the panel
SAVED = "coda_saved"        # fingerprint of an editable layer's data when it was opened or last saved


def _fingerprint(layer):
    import zlib

    data = layer.data
    if isinstance(data, list):  # shapes
        data = np.concatenate([np.asarray(d, np.float64).ravel() for d in data]) if data else np.zeros(0)
    arr = np.ascontiguousarray(np.asarray(data))
    return arr.shape, str(arr.dtype), zlib.crc32(arr.view(np.uint8).ravel() if arr.size else b"")


def tag_layer(layer, editable: bool = False):
    """Mark ``layer`` as added by the panel (removed when another view opens); an ``editable`` layer
    (annotations, a mask, points) keeps a fingerprint of its data, to know whether it has unsaved edits."""
    layer.metadata[CODA_LAYER] = True
    if editable:
        mark_saved(layer)
    return layer


def mark_saved(layer) -> None:
    """The data of an editable layer is saved: it may be closed without losing anything."""
    layer.metadata[SAVED] = _fingerprint(layer)


def has_unsaved_edits(layer) -> bool:
    return SAVED in layer.metadata and _fingerprint(layer) != layer.metadata[SAVED]


def clear_view(viewer, keep: Sequence[str] = ()) -> list[str]:
    """Close the layers of the previous view before showing a new one: every layer added by the panel is
    removed, except those named in ``keep`` (layers the new view builds on). Layers the user added are left.
    Editable layers with unsaved edits are hidden instead of removed; their names are returned."""
    hidden = []
    for layer in list(viewer.layers):
        if not layer.metadata.get(CODA_LAYER) or layer.name in keep:
            continue
        if has_unsaved_edits(layer):
            layer.visible = False
            hidden.append(layer.name)
        else:
            viewer.layers.remove(layer)
    return hidden


def replace_layer(viewer, name: str, add, *args, editable: bool = False, **kwargs):
    """Remove the layer called ``name`` (if any) and add a new one with ``add(*args, name=name, ...)``,
    tagged as a panel layer (see :func:`tag_layer`)."""
    if name in viewer.layers:
        viewer.layers.remove(name)
    return tag_layer(add(*args, name=name, **kwargs), editable=editable)


def crop_from_rectangle(vertices) -> list[int]:
    """``[x, y, w, h]`` (columns/rows) of a napari rectangle given as (row, col) vertices."""
    v = np.asarray(vertices, np.float64)[:, -2:]
    r0, c0 = np.floor(v.min(axis=0)).astype(int)
    r1, c1 = np.ceil(v.max(axis=0)).astype(int)
    r0, c0 = max(r0, 0), max(c0, 0)
    return [int(c0), int(r0), int(c1 - c0), int(r1 - r0)]


def rectangle_from_crop(crop) -> np.ndarray:
    """napari rectangle vertices (row, col) of ``[x, y, w, h]``."""
    x, y, w, h = (float(v) for v in crop)
    return np.array([[y, x], [y, x + w], [y + h, x + w], [y + h, x]])
