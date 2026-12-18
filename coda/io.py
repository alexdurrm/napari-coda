"""File helpers replacing MATLAB dir / imread / imwrite / imfinfo / save / load."""
from __future__ import annotations

import functools
import logging
import os
import re
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import scipy.io as sio
import tifffile
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # whole-slide images are huge on purpose

SLIDE_EXTS = (".ndpi", ".svs", ".scn")

log = logging.getLogger(__name__)


def ensure_dir(path) -> Path:
    """mkdir -p and return the Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


_DIGITS = re.compile(r"(\d+)")


def _natural_key(name: str):
    """Case-insensitive key that compares digit runs as numbers ('a 2' < 'a 11')."""
    parts = _DIGITS.split(name.casefold())
    return [(0, int(p), p) if i % 2 else (1, p) for i, p in enumerate(parts)], name


def _explorer_cmp():
    """Windows Explorer's own comparison (shlwapi.StrCmpLogicalW), or None off Windows."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes

        f = ctypes.windll.shlwapi.StrCmpLogicalW
        f.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
        f.restype = ctypes.c_int
        return f
    except Exception:
        return None


_EXPLORER_CMP = _explorer_cmp()


def sort_like_file_explorer(paths: Iterable) -> list[Path]:
    """Sort paths by file name in the order a file explorer shows them.

    Numbers inside names are compared by value, so ``sample 2`` comes before
    ``sample 11``. On Windows this uses Explorer's own comparison; elsewhere a
    case-insensitive natural sort (as in Finder and most Linux file managers).
    Section order in the pipeline follows this order.
    """
    paths = [Path(p) for p in paths]
    if _EXPLORER_CMP is not None:
        cmp = _EXPLORER_CMP
        return sorted(paths, key=functools.cmp_to_key(lambda a, b: cmp(a.name, b.name)))
    return sorted(paths, key=lambda p: _natural_key(p.name))


ORDER_FILE = "image_order.txt"

_ORDER_HEADER = """\
# CODA section order: one file per line, first line = first section of the stack.
# Reorder the lines if this is not the order of your sections, then run the pipeline again.
# Lines starting with '#' are ignored. Files are matched by name without extension, so this
# order also applies to the images CODA derives from them (10x/, 1x/, registered/, ...).
# Files missing from this list are placed after the listed ones.
# A line starting with '!' excludes that section (e.g. a damaged one) from every step.
"""


def _order_key(name: str) -> str:
    """Name used to match a file against image_order.txt: no extension, case-insensitive."""
    return Path(name.strip()).stem.casefold()


def find_order_file(folder) -> Path | None:
    """The closest ``image_order.txt`` in ``folder`` or one of its parent folders."""
    folder = Path(folder).resolve()
    for d in (folder, *folder.parents):
        f = d / ORDER_FILE
        if f.is_file():
            return f
    return None


def read_order_entries(path) -> list[tuple[str, bool]]:
    """``(file name, excluded)`` for every entry of an order file, in order."""
    entries = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        excluded = line.startswith("!")
        name = line[1:].strip() if excluded else line
        if name:
            entries.append((name, excluded))
    return entries


def read_order_file(path) -> list[str]:
    """Matching keys of the sections kept in an order file, in order (excluded ones left out)."""
    return [_order_key(n) for n, excluded in read_order_entries(path) if not excluded]


def write_order_file(folder, files: Sequence, excluded: Sequence = ()) -> Path:
    """Write ``files`` (in the given order) to ``folder/image_order.txt``.

    ``excluded``: names (or paths) among ``files`` to write as ``!name`` lines.
    """
    path = Path(folder) / ORDER_FILE
    skip = {_order_key(Path(f).name) for f in excluded}
    lines = [("!" if _order_key(Path(f).name) in skip else "") + Path(f).name + "\n" for f in files]
    path.write_text(_ORDER_HEADER + "".join(lines), encoding="utf-8")
    return path


def _apply_order(files: list[Path], order_file: Path, warn: bool = True) -> list[Path] | None:
    """Reorder ``files`` by ``order_file`` and drop the excluded ones; None if the file lists none."""
    rank, excluded = {}, set()
    for i, (name, excl) in enumerate(read_order_entries(order_file)):
        k = _order_key(name)
        if excl:
            excluded.add(k)
        else:
            rank.setdefault(k, i)
    if not any(_order_key(f.name) in rank or _order_key(f.name) in excluded for f in files):
        return None
    listed = [f for f in files if _order_key(f.name) in rank]
    listed.sort(key=lambda f: rank[_order_key(f.name)])
    unlisted = [f for f in files if _order_key(f.name) not in rank and _order_key(f.name) not in excluded]
    if unlisted and warn:
        log.warning(f"{len(unlisted)} file(s) in {files[0].parent} are not in {order_file}; "
                    f"they are placed last: " + ", ".join(f.name for f in unlisted))
    return listed + unlisted


def list_images(folder, exts: Sequence[str] = ("tif",)) -> list[Path]:
    """Equivalent of ``dir([pth,'*tif'])`` with fall-backs.

    Returns the files whose name ends with the first extension in ``exts`` that
    matches at least one file, e.g. ``("tif", "jp2", "jpg")``.

    Order: if an ``image_order.txt`` in ``folder`` or a parent folder lists these files,
    its order is used; otherwise file-explorer order (see :func:`sort_like_file_explorer`).
    """
    folder = Path(folder)
    if not folder.is_dir():
        return []
    for ext in exts:
        ext = ext.lower().lstrip(".")
        files = sort_like_file_explorer(
            p for p in folder.iterdir() if p.is_file() and p.name.lower().endswith("." + ext)
        )
        if files:
            order_file = find_order_file(folder)
            if order_file is not None:
                ordered = _apply_order(files, order_file)
                if ordered is not None:  # may be empty: every image excluded
                    files = ordered
            return files
    return []


def ensure_image_order(folder, exts: Sequence[str] = ("tif",)) -> list[Path]:
    """List the section images of ``folder`` and make sure their order is written down.

    If no ``image_order.txt`` in ``folder`` or a parent folder covers these images, one is
    written in ``folder`` with the file-explorer order, and the order is printed so the user
    can check it (and edit the file). Returns the images in section order.
    """
    files = list_images(folder, exts)
    if not files:
        return files
    order_file = find_order_file(folder)
    if order_file is not None and _apply_order(files, order_file, warn=False) is not None:
        log.info(f"section order taken from {order_file} ({len(files)} sections)")
        log.debug("section order: " + ", ".join(f.name for f in files))
        return files
    path = write_order_file(folder, files)
    log.info(f"section order written to {path} (edit it if the order is wrong, then run again):")
    for i, f in enumerate(files, 1):
        log.info(f"  {i:4d}  {f.name}")
    return files


def list_files(folder, ext: str) -> list[Path]:
    """All files in ``folder`` ending in ``ext`` (file-explorer order)."""
    return list_images(folder, (ext,))


class MissingCodecError(ImportError):
    """The pixels of a slide use a compression that tifffile can only decode with imagecodecs."""


def decode_tiff(page, path) -> np.ndarray:
    """``page.asarray()`` (a tifffile page or pyramid level), with a clear message when the
    compression (JPEG in .ndpi files, JPEG 2000 in some .svs) needs the imagecodecs package."""
    try:
        return page.asarray()
    except (KeyError, ValueError) as e:
        if "imagecodecs" in str(e):
            raise MissingCodecError(
                f"{Path(path).name}: its pixels are compressed ({e}); install the decoder with:  "
                "pip install imagecodecs") from e
        raise


def _read_slide(path: Path) -> np.ndarray:
    """Read the highest-resolution level of a whole-slide image."""
    try:
        import openslide  # type: ignore

        slide = openslide.OpenSlide(str(path))
        im = slide.read_region((0, 0), 0, slide.level_dimensions[0]).convert("RGB")
        return np.asarray(im)
    except Exception:
        with tifffile.TiffFile(str(path)) as tf:
            # pick the largest page (MATLAB: layer with max Height)
            pages = [p for p in tf.pages if p.shape is not None and len(p.shape) >= 2]
            page = max(pages, key=lambda p: p.shape[0])
            return decode_tiff(page, path)


def imread(path) -> np.ndarray:
    """Read an image as a numpy array (bool -> uint8, RGBA -> RGB)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".tif", ".tiff"):
        im = tifffile.imread(str(path))
    elif ext in SLIDE_EXTS:
        im = _read_slide(path)
    else:
        try:
            im = np.asarray(Image.open(path))
        except Exception:
            import cv2

            im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if im is None:
                raise
            if im.ndim == 3:
                im = im[..., ::-1]
    im = np.squeeze(im)
    if im.dtype == bool:
        im = im.astype(np.uint8)
    if im.ndim == 3 and im.shape[2] == 4:
        im = im[..., :3]
    return im


def imread_subsampled(path, step: int) -> np.ndarray:
    """Equivalent of ``imread(f,'PixelRegion',{[1 step H],[1 step W]})``."""
    im = imread(path)
    return np.ascontiguousarray(im[::step, ::step])


def imwrite(path, im: np.ndarray, quality: int = 75) -> None:
    """Write an image. TIFF via tifffile (zlib), everything else via PIL.

    Float images in [0, 1] are scaled to uint8 like MATLAB's imwrite.
    """
    path = Path(path)
    ensure_dir(path.parent)
    if im.dtype == bool:
        im = im.astype(np.uint8)
    if np.issubdtype(im.dtype, np.floating):
        im = np.clip(np.round(im * 255), 0, 255).astype(np.uint8)
    ext = path.suffix.lower()
    if ext in (".tif", ".tiff"):
        bigtiff = im.nbytes > 2**32 - 2**26
        photometric = "rgb" if (im.ndim == 3 and im.shape[2] == 3) else "minisblack"
        tifffile.imwrite(str(path), im, compression="zlib", photometric=photometric, bigtiff=bigtiff)
    else:
        pil = Image.fromarray(im)
        if ext in (".jpg", ".jpeg"):
            if pil.mode not in ("RGB", "L"):
                pil = pil.convert("RGB")
            pil.save(path, quality=quality)
        else:
            pil.save(path)


def image_size(path) -> tuple[int, int]:
    """(height, width) of an image without reading the pixel data (imfinfo)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".tif", ".tiff") or ext in SLIDE_EXTS:
        with tifffile.TiffFile(str(path)) as tf:
            pages = [p for p in tf.pages if p.shape is not None and len(p.shape) >= 2]
            page = max(pages, key=lambda p: p.shape[0])
            return int(page.shape[0]), int(page.shape[1])
    with Image.open(path) as im:
        w, h = im.size
    return int(h), int(w)


def file_mtime_str(path) -> str:
    """Modification date string, used like MATLAB's ``dir().date``."""
    import datetime as _dt

    return _dt.datetime.fromtimestamp(os.path.getmtime(path)).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# .mat helpers (plain arrays only)
# ---------------------------------------------------------------------------
def save_mat(path, **variables) -> None:
    """Save variables to a MATLAB v5 .mat file; existing variables are kept (like ``save -append``)."""
    path = Path(path)
    ensure_dir(path.parent)
    data = {}
    if path.exists():
        try:
            data = load_mat(path)
        except Exception:
            data = {}
    for k, v in variables.items():
        if isinstance(v, (list, tuple)) and v and all(isinstance(s, (str, os.PathLike)) for s in v):
            v = np.array([str(s) for s in v], dtype=object)
        elif isinstance(v, (str, os.PathLike)):
            v = str(v)
        elif v is None:
            v = np.array([])
        data[k] = v
    sio.savemat(str(path), data, do_compression=True)


def load_mat(path, variables: Iterable[str] | None = None) -> dict:
    """Load a .mat file into a dict of numpy arrays / scalars / strings."""
    raw = sio.loadmat(str(path), squeeze_me=True, struct_as_record=False,
                      variable_names=list(variables) if variables else None)
    out = {}
    for k, v in raw.items():
        if k.startswith("__"):
            continue
        if isinstance(v, np.ndarray) and v.dtype == object:
            v = [str(s) for s in np.atleast_1d(v)]
        elif isinstance(v, np.ndarray) and v.ndim == 0:
            v = v.item()
        out[k] = v
    return out


def has_var(path, name: str) -> bool:
    """True if the .mat file contains a variable called ``name``."""
    try:
        return any(entry[0] == name for entry in sio.whosmat(str(path)))
    except Exception:
        return False
