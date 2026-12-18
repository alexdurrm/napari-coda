"""Register cell coordinates with previously calculated image registration data
(port of register_cell_coordinates)."""
from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ..imutils import imresize, imresize_at, transform_points
from ..io import ensure_dir, image_size, imread, list_files, load_mat, save_mat
from ..log import Progress
from .elastic import invert_D

log = logging.getLogger(__name__)

MAX_WORKERS = 8  # sections registered at once (each needs about 1-2 GB of memory)


class _ReferenceSection(Exception):
    """The reference section has a zero displacement field: nothing to invert."""


def _save_overlay(im, xy, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
    if len(xy):
        ax.scatter(xy[:, 0], xy[:, 1], s=4, c="yellow", marker="*")
    ax.set_title(title)
    ax.set_axis_off()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _find_image(folder: Path, stem: str, exts=("jpg", "tif")) -> Path | None:
    for e in exts:
        p = folder / f"{stem}.{e}"
        if p.exists():
            return p
    return None


def _register_section(job: dict) -> tuple[str, int, int, list[tuple[str, str]]]:
    """Register the cells of one section (runs in a worker process).

    Returns ``(name, cells, cells lost outside the image, [(level, message), ...])``: the messages are
    logged by the main process."""
    m, scale, check = Path(job["mat"]), job["scale"], job["check"]
    pth0, pthimG, pthimE = Path(job["pth0"]), Path(job["pthimG"]), Path(job["pthimE"])
    datapth, pthD, outpth = Path(job["datapth"]), Path(job["pthD"]), Path(job["outpth"])
    szz, padall, szz2, szz3 = job["szz"], job["padall"], job["szz2"], job["szz3"]
    stem = m.stem
    msgs: list[tuple[str, str]] = []
    xy = np.asarray(load_mat(m)["xy"], np.float64).reshape(-1, 2) / scale

    if check:
        p = _find_image(pth0, stem, ("tif", "jpg"))
        if p is not None:
            _save_overlay(imread(p), xy, outpth / "check_1_unregistered.png", "unregistered results")

    # global registration of the points
    xyp = xy + padall
    p = _find_image(pth0, stem, ("tif", "jpg"))
    if p is not None:
        a = np.array(image_size(p))
        szA = np.floor((szz - a) / 2).astype(int)
        xyp = xyp + np.array([szA[1], szA[0]])
    d = load_mat(datapth / m.name) if (datapth / m.name).exists() else {}
    if "T" in d:
        T, cent, f = np.asarray(d["T"]), np.asarray(d["cent"]), int(d["f"])
        if f == 1:
            xyp = np.column_stack([xyp[:, 0], (szz[0] + 2 * padall - 1) - xyp[:, 1]])
        xyr = transform_points(xyp, T, cent)
        cc = (xyr.min(axis=1) >= 0) & (xyr[:, 0] < szz2[1]) & (xyr[:, 1] < szz2[0])
        xyr = xyr[cc]
    else:
        msgs.append(("debug", "  no global transform (reference section)"))
        xyr = xyp
    if check:
        p = _find_image(pthimG, stem)
        if p is not None:
            _save_overlay(imread(p), xyr, outpth / "check_2_global.png", "globally registered results")

    # elastic registration of the points: the inverted displacement field, enlarged to the coordinate
    # resolution, is read at each cell (only there: the enlarged field would take several GB)
    try:
        xytmp = xyr * scale
        D = np.asarray(load_mat(pthD / m.name)["D"], np.float64)
        if not np.any(D):
            raise _ReferenceSection
        D = imresize(D, 5)
        Dnew = invert_D(D)
        pp = np.round(xytmp).astype(int)
        pp[:, 0] = np.clip(pp[:, 0], 0, szz3[1] - 1)
        pp[:, 1] = np.clip(pp[:, 1], 0, szz3[0] - 1)
        xmove = imresize_at(Dnew, tuple(szz3), pp[:, 1], pp[:, 0]) * scale
        xye = (xytmp + xmove) / scale
    except _ReferenceSection:
        msgs.append(("debug", "  no displacement (reference section)"))
        xye = xyr
    except Exception as e:
        msgs.append(("warning", f"  elastic registration of the cells of {stem} failed ({type(e).__name__}: {e}); "
                                "keeping the globally registered coordinates"))
        xye = xyr
    if check:
        p = _find_image(pthimE, stem)
        if p is not None:
            _save_overlay(imread(p), xye, outpth / "check_3_elastic.png", "elastically registered results")

    save_mat(outpth / m.name, xy=xy * scale, xyr=xyr * scale, xye=xye * scale)
    return m.name, len(xye), len(xy) - len(xyr), msgs


def register_cell_coordinates(pth0, pthcoords, scale: float, workers: int | None = None) -> None:
    """Register cell coordinates using the registration calculated on the images in ``pth0``.

    pth0       folder of the (1x) images the registration was calculated on
    pthcoords  folder with one .mat per image holding ``xy`` (N x 2, 0-based pixel coordinates)
    scale      resolution ratio between coordinate images and registration images (10x vs 1x -> 10)
    workers    sections registered at once in separate processes (default: up to :data:`MAX_WORKERS`,
               half the CPU cores); 1 = in this process

    Writes ``pthcoords/cell_coordinates_registered/<image>.mat`` with ``xy`` (unregistered),
    ``xyr`` (globally registered) and ``xye`` (elastically registered) coordinates, all at the
    coordinate-image resolution, plus overlay check images for the first image.
    """
    pth0 = Path(pth0)
    pthcoords = Path(pthcoords)
    pthimG = pth0 / "registered"
    pthimE = pthimG / "elastic registration"
    outpth = ensure_dir(pthcoords / "cell_coordinates_registered")
    datapth = pthimE / "save_warps"
    pthD = datapth / "D"

    matlist = list_files(pthcoords, "mat")
    if not matlist:
        log.warning(f"no coordinate files (.mat) found in {pthcoords}")
        return
    szz = padall = None
    for m in matlist:
        if (datapth / m.name).exists():
            d = load_mat(datapth / m.name)
            if "szz" in d:
                szz, padall = np.asarray(d["szz"]).astype(int), int(d["padall"])
                break
    if szz is None:
        raise FileNotFoundError("no registration data found in " + str(datapth))
    szz2 = szz + 2 * padall
    szz3 = np.round(szz2 * scale).astype(int)

    log.info(f"registering cell coordinates in {pthcoords} with {datapth} (scale {scale:g}) -> {outpth}")
    prog = Progress(log, len(matlist), "registering cells")
    jobs = []
    for kk, m in enumerate(matlist):
        if (outpth / m.name).exists():
            prog.start(m.name)
            prog.skip()
            continue
        if not (pthD / m.name).exists():
            prog.start(m.name)
            prog.skip("no registration data")
            log.warning(f"  no registration data {pthD / m.name}: cells of {m.stem} left out")
            continue
        jobs.append(dict(mat=str(m), scale=scale, check=kk == 0, pth0=str(pth0), pthimG=str(pthimG),
                         pthimE=str(pthimE), datapth=str(datapth), pthD=str(pthD), outpth=str(outpth),
                         szz=szz, padall=padall, szz2=szz2, szz3=szz3))
    if workers is None:
        workers = max(1, min(MAX_WORKERS, (os.cpu_count() or 2) // 2))
    workers = max(1, min(int(workers), len(jobs)))

    def report(result, t_prev):
        name, n, lost, msgs = result
        prog.start(name)
        prog.t_item = t_prev  # time since the previous section finished: the time left stays right
        for level, msg in msgs:
            getattr(log, level)(msg)
        if lost:
            log.debug(f"  {lost} cell(s) fell outside the registered image")
        prog.done(f"{n} cells")

    if jobs and workers == 1:
        for job in jobs:
            t_prev = time.time()
            report(_register_section(job), t_prev)
    elif jobs:
        log.info(f"  {len(jobs)} section(s), {workers} at a time")
        pool = ProcessPoolExecutor(max_workers=workers)
        try:
            futures = [pool.submit(_register_section, job) for job in jobs]
            t_prev = time.time()
            for fut in as_completed(futures):
                report(fut.result(), t_prev)
                t_prev = time.time()
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    prog.finish()
