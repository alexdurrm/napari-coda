"""The final outputs of a sample in one folder, ``SAMPLE/results`` (written by ``coda volume``, ``coda cells``
and ``coda export``):

====================================  ===================================================================
tissue_volume.npy                     uint8 (z, y, x): class of each voxel (the classes of coda.toml)
cell_volume.npy                       uint8 (z, y, x): number of nuclei in each voxel, same grid
cell_coordinates_registered.mat       every registered nucleus: ``xyz`` (voxel coordinates, 0-based, of the
                                      volumes above), ``xy`` (pixels of the registered classified images),
                                      ``section`` (0-based z), ``in_volume``, ``sections`` (names)
cell_coordinates_registered.csv       the nuclei inside the volume as napari points (axis-0 = z, axis-1 = y,
                                      axis-2 = x, voxel coordinates): they overlay the volumes
README.txt                            voxel size, classes and how to open the files
====================================  ===================================================================

Each file opens in napari by drag and drop (File > Open), the volumes as images and the csv as points.
The files carry no voxel size: in napari, set the layers' scale to the one in README.txt for true
proportions (z is usually much coarser than x and y).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .io import ensure_dir, list_files, load_mat, save_mat

log = logging.getLogger(__name__)

RESULTS = "results"
TISSUE, CELLS = "tissue_volume.npy", "cell_volume.npy"
COORDS = "cell_coordinates_registered"


def results_folder(sample) -> Path:
    return Path(sample.path) / RESULTS


def _volume(sample):
    f = Path(sample.volume) / "volume.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        names = [Path(str(n)).stem for n in z["imlist"]] if "imlist" in z else None
        return z["vol"], np.asarray(z["rr"]).astype(int), int(z["sk"]), names


def _coordinates(sample, rr, sk, shape, names):
    """Every registered nucleus as (in voxel coordinates of the volume) ``xyz``, plus the pixels ``xy``."""
    folder = Path(sample.images) / "Hchannel" / "cell_coords" / COORDS
    files = list_files(folder, "mat") if folder.is_dir() else []
    if not files:
        return None
    zof = {n: k for k, n in enumerate(names)} if names else {f.stem: k for k, f in enumerate(files)}
    x0, y0 = max(int(rr[0]), 0), max(int(rr[1]), 0)
    xy, z = [], []
    missing = []
    for f in files:
        if f.stem not in zof:
            missing.append(f.stem)
            continue
        xye = np.asarray(load_mat(f, ["xye"])["xye"], np.float64).reshape(-1, 2)
        xy.append(xye)
        z.append(np.full(len(xye), zof[f.stem], np.float64))
    if missing:
        log.warning(f"cells of {', '.join(missing)} left out: these sections are not in the tissue volume")
    if not xy:
        return None
    xy, z = np.concatenate(xy), np.concatenate(z)
    # the cell volume puts a nucleus in voxel round(xy / sk) - crop origin (see build_cell_volume)
    vx, vy = xy[:, 0] / sk - x0, xy[:, 1] / sk - y0
    xyz = np.column_stack([vx, vy, z])
    ix, iy = np.round(vx), np.round(vy)
    inside = (ix >= 0) & (iy >= 0) & (ix < shape[1]) & (iy < shape[0])
    return xyz, xy, z.astype(np.int32), inside


def _readme(sample, vol_shape, sk, n_cells, n_inside, cells: bool) -> str:
    v = sample.section("volume")
    xy_um = float(v.get("downsample", sk)) * float(sample.umpix)
    z_um = float(v.get("section_spacing", 4))
    lines = [
        f"CODA results of {Path(sample.path).name}",
        "",
        f"Volumes: {vol_shape[2]} sections (z) x {vol_shape[0]} (y) x {vol_shape[1]} (x) voxels, uint8.",
        f"Voxel size (z, y, x): {z_um:g}, {xy_um:g}, {xy_um:g} um   (section spacing, then downsampling x pixel size)",
        "",
        "tissue_volume.npy   class of each voxel:",
    ]
    for k, c in enumerate(sample.classes, 1):
        lines.append(f"    {k}  {c.get('name', '') if isinstance(c, dict) else c}")
    lines += [
        "    0  no class (padding around the registered sections)",
    ]
    if cells:
        lines.append("cell_volume.npy     number of nuclei in each voxel (same grid)")
    if n_cells:
        lines += [
            f"cell_coordinates_registered.mat   {n_cells} nuclei: xyz (voxel coordinates, 0-based), xy (pixels of",
            "                    the registered classified images), section (0-based z), in_volume, sections (names)",
            f"cell_coordinates_registered.csv   the {n_inside} nuclei inside the volume, napari points (z, y, x voxels)",
        ]
    if not (cells or n_cells):
        lines.append("(no nuclei yet: run the Cells step, the cell files are added here)")
    lines += [
        "",
        "In napari: drag the files onto the window (or File > Open). The volumes open as images: right-click",
        "tissue_volume > Convert to labels for class colours; press the 3D button (bottom left) to see them",
        f"in 3D. For true proportions set every layer's scale to ({z_um:g}, {xy_um:g}, {xy_um:g}), e.g. in the console:",
        f"    for layer in viewer.layers: layer.scale = ({z_um:g}, {xy_um:g}, {xy_um:g})",
        "In Python: np.load('tissue_volume.npy'); scipy.io.loadmat('cell_coordinates_registered.mat').",
    ]
    return "\n".join(lines) + "\n"


def export_results(sample) -> Path | None:
    """Write (or update) ``SAMPLE/results`` from the volume and the registered cell coordinates."""
    v = _volume(sample)
    if v is None:
        log.info("no volume yet (coda volume): nothing to export")
        return None
    vol, rr, sk, names = v
    out = ensure_dir(results_folder(sample))
    np.save(out / TISSUE, np.ascontiguousarray(np.moveaxis(vol, 2, 0)))
    written = [TISSUE]
    cells = Path(sample.volume) / "volcell.npz"
    if cells.exists():
        with np.load(cells) as z:
            np.save(out / CELLS, np.ascontiguousarray(np.moveaxis(z["volcell"], 2, 0)))
        written.append(CELLS)
    n_cells = n_inside = 0
    c = _coordinates(sample, rr, sk, vol.shape, names)
    if c is not None:
        xyz, xy, z, inside = c
        n_cells, n_inside = len(xyz), int(inside.sum())
        save_mat(out / f"{COORDS}.mat", xyz=xyz, xy=xy, section=z, in_volume=inside.astype(np.uint8),
                 sections=np.array(names or [], dtype=object), sk=sk, crop=rr)
        zyx = xyz[inside][:, [2, 1, 0]]
        table = np.column_stack([np.arange(len(zyx)), zyx])
        np.savetxt(out / f"{COORDS}.csv", table, delimiter=",", fmt=["%d", "%.0f", "%.17g", "%.17g"],
                   header="index,axis-0,axis-1,axis-2", comments="")
        written += [f"{COORDS}.mat", f"{COORDS}.csv"]
        if n_cells > n_inside:
            log.info(f"  {n_cells - n_inside} of {n_cells} nuclei are outside the volume's crop (kept in the .mat, "
                     "in_volume = 0)")
    (out / "README.txt").write_text(_readme(sample, vol.shape, sk, n_cells, n_inside, CELLS in written),
                                    encoding="utf-8")
    log.info(f"results in {out}: {', '.join(written)}")
    return out
