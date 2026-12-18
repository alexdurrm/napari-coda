"""Manual validation of nuclear detection and parameter optimisation
(ports of make_cell_detection_mosaic, manual_cell_count, cell_cell_dist, calculate_optimal_vals,
get_nuclear_detection_parameters)."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..imutils import ginput, imgaussfilt
from ..io import ensure_dir, image_size, imread, imwrite, list_images, load_mat, save_mat
from .deconvolution import CVS_HE, stain_channels
from .detection import pkfnd

log = logging.getLogger(__name__)


def pick_mosaic_sections(pthHR, num: int = 3, rng: np.random.Generator | None = None) -> list[Path]:
    """``num**2`` high-resolution images chosen at random for the calibration mosaic."""
    rng = np.random.default_rng() if rng is None else rng
    imlist = list_images(Path(pthHR), ("tif",))
    if not imlist:
        raise FileNotFoundError(f"no tif images in {pthHR}")
    if num**2 > len(imlist):
        imnums = rng.integers(0, len(imlist), num**2)
    else:
        imnums = rng.permutation(len(imlist))[: num**2]
    return [imlist[i] for i in imnums]


def make_cell_detection_mosaic(pthHR, pthLR, num: int = 3, sxy: int = 100,
                               rng: np.random.Generator | None = None, regions=None) -> np.ndarray:
    """Build a ``num`` x ``num`` mosaic of high-resolution regions chosen on low-resolution images.

    ``regions``: ``num**2`` entries ``(image name, x, y)``, the centre of each region in the
    low-resolution image (as chosen in the GUI). Default: images picked at random and a click on
    each in a window. Each tile is ``2*sxy+1`` pixels wide. The mosaic is written to
    ``pthHR/cell_detection_validation/mosaic.tif``.
    """
    pthHR = Path(pthHR)
    pthLR = Path(pthLR)
    pthmosaic = ensure_dir(pthHR / "cell_detection_validation")
    if regions is not None:
        regions = list(regions)
        if len(regions) != num**2:
            raise ValueError(f"{len(regions)} regions given for a {num} x {num} mosaic ({num**2} needed)")
        imlist = [pthHR / Path(name).with_suffix(".tif").name for name, _, _ in regions]
        coords = np.array([[x, y] for _, x, y in regions], np.float64)
    else:
        imlist = pick_mosaic_sections(pthHR, num, rng)
        coords = None

    m1 = image_size(imlist[0])[0]
    m2 = image_size(pthLR / imlist[0].name)[0]
    scale = m1 / m2

    if coords is None:
        coords = np.zeros((len(imlist), 2))
        for b, f in enumerate(imlist):
            im = imread(pthLR / f.name)
            coords[b] = ginput(im, 1, "click on an ROI in this image")[0]
    log.info(f"calibration mosaic of {num} x {num} regions of {2 * sxy + 1} px -> {pthmosaic / 'mosaic.tif'}")

    count = 0
    cols = []
    for _ in range(num):
        rows = []
        for _ in range(num):
            f = imlist[count]
            cx, cy = np.round(coords[count] * scale).astype(int)
            im = imread(f)
            x0, x1 = max(cx - sxy, 0), cx + sxy + 1
            y0, y1 = max(cy - sxy, 0), cy + sxy + 1
            tile = im[y0:y1, x0:x1]
            pad_y = 2 * sxy + 1 - tile.shape[0]
            pad_x = 2 * sxy + 1 - tile.shape[1]
            if pad_y > 0 or pad_x > 0:
                tile = np.pad(tile, [(0, max(pad_y, 0)), (0, max(pad_x, 0))] + ([(0, 0)] if tile.ndim == 3 else []),
                              constant_values=255)
            rows.append(tile)
            count += 1
        cols.append(np.concatenate(rows, axis=0))
    mosaic = np.concatenate(cols, axis=1)
    imwrite(pthmosaic / "mosaic.tif", mosaic)
    return mosaic


def manual_cell_count(pth) -> None:
    """Interactive manual annotation of nuclei on every tif in ``pth``.

    Left-click adds a point, ``u`` undoes the last point, ``n`` saves and goes to the next image,
    ``q`` saves and quits.  Use the matplotlib toolbar (or ``z``) to zoom/pan; clicks are ignored
    while a toolbar mode is active.  Coordinates are saved to ``pth/manual detection/<image>.mat``
    as ``xym`` (N x 2, 0-based).
    """
    import matplotlib.pyplot as plt

    pth = Path(pth)
    outpth = ensure_dir(pth / "manual detection")
    imlist = list_images(pth, ("tif",))
    for f in imlist:
        datafile = outpth / f"{f.stem}.mat"
        xym = []
        if datafile.exists():
            xym = [list(p) for p in np.asarray(load_mat(datafile)["xym"], np.float64).reshape(-1, 2)]
            if input(f"{f.name}: {len(xym)} points exist. Is this image finished? (y/n) ").strip().lower() == "y":
                continue
        im = imread(f)
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        ax.set_title(f"{f.name}  |  click: add  u: undo  n: next image  q: quit")
        pts = ax.scatter([p[0] for p in xym], [p[1] for p in xym], c="c", marker="*", s=30)
        state = {"quit": False, "count": 0}

        def redraw():
            pts.set_offsets(np.array(xym).reshape(-1, 2))
            fig.canvas.draw_idle()

        def on_click(event):
            toolbar = getattr(fig.canvas, "toolbar", None)
            if event.inaxes != ax or event.button != 1 or (toolbar is not None and toolbar.mode):
                return
            xym.append([round(event.xdata), round(event.ydata)])
            state["count"] += 1
            if state["count"] % 50 == 0:
                log.info(f"  {state['count']} nuclei clicked, progress saved")
                save_mat(datafile, xym=np.array(xym, dtype=np.float64).reshape(-1, 2))
            redraw()

        def on_key(event):
            if event.key == "u" and xym:
                xym.pop()
                redraw()
            elif event.key == "n":
                plt.close(fig)
            elif event.key == "q":
                state["quit"] = True
                plt.close(fig)
            elif event.key == "z":
                toolbar = getattr(fig.canvas, "toolbar", None)
                if toolbar is not None:
                    toolbar.zoom()

        fig.canvas.mpl_connect("button_press_event", on_click)
        fig.canvas.mpl_connect("key_press_event", on_key)
        plt.show(block=True)
        save_mat(datafile, xym=np.array(xym, dtype=np.float64).reshape(-1, 2))
        if state["quit"]:
            return


def cell_cell_dist(x10, x20, ct: float = 20.0):
    """Greedy nearest-neighbour matching of two coordinate lists within distance ``ct``.

    Returns ``(xmatch, x1nomatch, x2nomatch, ii)``: matched coordinates of list 2, unmatched of list 1,
    unmatched of list 2 (``ii`` is kept for signature compatibility and is empty).
    """
    x10 = np.asarray(x10, np.float64).reshape(-1, 2)
    x20 = np.asarray(x20, np.float64).reshape(-1, 2)
    if x10.shape[0] == 0:
        return np.zeros((0, 2)), np.zeros((0, 2)), x20.copy(), []
    dist = np.sqrt(((x10[:, None, :] - x20[None, :, :]) ** 2).sum(axis=2))  # n1 x n2
    xmatch, x2nomatch = [], []
    for bb in range(x20.shape[0]):
        distbb = dist[:, bb]
        nums = int(np.argmin(distbb))
        if distbb[nums] > ct:
            x2nomatch.append(x20[bb])
        else:
            xmatch.append(x20[bb])
            dist[nums, :] = ct + 1  # matched cell becomes unavailable
    m = dist.sum(axis=1)
    mm = (ct + 1) * dist.shape[1]
    x1nomatch = x10[m != mm]
    return (np.array(xmatch).reshape(-1, 2), x1nomatch, np.array(x2nomatch).reshape(-1, 2), [])


def calculate_optimal_vals(imB, mbs, szs, xym):
    """Scan brightness thresholds (``mbs``) or object sizes (``szs``) and pick the best match to ``xym``.

    Returns ``(mb, sz, xya, TP, FP, FN)``.
    """
    imB = np.asarray(imB, np.float64)
    xym = np.asarray(xym, np.float64).reshape(-1, 2)
    mbs = np.atleast_1d(np.asarray(mbs, np.float64))
    szs = np.atleast_1d(np.asarray(szs))
    nman = max(xym.shape[0], 1)

    def score(mb, sz):
        xya = pkfnd(imB, mb, int(sz))
        xmatch, xaut, xman, _ = cell_cell_dist(xya, xym)
        return xmatch.shape[0] / nman, xaut.shape[0] / nman, xman.shape[0] / nman

    if mbs.size > 1:
        sz = int(szs[0])
        vals = np.array([score(mb, sz) for mb in mbs])
        vals2 = np.column_stack([1 - vals[:, 0], vals[:, 1], vals[:, 2]])
        vals2 = np.column_stack([vals2[:, 1], vals2[:, 2], vals2.std(axis=1, ddof=1) / 3]).sum(axis=1)
        ii = int(np.argmin(vals2))
        mb = float(mbs[ii])
    else:
        mb = float(mbs[0])
        vals = np.array([score(mb, sz) for sz in szs])
        vals2 = np.column_stack([1 - vals[:, 0], vals[:, 1], vals[:, 2]])
        vals2 = np.column_stack([vals2[:, 1], vals2[:, 2], vals2.std(axis=1, ddof=1)]).sum(axis=1)
        ii = int(np.argmin(vals2))
        sz = int(szs[ii])
    TP, FP, FN = vals[ii]
    xya = pkfnd(imB, mb, sz)
    return mb, sz, xya, TP, FP, FN


IMPORTED = "imported counts"   # counts of other samples, one folder per sample
MOSAIC = "mosaic.tif"
MANUAL = Path("manual detection") / "mosaic.mat"
GAP = 40                       # white pixels between the mosaics optimised together


def counted_mosaics(pthmosaic) -> list[tuple[str, Path]]:
    """``(name, folder)`` of every hand-counted mosaic used for the calibration of a sample: its own
    (``pthmosaic``, named "this sample") if counted, then the counts imported from other samples."""
    pthmosaic = Path(pthmosaic)
    out = []
    if (pthmosaic / MOSAIC).exists() and (pthmosaic / MANUAL).exists():
        out.append(("this sample", pthmosaic))
    imported = pthmosaic / IMPORTED
    if imported.is_dir():
        out += [(d.name, d) for d in sorted(imported.iterdir())
                if (d / MOSAIC).exists() and (d / MANUAL).exists()]
    return out


def load_count(folder) -> tuple[np.ndarray, np.ndarray]:
    """``(mosaic, xym)`` of a counted mosaic folder: the RGB image and the N x 2 hand-clicked (x, y)."""
    folder = Path(folder)
    xym = np.asarray(load_mat(folder / MANUAL).get("xym", np.zeros((0, 2))), np.float64).reshape(-1, 2)
    return imread(folder / MOSAIC), xym


def _sample_name(folder: Path) -> str:
    """Name of the sample of a calibration folder (``<sample>/<images>/cell_detection_validation``)."""
    return folder.parent.parent.name if folder.name == "cell_detection_validation" else folder.name


def find_count_folder(path) -> Path:
    """The calibration folder of ``path``: a sample folder (its ``<images>/cell_detection_validation``),
    an images folder, or the calibration folder itself."""
    path = Path(path)
    for cand in (path, path / "cell_detection_validation", *sorted(path.glob("*/cell_detection_validation"))):
        if counted_mosaics(cand):
            return cand
    raise FileNotFoundError(f"no hand-counted nuclei in {path} (expected <sample>/<images>/"
                            f"cell_detection_validation with {MOSAIC} and {MANUAL.as_posix()})")


def import_counts(source, pthmosaic) -> list[tuple[str, int]]:
    """Copy the hand counts of another sample (its own and those it imported) into
    ``pthmosaic/imported counts/<sample>/``, to calibrate this sample on them.

    Returns ``(name, number of nuclei)`` of every imported count. A count imported again is replaced.
    """
    import shutil

    pthmosaic = Path(pthmosaic)
    src = find_count_folder(source)
    own_name = _sample_name(pthmosaic)
    done = []
    for name, folder in counted_mosaics(src):
        if name == "this sample":
            name = _sample_name(src)
        if name == own_name or folder.resolve() == pthmosaic.resolve():
            continue  # this sample's own count
        out = ensure_dir(pthmosaic / IMPORTED / name)
        ensure_dir((out / MANUAL).parent)
        shutil.copy2(folder / MOSAIC, out / MOSAIC)
        shutil.copy2(folder / MANUAL, out / MANUAL)
        n = len(load_count(out)[1])
        log.info(f"imported {n} hand-counted nuclei of {name} -> {out}")
        done.append((name, n))
    if not done:
        log.warning(f"nothing to import from {src}: only counts of this sample")
    return done


def remove_imported_counts(pthmosaic, names=None) -> None:
    """Forget the imported counts (all, or those in ``names``)."""
    import shutil

    imported = Path(pthmosaic) / IMPORTED
    if not imported.is_dir():
        return
    for d in sorted(imported.iterdir()):
        if d.is_dir() and (names is None or d.name in names):
            shutil.rmtree(d)
            log.info(f"imported count {d.name} removed")


def combine_counts(counts) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int]]]:
    """Side-by-side mosaic of several ``(mosaic, xym)`` with :data:`GAP` white pixels between them.

    Returns ``(image, xym, boxes)``, ``boxes`` = ``(x0, width, number of points)`` of each mosaic. A single
    mosaic is returned unchanged."""
    if len(counts) == 1:
        im, xym = counts[0]
        return im, xym, [(0, im.shape[1], len(xym))]
    H = max(im.shape[0] for im, _ in counts)
    W = sum(im.shape[1] for im, _ in counts) + GAP * (len(counts) - 1)
    out = np.full((H, W, 3), 255, np.uint8)
    pts, boxes, x0 = [], [], 0
    for im, xym in counts:
        h, w = im.shape[:2]
        out[:h, x0: x0 + w] = im[..., :3]
        pts.append(xym + [x0, 0])
        boxes.append((x0, w, len(xym)))
        x0 += w + GAP
    return out, np.vstack(pts), boxes


def _detection_image(im0) -> np.ndarray:
    """Blurred, inverted haematoxylin channel on which nuclei are bright peaks (``pkfnd`` input)."""
    imH, _ = stain_channels(im0, CVS_HE)
    return imgaussfilt(255 - imH, 1).astype(np.float64)


def detect_on_mosaic(pthmosaic) -> np.ndarray:
    """Nuclei detected on this sample's mosaic with its optimised parameters (N x 2 x, y)."""
    pthmosaic = Path(pthmosaic)
    params = load_mat(pthmosaic / "automatic detection" / "optimized_params.mat")
    xy = pkfnd(_detection_image(imread(pthmosaic / MOSAIC)), float(params["mb"]), int(params["sz"]))
    return np.asarray(xy, np.float64).reshape(-1, 2)


def _inside(p: np.ndarray, x0: int, w: int) -> np.ndarray:
    return p[(p[:, 0] >= x0) & (p[:, 0] < x0 + w)]


def get_nuclear_detection_parameters(pthmosaic, show: bool = True):
    """Optimise ``mb`` (minimum brightness) and ``sz`` (object size) against manual coordinates.

    Uses every counted mosaic of :func:`counted_mosaics`: ``pthmosaic/mosaic.tif`` with
    ``pthmosaic/manual detection/mosaic.mat`` (variable ``xym``) and the counts imported from other
    samples, side by side. Writes ``pthmosaic/automatic detection/optimized_params.mat`` and ``mosaic.mat``
    (the detection on this sample's mosaic); with imported counts also ``all counts.tif`` and
    ``all counts.mat`` (the side-by-side image with its manual and automatic coordinates).
    """
    pthmosaic = Path(pthmosaic)
    sources = counted_mosaics(pthmosaic)
    if not sources:
        raise FileNotFoundError(f"no hand-counted nuclei in {pthmosaic}: count the nuclei of the mosaic or "
                                "import the counts of another sample")
    counts = [load_count(folder) for _, folder in sources]
    im0, xym, boxes = combine_counts(counts)
    imB = _detection_image(im0)
    log.info(f"optimising nuclear detection against {len(xym)} manually counted nuclei ("
             + ", ".join(f"{name}: {n}" for (name, _), (_, _, n) in zip(sources, boxes)) + ")")
    if len(xym) < 100:
        log.warning(f"only {len(xym)} nuclei counted by hand: the optimised parameters may be unreliable "
                    "(a few hundred is better)")

    sz = 11
    mb, _, _, _, _, _ = calculate_optimal_vals(imB, np.arange(50, 201, 2), sz, xym)
    _, sz, _, _, _, _ = calculate_optimal_vals(imB, mb, np.arange(3, 22), xym)
    mb, sz, xya, TP, FP, FN = calculate_optimal_vals(imB, np.arange(mb - 10, mb + 11), sz, xym)

    outpth = ensure_dir(pthmosaic / "automatic detection")
    save_mat(outpth / "optimized_params.mat", mb=mb, sz=sz)
    xya = np.asarray(xya, np.float64).reshape(-1, 2)
    own = _inside(xya, *boxes[0][:2]) if sources[0][0] == "this sample" else np.zeros((0, 2))
    save_mat(outpth / "mosaic.mat", xya=own, TP=TP, FP=FP, FN=FN)
    uses_imported = [n for n, _ in sources] != ["this sample"]
    for f in ("all counts.tif", "all counts.mat"):  # from an earlier run with imported counts
        (outpth / f).unlink(missing_ok=True)
    if uses_imported:
        imwrite(outpth / "all counts.tif", im0)
        save_mat(outpth / "all counts.mat", xya=xya, xym=xym,
                 boxes=np.array([[x0, w] for x0, w, _ in boxes]))
    log.info(f"optimal detection parameters: minimum brightness {mb:g}, size {sz:g} -> "
             f"{outpth / 'optimized_params.mat'}")
    log.info(f"  on {'the mosaic' if len(sources) == 1 else 'all the counts'}: {round(TP * 100)}% true positives, "
             f"{round(FP * 100)}% false positives, {round(FN * 100)}% false negatives")
    if len(sources) > 1:
        for (name, _), (x0, w, n) in zip(sources, boxes):
            found, extra, _, _ = cell_cell_dist(_inside(xya, x0, w), _inside(xym, x0, w))
            log.info(f"    {name}: {len(found)} of {n} found ({len(found) / max(n, 1):.0%}), "
                     f"{len(extra)} extra")
    if TP < 0.8:
        log.warning(f"  only {round(TP * 100)}% of the hand-counted nuclei are found: check the count "
                    "and the colour deconvolution (Hchannel)")
    if show:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(im0)
        ax.scatter(xym[:, 0], xym[:, 1], facecolors="none", edgecolors="c", label="manual coords")
        ax.scatter(xya[:, 0], xya[:, 1], c="y", marker="*", label="automatic coords")
        ax.legend()
        fig.savefig(outpth / "detection_check.png", dpi=150, bbox_inches="tight")
        plt.show(block=False)
    return mb, sz
