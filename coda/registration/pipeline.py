"""Serial registration drivers (ports of calculate_image_registration and apply_image_registration)."""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np

from ..imutils import (channel_mode, imcrop, imresize, imrotate, mode1d, rgb2gray, select_rectangle,
                       warp_affine, warp_displacement)
from ..io import ensure_dir, ensure_image_order, image_size, imread, imwrite, list_files, list_images, load_mat, save_mat
from .elastic import calculate_elastic_registration
from . import accel
from .global_reg import ORIENTATIONS, calculate_global_reg, register_global_im, search_angles
from .preprocess import pad_im_both2, preprocessing
from ..log import Progress, timed
from .tissue import get_ims

log = logging.getLogger(__name__)

DEFAULT_REGE = {"szE": 251, "bfE": 200, "diE": 100}
METHODS = ("coda", "simpleitk")


FIX_KEYS = ("onto", "flip", "rotation", "elastic")


class RegistrationSettingsError(ValueError):
    """Wrong per-section fixes or section names given to the registration."""


def _match_stem(name: str, stems: list[str]) -> int | None:
    """Index of the section called ``name`` (with or without its extension, any case)."""
    key = str(name).strip().casefold()
    for i, st in enumerate(stems):
        if key == st.casefold():
            return i
    key = Path(key).stem
    for i, st in enumerate(stems):
        if key == st.casefold():
            return i
    return None


def _side(i: int, zc0: int) -> int:
    return (i > zc0) - (i < zc0)


def _parse_fixes(fixes: dict | None, stems: list[str], zc0: int) -> dict[int, dict]:
    """``{section name: {onto, flip, rotation, elastic}}`` -> ``{section index: fixes}`` (validated)."""
    out = {}
    for name, fx in (fixes or {}).items():
        i = _match_stem(name, stems)
        if i is None:
            raise RegistrationSettingsError(f"fixes for an unknown section '{name}' (sections: {', '.join(stems)})")
        if not isinstance(fx, dict):
            raise RegistrationSettingsError(f"the fixes of '{name}' must be a table of settings")
        bad = [k for k in fx if k not in FIX_KEYS]
        if bad:
            raise RegistrationSettingsError(f"unknown fix {', '.join(bad)} for '{name}' "
                                            f"(allowed: {', '.join(FIX_KEYS)})")
        if not fx:
            continue
        if i == zc0:
            raise RegistrationSettingsError(f"'{name}' is the reference section: it is not moved, so it takes no fixes")
        fx = dict(fx)
        if "onto" in fx:
            o = _match_stem(fx["onto"], stems)
            if o is None:
                raise RegistrationSettingsError(f"'{name}': onto = '{fx['onto']}' is not a section of the stack")
            # sections are registered from the reference outwards: the target must be done before
            if o != zc0 and (_side(o, zc0) != _side(i, zc0) or abs(o - zc0) >= abs(i - zc0)):
                raise RegistrationSettingsError(
                    f"'{name}' can only be registered onto a section between it and the reference section "
                    f"'{stems[zc0]}' (included); '{stems[o]}' is not")
            fx["onto"] = o
        for key in ("flip", "elastic"):
            if key in fx:
                fx[key] = bool(fx[key])
        if "rotation" in fx:
            fx["rotation"] = float(fx["rotation"])
        out[i] = fx
    return out


def describe_fixes(fx: dict, stems: list[str] | None = None) -> str:
    """Short text of a section's fixes, e.g. ``onto S 8, flip, rotation 180, no elastic``."""
    parts = []
    if "onto" in fx:
        o = fx["onto"]
        parts.append(f"onto {stems[o] if stems is not None and isinstance(o, int) else o}")
    if "flip" in fx:
        parts.append("flip" if fx["flip"] else "no flip")
    if "rotation" in fx:
        parts.append(f"rotation {float(fx['rotation']):g}")
    if fx.get("elastic") is False:
        parts.append("no elastic")
    return ", ".join(parts)


def _global_grey(pth: Path, stem: str, tp: str, IHC: int, szz, padall, matpth: Path):
    """Globally registered grey image and tissue mask of an already registered section."""
    im, TA = get_ims(pth, stem, tp, IHC)
    _, img, TA, _ = preprocessing(im, TA, szz, padall, IHC)
    d = load_mat(matpth / f"{stem}.mat")
    if "T" not in d:
        return img, TA
    T, cent, f = np.asarray(d["T"]), np.asarray(d["cent"]), int(d["f"])
    return register_global_im(img, T, cent, f, mode1d(img)), register_global_im(TA, T, cent, f, 0)


def calculate_image_registration(pth, IHC: int = 0, zc: int | None = None, regE: dict | None = None,
                                 tpout: str = "jpg", rng: np.random.Generator | None = None,
                                 fixes: dict | None = None, orientations=ORIENTATIONS,
                                 flip_search: bool = True, device: str | None = "", method: str = "coda",
                                 sitk: dict | None = None) -> None:
    """Nonlinear registration of a series of 2D sections (tif or jpg images in ``pth``).

    Parameters
    ----------
    pth : folder with the images to register (ideally ~1x / 10 um per pixel)
    IHC : 1 if the stack contains IHC images, 0 (default) for H&E only
    zc : 1-based index of the reference image; default = centre of the list
    regE : dict with ``szE`` (tile size), ``bfE`` (buffer) and ``diE`` (tile spacing)
    fixes : per-section fixes ``{section name: {...}}`` with any of
            ``onto`` (name of the section to register onto: between it and the reference, included),
            ``flip`` (True/False: force the vertical flip), ``rotation`` (starting angle in degrees,
            counter-clockwise) and ``elastic`` (False: global registration only)
    orientations : how the sections can be turned relative to each other on the slides (degrees);
            the global registration searches starting angles around these only. ``[0]`` (all
            mounted the same way up) is about 3 times faster than the default ``[0, 90, 180, 270]``
    flip_search : False to never try the vertically flipped section (unless a section's fix says so)
    device : "" (default) the GPU if PyTorch sees one, "cuda" or "cpu" (see :mod:`coda.registration.accel`)
    method : "coda" (default): CODA's elastic registration (tile cross-correlation); "simpleitk": CODA's
            global search, then SimpleITK's rigid refinement and B-spline registration
            (see :mod:`coda.registration.sitk_reg`)
    sitk : settings of the "simpleitk" method: ``grid`` (pixels between B-spline control points) and
            ``iterations``

    Outputs (inside ``pth``)
    ------------------------
    registered/                                        globally registered images
    registered/elastic registration/                   elastically registered images
    registered/elastic registration/save_warps/*.mat   T, f, cent, szz, padall, krf per image
    registered/elastic registration/save_warps/D/*.mat D (cumulative) and Dmv displacement fields,
                                                       tiles (x, y, dx, dy) of the elastic registration
    """
    regE = dict(DEFAULT_REGE if regE is None else regE)
    method = str(method or "coda").lower()
    if method not in METHODS:
        raise RegistrationSettingsError(f"method = {method!r}: use one of {', '.join(METHODS)}")
    if method == "simpleitk":
        from . import sitk_reg

        if not sitk_reg.available():
            raise RegistrationSettingsError('method = "simpleitk" needs SimpleITK:  pip install SimpleITK')
        sitk = {**sitk_reg.DEFAULTS, **(sitk or {})}
    rng = np.random.default_rng() if rng is None else rng
    pth = Path(pth)
    imlist = ensure_image_order(pth, ("tif", "jpg"))
    if not imlist:
        log.warning(f"no tif/jpg images found in {pth}")
        return
    if len(imlist) < 2:
        log.warning(f"only one image in {pth}: nothing to register")
    tp = imlist[0].suffix[1:]
    n = len(imlist)

    zc0 = (math.ceil(n / 2) if zc is None else int(zc)) - 1
    stems = [f.stem for f in imlist]
    fixes = _parse_fixes(fixes, stems, zc0)
    try:
        accel.configure(device)
    except RuntimeError as e:
        raise RegistrationSettingsError(str(e)) from e
    try:
        angles = search_angles(orientations)
    except (TypeError, ValueError) as e:
        raise RegistrationSettingsError(f"orientations = {orientations!r}: {e}") from e
    rf = list(range(zc0, 0, -1)) + list(range(zc0, n - 1))
    mv = list(range(zc0 - 1, -1, -1)) + list(range(zc0 + 1, n))

    szz = np.zeros(2, dtype=int)
    for f in imlist:
        h, w = image_size(f)
        szz = np.maximum(szz, [h, w])

    padall = 250
    rsc = 2 if IHC == 1 else 6
    iternum = 5

    outpthG = ensure_dir(pth / "registered")
    outpthE = ensure_dir(outpthG / "elastic registration")
    outpthE2 = ensure_dir(outpthE / "check")
    matpth = ensure_dir(outpthE / "save_warps")
    Dpth = ensure_dir(matpth / "D")

    stem = imlist[zc0].stem
    imzc, TAzc = get_ims(pth, stem, tp, IHC)
    imzc, imzcg, TAzc, _ = preprocessing(imzc, TAzc, szz, padall, IHC)
    log.info(f"registration of {n} sections in {pth}; reference section {zc0 + 1}/{n}: {stem}")
    log.info(f"method: {method}" + (f" (B-spline grid {sitk['grid']} px, {sitk['iterations']} iterations)"
                                    if method == "simpleitk" else ""))
    log.debug(f"common size {szz.tolist()} px + {padall} px border, elastic settings {regE}, "
              f"{'IHC' if IHC == 1 else 'H&E'} mode, {len(angles)} starting angles "
              f"(orientations {list(orientations)}), flip search {'on' if flip_search else 'off'}")
    imwrite(outpthG / f"{stem}.{tpout}", imzc)
    imwrite(outpthE / f"{stem}.{tpout}", imzc)
    save_mat(matpth / f"{stem}.mat", zc=zc0, szz=szz, padall=padall)

    img, TA = imzcg, TAzc
    img0, TA0, krf0 = imzcg, TAzc, zc0
    img00, TA00, krf00 = imzcg, TAzc, zc0
    refA = refB = refC = (imzcg, TAzc, zc0)

    prog = Progress(log, len(mv), "registering")
    low_scores = []
    for kk in range(len(mv)):
        stem = imlist[mv[kk]].stem
        prog.start(f"{stem} onto {imlist[rf[kk]].stem}")
        immv0, TAmv = get_ims(pth, stem, tp, IHC)
        immv, immvg, TAmv, fillval = preprocessing(immv0, TAmv, szz, padall, IHC)

        if rf[kk] == zc0:  # reset reference images when at the centre
            refA = (img, TA, zc0)
            refB = (img0, TA0, krf0)
            refC = (img00, TA00, krf00)

        dfile = Dpth / f"{stem}.mat"
        mfile = matpth / f"{stem}.mat"
        if dfile.exists():
            prog.skip("registration already calculated")
            d = load_mat(mfile)
            T, cent, f = np.asarray(d["T"]), np.asarray(d["cent"]), int(d["f"])
            immvGg = register_global_im(immvg, T, cent, f, mode1d(immvg))
            TAmvG = register_global_im(TAmv, T, cent, f, 0)
        else:
            fx = fixes.get(mv[kk], {})
            if fx:
                log.info(f"  fixes for {stem}: {describe_fixes(fx, stems)}")
            kw = {"flip": fx.get("flip", None if flip_search else False), "rotation": fx.get("rotation"),
                  "angles": angles}
            RB = RC = 0.4
            ct = 0.8 if IHC == 1 else 0.945
            target = refA
            if "onto" in fx:  # imposed reference section: no fallback onto other sections
                o = fx["onto"]
                target = next((r for r in (refA, refB, refC) if r[2] == o), None)
                if target is None:
                    target = ((imzcg, TAzc, zc0) if o == zc0
                              else _global_grey(pth, stems[o], tp, IHC, szz, padall, matpth) + (o,))
                ct = RB = RC = -1.0  # never fall back onto another section
            with timed(log, "  global registration"):
                immvGg, T, cent, f, R = calculate_global_reg(target[0], immvg, rsc, iternum, IHC, **kw)
                resB = resC = None
                # the fallback references can be the same section (at the start of each side):
                # registering onto it again would give the same result
                if refB[2] == target[2]:
                    RB = -1.0
                elif R < ct:
                    log.debug(f"  overlap {R:.3f} < {ct} with {imlist[refA[2]].stem}, "
                              f"trying {imlist[refB[2]].stem}")
                    resB = calculate_global_reg(refB[0], immvg, rsc, iternum, IHC, **kw)
                    RB = resB[4]
                if refC[2] in (target[2], refB[2]):
                    RC = -1.0
                elif R < ct and RB < ct:
                    log.debug(f"  overlap {max(R, RB):.3f} < {ct} again, trying {imlist[refC[2]].stem}")
                    resC = calculate_global_reg(refC[0], immvg, rsc, iternum, IHC, **kw)
                    RC = resC[4]
            RR = [R, RB, RC]
            ii = int(np.argmax(RR))
            if ii == 0:
                imrfg, TArf, krf = target
            elif ii == 1:
                immvGg, T, cent, f, _ = resB
                imrfg, TArf, krf = refB
            else:
                immvGg, T, cent, f, _ = resC
                imrfg, TArf, krf = refC
            score = float(RR[ii])
            log.debug(f"  overlap scores {[round(float(r), 3) for r in RR]} -> registered onto "
                      f"{imlist[krf].stem}")
            if f:
                log.info(f"  {stem} was flipped vertically to match (section mounted upside down?)")
            if score < 0.8:
                low_scores.append((stem, score))
                log.warning(f"  low tissue overlap after global registration ({score:.2f}): "
                            f"check {stem} in {outpthG}")

            save_mat(mfile, T=T, f=f, cent=cent, szz=szz, padall=padall, krf=krf, score=score)
            immvG = register_global_im(immv, T, cent, f, fillval)
            TAmvG = register_global_im(TAmv, T, cent, f, 0)
            imwrite(outpthG / f"{stem}.{tpout}", immvG)

            tiles = []
            if fx.get("elastic", True) and method == "simpleitk":
                with timed(log, "  SimpleITK registration"):
                    Dmv, info = sitk_reg.sitk_registration(imrfg, immvGg, TArf, TAmvG, **sitk)
                log.debug(f"  rigid refinement {info['angle']:.2f}°, shift ({info['shift'][0]:.1f}, "
                          f"{info['shift'][1]:.1f}) px; tissue overlap {info['overlap_before']:.3f} -> "
                          f"{info['overlap_after']:.3f}")
                if not info["kept"]:
                    log.warning(f"  SimpleITK lowered the tissue overlap of {stem} ({info['overlap_before']:.3f}"
                                f" -> {info['overlap_after']:.3f}): global registration only for it")
            elif fx.get("elastic", True):
                with timed(log, "  elastic registration"):
                    Dmv = calculate_elastic_registration(imrfg, immvGg, TArf, TAmvG, regE["szE"], regE["bfE"],
                                                         regE["diE"], rng=rng, tiles=tiles)[0]
            else:
                szim = np.array(immvGg.shape[:2])
                szo = np.round(szim / 5).astype(int) if szim.max() > 2000 else szim
                Dmv = np.zeros((int(szo[0]), int(szo[1]), 2))
                log.info("  elastic registration skipped (fix: elastic = false)")
            if method == "coda":
                log.debug(f"  {len(tiles)} tiles with enough tissue for the elastic registration")
            mag = np.hypot(Dmv[..., 0], Dmv[..., 1])
            log.debug(f"  elastic displacement: median {np.median(mag):.1f} px, max {mag.max():.1f} px")
            ref_dfile = Dpth / f"{imlist[krf].stem}.mat"
            if kk == 0 or not ref_dfile.exists():
                save_mat(ref_dfile, D=np.zeros_like(Dmv))
            Dref = np.asarray(load_mat(ref_dfile)["D"], np.float64)
            if Dref.shape != Dmv.shape:
                Dref = imresize(Dref, size=Dmv.shape[:2])
            D = Dref + Dmv
            save_mat(dfile, D=D, Dmv=Dmv, tiles=np.asarray(tiles, np.float64).reshape(-1, 4),
                     tile_size=regE["szE"])

            immvE = warp_displacement(immvG, D, fill=fillval)
            imwrite(outpthE / f"{stem}.{tpout}", immvE)
            imwrite(outpthE2 / f"{stem}.{tpout}", immvE[::3, ::3])
            prog.done(f"overlap {score:.2f}")

        # roll the reference images
        refC = refB
        refB = refA
        refA = (immvGg, TAmvG, mv[kk])
        if mv[kk] == mv[0]:
            img0, TA0, krf0 = immvGg, TAmvG, mv[kk]
        if len(mv) > 1 and mv[kk] == mv[1]:
            img00, TA00, krf00 = immvGg, TAmvG, mv[kk]
    prog.finish()
    if low_scores:
        log.warning(f"{len(low_scores)} section(s) with a low overlap score: "
                    + ", ".join(f"{s} ({r:.2f})" for s, r in low_scores)
                    + f". Look at them in {outpthE}; a wrong section order or a damaged section "
                      "is the usual cause.")


# ---------------------------------------------------------------------------
def _register_IM(IM, T, scale, cent, fill):
    cent = np.asarray(cent, np.float64) * scale
    T = np.asarray(T, np.float64).copy()
    T[2, :2] *= scale
    return warp_affine(IM, T, cent, fill=fill, order=0)


def _get_cropim(pthdata: Path, scale: float):
    """Interactive rotation + crop selection on the registered 1x images."""
    pth1 = pthdata.parent
    imlist = list_images(pth1, ("tif", "jpg"))
    im1 = rgb2gray(imread(imlist[0]))
    im2 = rgb2gray(imread(imlist[len(imlist) // 2]))
    im3 = rgb2gray(imread(imlist[-1]))
    im = np.stack([im1, im2, im3], axis=2)
    import matplotlib.pyplot as plt

    while True:
        rot = float(input("angle?\n"))
        fig, ax = plt.subplots()
        ax.imshow(imrotate(im, rot))
        ax.set_title(f"rotation {rot} deg - close the window to continue")
        plt.show(block=True)
        if input("is good? (1 = yes, 0 = no)\n").strip() == "1":
            break
    im = imrotate(im, rot)
    rr = np.array(select_rectangle(im, "select the crop region"), dtype=np.float64)
    return rot, np.round(rr) * scale


def apply_image_registration(pthim, pthdata, scale: float, padnum=None, cropim=0, redo: bool = False) -> None:
    """Apply a calculated registration to another (typically higher resolution) image series.

    pthim    folder with the images to register
    pthdata  the ``save_warps`` folder written by :func:`calculate_image_registration`
    scale    resolution ratio between ``pthim`` and the registration images (10x vs 1x -> 10)
    padnum   fill value; default = per-channel mode of each image
    cropim   0: no crop; True: interactive crop; or ``(rot, x, y, w, h)``
    redo     overwrite existing results

    Output: ``pthim/registeredE/`` with the registered images.
    """
    pthim = Path(pthim)
    pthdata = Path(pthdata)
    imlist = list_images(pthim, ("tif", "jp2", "jpg"))
    if not imlist:
        log.warning(f"no tif/jp2/jpg images found in {pthim}")
        return
    fl = imlist[0].suffix[1:]
    outpth = ensure_dir(pthim / "registeredE")
    matlist = list_files(pthdata / "D", "mat")

    szz = padall = None
    for m in matlist:
        if (pthdata / m.name).exists():
            d = load_mat(pthdata / m.name)
            if "szz" in d:
                szz, padall = np.asarray(d["szz"]).astype(int), int(d["padall"])
                break
    if szz is None:
        raise FileNotFoundError("no registration data with szz/padall found in " + str(pthdata))
    padall = int(math.ceil(padall * scale))
    refsize = np.ceil(szz * scale).astype(int)

    rot = rr = None
    if cropim is not False and cropim is not None and not (np.isscalar(cropim) and cropim == 0):
        crop_file = outpth / "crop_data.mat"
        if crop_file.exists():
            d = load_mat(crop_file)
            rot, rr = float(d["rot"]), np.asarray(d["rr"], np.float64)
        else:
            if cropim is True or (np.isscalar(cropim) and cropim == 1):
                rot, rr = _get_cropim(pthdata, scale)
            else:
                rot, rr = float(cropim[0]), np.asarray(cropim[1:], np.float64)
            save_mat(crop_file, rot=rot, rr=rr)

    log.info(f"applying the registration in {pthdata} to {pthim} (scale {scale:g}) -> {outpth}")
    names = {m.stem for m in matlist}
    missing = [f.name for f in imlist if f.stem not in names]
    if missing:
        log.warning(f"{len(missing)} image(s) have no registration data and are left out: " + ", ".join(missing))
    count = 0
    prog = Progress(log, len(matlist), "applying registration")
    for m in matlist:
        stem = m.stem
        imnm = f"{stem}.{fl}"
        prog.start(imnm)
        if (outpth / imnm).exists() and not redo:
            prog.skip("already registered")
            continue
        if not (pthim / imnm).exists():
            prog.skip("no image to register")
            log.warning(f"  {imnm} not found in {pthim}: section left out of the registered stack")
            continue
        datafileE = pthdata / f"{stem}.mat"
        datafileD = pthdata / "D" / f"{stem}.mat"

        IM = imread(pthim / imnm)
        szim = np.array(IM.shape[:2])
        pn = channel_mode(IM) if padnum is None else np.atleast_1d(np.asarray(padnum, np.float64))
        if szim[0] > refsize[0] or szim[1] > refsize[1]:
            a = np.minimum(szim, refsize)
            IM = IM[: a[0], : a[1]]
        IM = pad_im_both2(IM, refsize, padall, pn)

        d = load_mat(datafileE) if datafileE.exists() else {}
        if "T" in d:
            T, cent, f = np.asarray(d["T"]), np.asarray(d["cent"]), int(d["f"])
            log.debug(f"  padded image {IM.shape[1]} x {IM.shape[0]} px, flip {f}, "
                      f"fill {np.asarray(pn).round().tolist()}")
            if f == 1:
                IM = IM[::-1]
            IMG = _register_IM(IM, T, scale, cent, pn)
            D = np.asarray(load_mat(datafileD)["D"], np.float64)
            IME = warp_displacement(IMG, D, fill=pn, scale=scale)  # D enlarged band by band
        else:  # reference image: no transformation
            log.debug("  reference section: no transformation")
            IME = IM

        if count == 0:  # visual check against the 1x registered image
            pth1 = pthdata.parent
            ref = None
            for ext in ("jpg", "tif"):
                if (pth1 / f"{stem}.{ext}").exists():
                    ref = imread(pth1 / f"{stem}.{ext}")
                    break
            if ref is not None:
                im2 = imresize(IME, size=ref.shape[:2], method="nearest")
                g1 = rgb2gray(ref).astype(np.float64)
                g2 = rgb2gray(im2).astype(np.float64)
                g2 = g2 / max(g2.max(), 1) * 255
                overlay = np.stack([g1, g2, g1], axis=2)
                imwrite(outpth / "check_first_image.jpg", overlay.astype(np.uint8))
                log.info(f"  check image written: {outpth / 'check_first_image.jpg'} (green = these images, "
                         "magenta = 1x registration; they should overlap)")

        if rot is not None:
            IME = imrotate(IME, rot)
            IME = imcrop(IME, rr)
        imwrite(outpth / imnm, IME)
        count += 1
        prog.done()
    prog.finish()


# ---------------------------------------------------------------------------
def _reference_index(matpth: Path, stems: list[str]) -> int | None:
    for i, st in enumerate(stems):
        f = matpth / f"{st}.mat"
        if f.exists() and "T" not in load_mat(f):
            return i
    return None


def sections_to_redo(pth, names) -> list[str]:
    """Sections whose registration must be calculated again to redo ``names``.

    Sections are registered from the reference outwards, each onto a neighbour closer to the
    reference, so redoing a section also redoes every section farther from the reference on the same
    side, and the sections registered onto any of them (the first sections of the other side can be). Returned in stack order. Raises :class:`RegistrationSettingsError` for unknown names or
    the reference section.
    """
    pth = Path(pth)
    stems = [f.stem for f in list_images(pth, ("tif", "jpg"))]
    matpth = pth / "registered" / "elastic registration" / "save_warps"
    zc0 = _reference_index(matpth, stems)
    if zc0 is None:
        raise RegistrationSettingsError(f"no registration to redo in {pth} (run the registration first)")
    redo = set()
    for name in names:
        i = _match_stem(name, stems)
        if i is None:
            raise RegistrationSettingsError(f"unknown section '{name}' (sections: {', '.join(stems)})")
        if i == zc0:
            raise RegistrationSettingsError(
                f"'{stems[i]}' is the reference section: it is not moved. To change the reference, set "
                "[registration] reference and redo every section (delete the 'registered' folder)")
        redo.update(_outwards(i, zc0, len(stems)))
    # the first sections of one side can also be registered onto the first ones of the other side
    # (fallback references): redo them too when what they were registered onto is redone
    krf = {}
    for j, st in enumerate(stems):
        f = matpth / f"{st}.mat"
        if f.exists():
            d = load_mat(f)
            if "krf" in d:
                krf[j] = int(np.asarray(d["krf"]).ravel()[0])
    changed = True
    while changed:
        extra = {j for j, k in krf.items() if k in redo and j not in redo}
        changed = bool(extra)
        for j in extra:
            redo.update(_outwards(j, zc0, len(stems)))
    return [stems[j] for j in sorted(redo)]


def _outwards(i: int, zc0: int, n: int) -> set[int]:
    """Section ``i`` and the sections farther from the reference ``zc0`` on its side."""
    return {j for j in range(n) if _side(j, zc0) == _side(i, zc0) and abs(j - zc0) >= abs(i - zc0)}


def reset_registration(pth, names, root=None, registered_dirs=(), backup=None) -> list[str]:
    """Prepare a new registration of the sections ``names`` (and of those depending on them).

    Their registration results are moved to ``backup`` (default:
    ``root/registration_backup/<date-time>``, keeping the paths relative to ``root``), so the next
    :func:`calculate_image_registration` calculates them again. ``registered_dirs``: other folders
    holding registered images or coordinates of these sections (e.g. ``10x/registeredE``), moved too
    so that applying the registration redoes them. Returns the sections reset.
    """
    import shutil
    import time

    pth = Path(pth)
    root = Path(root) if root else pth.parent
    stems = sections_to_redo(pth, names)
    if backup is None:
        backup = root / "registration_backup" / time.strftime("%Y-%m-%d_%H-%M-%S")
    backup = Path(backup)
    outG = pth / "registered"
    outE = outG / "elastic registration"
    folders = [outG, outE, outE / "check", outE / "save_warps", outE / "save_warps" / "D", *map(Path, registered_dirs)]
    keys = {st.casefold() for st in stems}
    moved = 0
    for folder in folders:
        if not folder.is_dir():
            continue
        for f in folder.iterdir():
            if f.is_file() and f.stem.casefold() in keys:
                try:
                    rel = f.relative_to(root)
                except ValueError:
                    rel = Path(f.parent.name) / f.name
                ensure_dir((backup / rel).parent)
                shutil.move(str(f), str(backup / rel))
                moved += 1
    log.info(f"{len(stems)} section(s) to register again: {', '.join(stems)}")
    if moved:
        log.info(f"their previous results ({moved} files) were moved to {backup}")
    return stems
