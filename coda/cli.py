"""Command-line interface: ``coda <step> SAMPLE``.

Every step works on one sample folder (the folder holding the whole-slide images of one stack)
and reads its settings from ``SAMPLE/coda.toml``, created by ``coda init SAMPLE``.
Run ``coda --help`` or ``coda <step> --help`` for details.
"""
from __future__ import annotations

import argparse
import logging
import platform
import sys
import time
from pathlib import Path

from .log import Cancelled
from .project import CONFIG_FILE, CONFIG_TEMPLATE, LOG_FILE, CodaError, Sample  # noqa: F401

log = logging.getLogger("coda.cli")


def path_arg(text: str) -> str:
    r"""A path given on the command line, cleaned of stray quotes.

    On Windows, a quoted path ending with a backslash, e.g. ``'C:\Data\Sample A\'`` in PowerShell,
    reaches the program as ``C:\Data\Sample A"``: the final ``\"`` is read as an escaped quote.
    ``"`` cannot appear in a Windows path, so it is removed from both ends, as are matching single
    quotes (cmd.exe passes them through).
    """
    text = text.strip().strip('"').strip()
    if len(text) >= 2 and text[0] == text[-1] == "'":
        text = text[1:-1].strip()
    return text


# --------------------------------------------------------------------------- commands

def cmd_init(a):
    folder = Path(a.sample).resolve()
    if not folder.is_dir():
        raise CodaError(f"{folder} is not a folder")
    out = folder / CONFIG_FILE
    if out.exists() and not a.force:
        raise CodaError(f"{out} already exists (use --force to overwrite)")
    out.write_text(CONFIG_TEMPLATE, encoding="utf-8")
    log.info(f"settings written to {out}")
    _show_order(folder)


def _show_order(folder: Path):
    from .io import ensure_image_order, list_images

    for ext in ("ndpi", "svs", "scn", "tif", "jpg"):
        if list_images(folder, (ext,)):
            ensure_image_order(folder, (ext,))
            return
    log.info(f"no images found in {folder}")


def cmd_order(a):
    _show_order(Path(a.sample).resolve())


def _make_masks(s, skip_downsample: bool, redo=None) -> list[str]:
    """Downsampling (unless skipped) and tissue masks (made again for ``redo``). Returns the sections whose
    mask was made again."""
    import time

    from .downsample import create_downsampled_tif_images
    from .registration import calculate_tissue_ws, reset_tissue_masks

    if not skip_downsample:
        log.info("== downsampling")
        create_downsampled_tif_images(s.path, s.resolutions, s.folders)
    redone = []
    if redo:
        backup = s.path / "registration_backup" / time.strftime("%Y-%m-%d_%H-%M-%S") / s.reg_images.name / "TA"
        redone = reset_tissue_masks(s.reg_images, redo, backup)
        if not redone:
            raise CodaError(f"no tissue mask found for {', '.join(redo)} in {s.reg_images / 'TA'}")
    log.info("== tissue masks")
    calculate_tissue_ws(s.reg_images, threshold=s.mask_threshold)
    return redone


def cmd_masks(a):
    s = Sample(a.sample, a.config)
    redone = _make_masks(s, a.skip_downsample, a.redo)
    log.info(f"done. Check the masks in {s.reg_images / 'TA'} (e.g. in the GUI: coda gui SAMPLE), then run "
             "coda register")
    registered = [n for n in redone if (s.warps / "D" / f"{n}.mat").exists()]
    if registered:
        log.warning(f"{', '.join(registered)} were registered with their previous mask: register them again "
                    f"with  coda register SAMPLE --redo " + " ".join(f'"{n}"' for n in registered))


def cmd_register(a):
    s = Sample(a.sample, a.config)
    from .registration import RegistrationSettingsError, calculate_image_registration, reset_registration

    r = s.section("registration")
    redone = []
    if a.redo:
        log.info("== preparing the new registration")
        try:
            redone = reset_registration(s.reg_images, a.redo, root=s.path, registered_dirs=s.registered_dirs())
        except RegistrationSettingsError as e:
            raise CodaError(str(e)) from e
    _make_masks(s, a.skip_downsample or bool(a.redo))  # only what is missing (see coda masks)
    log.info("== registration")
    ref = int(r.get("reference", 0))
    try:
        calculate_image_registration(
            s.reg_images, IHC=int(bool(r.get("ihc", False))), zc=ref or None,
            regE={"szE": int(r.get("tile", 251)), "bfE": int(r.get("buffer", 200)),
                  "diE": int(r.get("spacing", 100))},
            fixes=s.registration_fixes,
            orientations=r.get("orientations", [0, 90, 180, 270]),
            flip_search=bool(r.get("flip_search", True)),
            device=str(r.get("device", "")),
            method=str(r.get("method", "coda")),
            sitk={"grid": int(r.get("sitk_grid", 100)), "iterations": int(r.get("sitk_iterations", 100))},
        )
    except RegistrationSettingsError as e:
        raise CodaError(f"{e} (see [registration.sections] in {s.config_file})") from e
    log.info(f"done. Check {s.reg_images / 'TA'} and {s.reg_images / 'registered' / 'elastic registration'}")
    if redone and any(d.is_dir() for d in s.registered_dirs()):
        log.warning("the registration of these sections changed: run  coda volume  (and  coda cells) again to "
                    "update the registered images and the volume")


def cmd_segment(a):
    s = Sample(a.sample, a.config)
    from .segmentation import annotation_sources, archive_model, get_backend, train_image_segmentation
    from .segmentation.annotations import LABELS_DIR

    cfg = s.segmentation_config()
    try:
        get_backend(cfg.backend)
    except ValueError as e:
        raise CodaError(f"{e} ([segmentation] backend in {s.config_file})") from e
    if a.retrain and a.no_train:
        raise CodaError("--retrain and --no-train can't be used together")
    if not a.no_train and not annotation_sources(cfg.pth):
        raise CodaError(f"no annotations in {cfg.pth}: put ImageScope .xml files there, or label images in "
                        f"{cfg.pth / LABELS_DIR} (e.g. annotate in the GUI: coda gui SAMPLE)")
    if a.retrain:
        archive_model(cfg.pthDL)
    try:
        train_image_segmentation(cfg, do_train=not a.no_train, do_test=not a.no_test,
                                 do_classify=not a.no_classify)
    except ModuleNotFoundError as e:
        raise CodaError(str(e)) from e
    log.info(f"done. Classified images in {s.classified}")


def cmd_volume(a):
    s = Sample(a.sample, a.config)
    from .registration import apply_image_registration
    from .volume import build_tissue_volume

    cfg = s.segmentation_config()
    v = s.section("volume")
    crop = list(a.crop) if a.crop else list(v.get("crop", [])) or None
    log.info("== registering the classified images")
    apply_image_registration(s.classified, s.warps, scale=s.scale)
    if a.register_only:
        log.info(f"done. Registered classified images in {s.classified / 'registeredE'}")
        return
    log.info("== building the volume")
    build_tissue_volume(s.classified / "registeredE", s.volume, int(v.get("downsample", 4)), cfg.nwhite,
                        cfg.cmap, rr=crop)
    log.info(f"done. Volume in {s.volume / 'volume.npz'}")
    from .results import export_results

    export_results(s)


def cmd_cells_calibrate(a):
    s = Sample(a.sample, a.config)
    from .cells import get_nuclear_detection_parameters, make_cell_detection_mosaic, manual_cell_count
    from .cells.validation import counted_mosaics, import_counts

    c = s.section("cells")
    pthmosaic = s.mosaic_folder
    if a.counts_from:  # reuse counts made on other samples: no window
        for other in a.counts_from:
            log.info(f"== importing the hand counts of {other}")
            import_counts(other, pthmosaic)
        log.info("calibrating on: " + ", ".join(n for n, _ in counted_mosaics(pthmosaic)))
    else:
        if not (pthmosaic / "mosaic.tif").exists():
            log.info("== mosaic: click a region on each low-resolution image")
            make_cell_detection_mosaic(s.images, s.reg_images, num=int(c.get("mosaic_grid", 3)),
                                       sxy=int(c.get("mosaic_half_size", 100)))
        log.info("== manual count: left-click each nucleus, 'u' undo, 'n' next, 'q' save and quit")
        manual_cell_count(pthmosaic)
    log.info("== optimising detection parameters")
    get_nuclear_detection_parameters(pthmosaic)
    log.info(f"done. Parameters in {pthmosaic / 'automatic detection' / 'optimized_params.mat'}")


def cmd_cells(a):
    s = Sample(a.sample, a.config)
    from .cells import cell_detection, deconvolve_histological_images
    from .registration import register_cell_coordinates
    from .volume import build_cell_volume

    c = s.section("cells")
    params = s.mosaic_folder / "automatic detection"
    if not (params / "optimized_params.mat").exists():
        raise CodaError(f"no detection parameters in {params}\n       run first:  coda cells-calibrate \"{s.path}\"")
    log.info("== colour deconvolution")
    deconvolve_histological_images(s.images, stain_type=2 if str(c.get("stain", "HE")).upper() == "IHC" else 1)
    log.info("== nuclear detection")
    cell_detection(s.images / "Hchannel", params)
    log.info("== registering the coordinates")
    coords = s.images / "Hchannel" / "cell_coords"
    register_cell_coordinates(s.reg_images, coords, s.scale)
    if (s.volume / "volume.npz").exists():
        log.info("== building the cell volume")
        build_cell_volume(s.classified / "registeredE", coords / "cell_coordinates_registered", s.volume, 1,
                          s.segmentation_config().nwhite)
        log.info(f"done. Cell volume in {s.volume / 'volcell.npz'}")
        from .results import export_results

        export_results(s)
    else:
        log.info("done. Run 'coda volume' and then this step again to build the cell volume.")


def cmd_export(a):
    from .results import export_results

    if export_results(Sample(a.sample, a.config)) is None:
        raise CodaError("no volume yet: run  coda volume  first")


def cmd_visium_count(a):
    from .visium import HE_cell_count_visium

    HE_cell_count_visium(a.folder, min_brightness=a.min_brightness, size=a.size)


def cmd_gui(a):
    try:
        import napari  # noqa: F401
        import tomlkit  # noqa: F401

        from .gui import launch
    except ImportError as e:
        raise CodaError(f"the GUI needs napari ({e}); install it with:  pip install -e \".[gui]\"")
    launch(a.sample)


def cmd_visium_register(a):
    from .io import imread
    from .visium import register_CODA_segmentation_to_visium_slide

    imC = imread(a.classified)
    imcell = imread(a.cells)
    if imcell.ndim == 3:
        imcell = imcell[..., 0]
    imcell = (imcell > 0) * imC
    merge = None
    if a.merge:
        merge = {}
        for m in a.merge:
            src, _, dst = m.partition(":")
            merge[int(src)] = int(dst) if dst else None
    register_CODA_segmentation_to_visium_slide(
        imread(a.visium_image), imC, imread(a.classified_color), imcell, a.positions,
        ff=a.fiducial_class, nn=a.scale, titles=a.titles or (), cell_class_merge=merge, show=False)


# --------------------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="coda",
        description="CODA: 3D reconstruction of serially sectioned histology.",
        epilog="Typical run on one sample folder:\n"
               "  coda init SAMPLE            create SAMPLE/coda.toml and image_order.txt, then check them\n"
               "  coda register SAMPLE        downsample, tissue masks, registration\n"
               "  coda segment SAMPLE         train the model on your annotations and classify\n"
               "  coda volume SAMPLE          register the classification and build the 3D volume\n"
               "  coda cells-calibrate SAMPLE (optional) tune nuclear detection on a manual count\n"
               "  coda cells SAMPLE           (optional) detect nuclei and build the cell volume\n"
               "  coda gui [SAMPLE]           the same steps, with checks, in a napari window",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    from . import __version__

    p.add_argument("--version", action="version", version=f"coda {__version__}")
    sp = p.add_subparsers(dest="command", metavar="<step>")
    sp.required = True

    common = argparse.ArgumentParser(add_help=False)
    g = common.add_argument_group("logging")
    g.add_argument("-v", "--verbose", action="store_true",
                   help="show DEBUG details on the console (algorithm choices, scores, timings)")
    g.add_argument("-q", "--quiet", action="store_true", help="show only warnings and errors on the console")
    g.add_argument("--log-file", type=path_arg, help=f"log file (default: SAMPLE/{LOG_FILE}; it always records DEBUG details)")
    g.add_argument("--no-log-file", action="store_true", help="don't write a log file")
    g.add_argument("--no-progress-bar", action="store_true",
                   help="print one line per image instead of a progress bar (automatic when the output "
                        "is not a terminal)")
    g.add_argument("--no-color", action="store_true",
                   help="don't colour the console messages (also: set the NO_COLOR environment variable)")
    _add_parser = sp.add_parser

    def add_parser(name, **kw):
        return _add_parser(name, parents=[common], **kw)

    sp.add_parser = add_parser

    def sample_cmd(name, func, help_):
        q = sp.add_parser(name, help=help_, description=help_)
        q.add_argument("sample", type=path_arg, help="sample folder (whole-slide images of one stack)")
        q.add_argument("--config", type=path_arg, help=f"settings file (default: SAMPLE/{CONFIG_FILE})")
        q.set_defaults(func=func)
        return q

    q = sp.add_parser("init", help=f"create SAMPLE/{CONFIG_FILE} and show the section order",
                      description=f"Write a commented {CONFIG_FILE} settings template in the sample folder "
                                  "and create/show image_order.txt.")
    q.add_argument("sample", type=path_arg, help="sample folder")
    q.add_argument("--force", action="store_true", help=f"overwrite an existing {CONFIG_FILE}")
    q.set_defaults(func=cmd_init)

    q = sp.add_parser("order", help="create or show image_order.txt (the section order)")
    q.add_argument("sample", type=path_arg, help="sample folder")
    q.set_defaults(func=cmd_order)

    q = sample_cmd("masks", cmd_masks, "downsample the slides and compute the tissue masks (check them before "
                                       "registering)")
    q.add_argument("--skip-downsample", action="store_true", help="the tif folders already exist")
    q.add_argument("--redo", nargs="+", metavar="SECTION",
                   help="compute the masks of these sections again (e.g. after changing [masks] threshold); the "
                        "previous masks are moved to SAMPLE/registration_backup")

    q = sample_cmd("register", cmd_register, "register the sections (downsampling and tissue masks first, if "
                                             "not done yet)")
    q.add_argument("--skip-downsample", action="store_true", help="the tif folders already exist")
    q.add_argument("--redo", nargs="+", metavar="SECTION",
                   help="register these sections again (name with or without extension), with the sections "
                        "farther from the reference on the same side; the previous results are moved to "
                        "SAMPLE/registration_backup. Fixes: [registration.sections.\"NAME\"] in coda.toml")

    q = sample_cmd("segment", cmd_segment, "train the segmentation model on the annotations and classify the images")
    q.add_argument("--no-train", action="store_true", help="reuse the trained model")
    q.add_argument("--retrain", action="store_true",
                   help="train a new model from the current annotations (the previous model and its "
                        "training tiles are moved to <model>_backup_<date>)")
    q.add_argument("--no-test", action="store_true", help="skip testing on the testing annotations")
    q.add_argument("--no-classify", action="store_true", help="don't classify the images")

    q = sample_cmd("volume", cmd_volume, "register the classified images and build the 3D tissue volume")
    q.add_argument("--crop", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                   help="crop rectangle in the downsampled image (default: [volume] crop, or select it in a window)")
    q.add_argument("--register-only", action="store_true",
                   help="only register the classified images (to choose the crop on them before building)")

    q = sample_cmd("cells-calibrate", cmd_cells_calibrate,
                   "(interactive) build a mosaic, count nuclei by hand and optimise nuclear detection")
    q.add_argument("--counts-from", nargs="+", type=path_arg, metavar="OTHER",
                   help="reuse the nuclei counted on other sample folders: optimise on them (and on the count "
                        "of this sample, if any) without counting again")
    sample_cmd("cells", cmd_cells, "detect nuclei on every image, register them and build the cell volume")
    sample_cmd("export", cmd_export, "gather the final outputs (volumes, registered nuclei) in SAMPLE/results, "
                                     "in files napari opens (done by volume and cells too)")

    q = sp.add_parser("gui", help="open the CODA panel in napari (needs the gui extra)",
                      description="Open napari with the CODA panel, on SAMPLE if given.")
    q.add_argument("sample", type=path_arg, nargs="?", help="sample folder to open")
    q.set_defaults(func=cmd_gui)

    q = sp.add_parser("visium-count", help="Visium: detect nuclei on every H&E tif of a folder")
    q.add_argument("folder", type=path_arg)
    q.add_argument("--min-brightness", type=float, default=70)
    q.add_argument("--size", type=int, default=7)
    q.set_defaults(func=cmd_visium_count)

    q = sp.add_parser("visium-register", help="Visium: register a CODA classification to a Visium slide and "
                                              "count cells / tissue per spot")
    q.add_argument("--visium-image", type=path_arg, required=True, help="Visium high-resolution H&E tif")
    q.add_argument("--classified", type=path_arg, required=True, help="CODA classified image (class labels)")
    q.add_argument("--classified-color", type=path_arg, required=True, help="colourised classified image")
    q.add_argument("--cells", type=path_arg, required=True, help="nuclear mask (from visium-count, cell_coords/<image>.tif)")
    q.add_argument("--positions", type=path_arg, required=True, help="Visium tissue_positions_list.csv")
    q.add_argument("--fiducial-class", type=int, required=True, help="class number of the fiducial markers")
    q.add_argument("--scale", type=float, default=1.0, help="scale between the Visium H&E and the classified image")
    q.add_argument("--titles", nargs="*", help="class names in model order")
    q.add_argument("--merge", nargs="*", metavar="SRC:DST",
                   help="merge cell counts of class SRC into DST (SRC: alone drops SRC)")
    q.set_defaults(func=cmd_visium_register)
    return p


def _log_file_for(args) -> Path | None:
    if args.no_log_file:
        return None
    if args.log_file:
        return Path(args.log_file)
    folder = getattr(args, "sample", None) or getattr(args, "folder", None)
    if folder and Path(folder).is_dir():
        return Path(folder).resolve() / LOG_FILE
    return None


def _log_environment(argv) -> None:
    """Versions and settings that matter when something goes wrong (DEBUG: log file, or -v)."""
    from . import __version__

    log.debug(f"command: coda {' '.join(argv)}")
    log.debug(f"coda {__version__}, Python {platform.python_version()} on {platform.platform()}")
    from importlib.metadata import PackageNotFoundError, version

    versions = []
    for names in (["numpy"], ["scipy"], ["scikit-image"], ["opencv-python-headless", "opencv-python"],
                  ["tifffile"], ["Pillow"], ["torch"], ["torchvision"], ["openslide-python"]):
        for name in names:
            try:
                versions.append(f"{name} {version(name)}")
                break
            except PackageNotFoundError:
                continue
        else:
            versions.append(f"{names[0]} not installed")
    log.debug("packages: " + ", ".join(versions))


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    args = build_parser().parse_args(argv)
    level = logging.DEBUG if args.verbose else logging.WARNING if args.quiet else logging.INFO
    log_file = _log_file_for(args)
    from .log import setup_logging, teardown_logging

    setup_logging(level, log_file, progress_bar=False if args.no_progress_bar else None,
                  color=False if args.no_color else None)
    log.debug("=" * 70)
    _log_environment(argv)
    if log_file:
        log.info(f"log file: {log_file}")
    t0 = time.time()
    try:
        return _run(args, log_file, t0)
    finally:
        teardown_logging()


def _run(args, log_file, t0) -> int:
    from .log import format_duration

    try:
        args.func(args)
    except CodaError as e:
        log.error(str(e))
        return 2
    except Cancelled:
        log.warning("cancelled: images already processed are kept; run the step again to resume")
        return 130
    except KeyboardInterrupt:
        log.warning("interrupted: images already processed are kept; run the same command again to resume")
        return 130
    except Exception as e:
        log.error(f"{args.command} failed: {type(e).__name__}: {e}")
        log.debug("traceback:", exc_info=True)
        if not args.verbose:
            where = f"in {log_file}" if log_file else "by running again with -v"
            log.error(f"the full error details are {where}")
        return 1
    log.info(f"{args.command} finished in {format_duration(time.time() - t0)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
