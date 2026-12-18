"""A CODA sample folder: its ``coda.toml`` settings, the folders derived from them and the state of
each step. Shared by the command line (:mod:`coda.cli`) and the GUI (:mod:`coda.gui`)."""
from __future__ import annotations

from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore

CONFIG_FILE = "coda.toml"
LOG_FILE = "coda.log"

STEPS = ("sections", "masks", "registration", "annotation", "segmentation", "volume", "cells")


class CodaError(Exception):
    """A problem the user can fix (missing file, wrong setting): reported without a traceback."""


CONFIG_TEMPLATE = """\
# CODA settings for this sample. Relative paths are relative to this folder.
# Edit, then run the steps in order:
#   coda register SAMPLE   coda segment SAMPLE   coda volume SAMPLE
#   coda cells-calibrate SAMPLE   coda cells SAMPLE   (optional, nuclei)

[downsample]
resolutions = [1, 2, 10]          # microns per pixel of the tif images to create
folders = ["10x", "5x", "1x"]     # one folder per resolution; the last one is used for registration

[masks]
threshold = 10                    # tissue = colour differs from the background by more than this (0-255);
                                  # higher: less debris and faint tissue in the masks, lower: more

[registration]
ihc = false                       # true if the stack contains IHC sections
reference = 0                     # section used as reference (1 = first line of image_order.txt);
                                  # 0 = middle of the stack
method = "coda"                   # "coda": tile cross-correlation; "simpleitk": CODA's rotation/flip search,
                                  # then SimpleITK rigid refinement + B-spline (pip install SimpleITK)
tile = 251                        # elastic registration: tile size (pixels of the registration images)
buffer = 200                      #                       tile buffer
spacing = 100                     #                       distance between tiles
orientations = [0, 90, 180, 270]  # how the sections can be turned relative to each other on the slides
                                  # (degrees); [0] if all are mounted the same way up: ~3x faster
flip_search = true                # also try each section flipped (mounted upside down); false: faster
sitk_grid = 100                   # simpleitk method: pixels between B-spline control points (smaller: more local)
sitk_iterations = 100             #                   B-spline optimiser iterations
device = ""                       # "" = the GPU if PyTorch sees one (several times faster), "cuda", "cpu"

# Fixes for sections registered wrongly, then:  coda register SAMPLE --redo "<section>"
# [registration.sections."MT12MG4L 12"]
# onto = "MT12MG4L 8"      # register onto this section (between it and the reference) instead of a neighbour
# flip = true              # force (true) or forbid (false) the vertical flip
# rotation = 180           # starting angle in degrees, counter-clockwise, instead of trying a set of angles
# elastic = false          # keep only the global registration (rotation + shift)

[segmentation]
name = "model1"                   # model name: classification goes to <images>/classification_<name>
train_annotations = "annotation"          # ImageScope .xml files for training
test_annotations = "annotation/testing"   # .xml files for testing
images = "10x"                    # tif images matching the .xml files (same names), also classified
umpix = 1                         # microns per pixel of those images (0: the resolution of that folder)
tile_size = 1000                  # tile size seen by the model
ntrain = 15                       # number of large training images to build (5-20)
device = ""                       # "" = GPU if available, or "cuda" / "cpu"
backend = "deeplab"               # segmentation model (others can be installed as plugins)

# One entry per annotation layer, in the order of the layers in ImageScope:
annotation_whitespace = [0, 0, 0, 2]  # 0 remove whitespace, 1 keep only whitespace, 2 keep both
add_whitespace_to = [4, 3]            # [class receiving removed whitespace, class receiving removed tissue]
nesting_order = [4, 1, 2, 3]          # which layer wins where layers overlap, bottom -> top
combine_classes = [1, 2, 3, 4]        # final class of each layer (same number merges layers)

# One entry per final class (class 1 first). Names without spaces.
classes = [
    { name = "epithelium", color = [200, 50, 50] },
    { name = "stroma",     color = [240, 160, 220] },
    { name = "fat",        color = [250, 220, 120] },
    { name = "background", color = [255, 255, 255] },
]

[volume]
downsample = 4                    # xy downsampling of the classified images (4 -> 4 um/pixel at 10x)
crop = []                         # [x, y, w, h] in the downsampled image; [] = select it in a window
section_spacing = 4               # microns between two consecutive sections (3D display only)

[cells]
stain = "HE"                      # "HE" or "IHC"
mosaic_grid = 3                   # calibration mosaic of grid x grid regions
mosaic_half_size = 100            # each region is 2*half_size+1 pixels wide
"""


def write_config_template(folder, force: bool = False) -> Path:
    """Write the commented settings template to ``folder/coda.toml``."""
    out = Path(folder) / CONFIG_FILE
    if out.exists() and not force:
        raise CodaError(f"{out} already exists (use --force to overwrite)")
    out.write_text(CONFIG_TEMPLATE, encoding="utf-8")
    return out


def update_config(path, values: dict) -> None:
    """Change settings in a ``coda.toml`` file, keeping its comments and layout.

    ``values`` is ``{section: {key: value}}``; missing sections and keys are added.
    Requires ``tomlkit`` (installed with the ``gui`` extra).
    """
    import tomlkit

    path = Path(path)
    doc = tomlkit.parse(path.read_text(encoding="utf-8")) if path.exists() else tomlkit.document()
    for section, items in values.items():
        if section not in doc:
            doc[section] = tomlkit.table()
        table = doc[section]
        for key, value in items.items():
            if key == "classes":  # keep one class per line, as in the template
                arr = tomlkit.array()
                arr.multiline(True)
                for c in value:
                    t = tomlkit.inline_table()
                    t.update({"name": str(c["name"]), "color": [int(v) for v in c["color"]]})
                    arr.append(t)
                table[key] = arr
            elif key in table and _same(table[key], value):
                continue  # unchanged: keep the original formatting
            else:
                table[key] = value
    path.write_text(tomlkit.dumps(doc), encoding="utf-8")


def set_registration_fixes(path, name: str, fixes: dict | None) -> None:
    """Write the fixes of one section in ``[registration.sections."<name>"]`` (None or {} removes them)."""
    import tomlkit

    path = Path(path)
    doc = tomlkit.parse(path.read_text(encoding="utf-8")) if path.exists() else tomlkit.document()
    if "registration" not in doc:
        doc["registration"] = tomlkit.table()
    reg = doc["registration"]
    if "sections" not in reg:
        reg["sections"] = tomlkit.table(is_super_table=True)
    sections = reg["sections"]
    if fixes:
        t = tomlkit.table()
        for k, v in fixes.items():
            t[k] = v
        t.add(tomlkit.nl())
        sections[name] = t
    elif name in sections:
        del sections[name]
    if not sections:
        del reg["sections"]
    path.write_text(tomlkit.dumps(doc), encoding="utf-8")


def _same(item, value) -> bool:
    try:
        return item.unwrap() == value
    except AttributeError:
        return item == value


class Sample:
    """A sample folder and its ``coda.toml`` settings, with the derived folder names."""

    def __init__(self, folder, config=None):
        self.path = Path(folder).resolve()
        if not self.path.is_dir():
            raise CodaError(f"{self.path} is not a folder")
        cfg_file = Path(config) if config else self.path / CONFIG_FILE
        if not cfg_file.is_file():
            raise CodaError(f"no settings file {cfg_file}; create it with:  coda init \"{self.path}\"")
        self.config_file = cfg_file
        self.reload()

    def reload(self) -> None:
        """Read ``coda.toml`` again (after it was edited)."""
        with open(self.config_file, "rb") as f:
            self.cfg = tomllib.load(f)

    def update(self, values: dict) -> None:
        """Save ``{section: {key: value}}`` to ``coda.toml`` and reload it."""
        update_config(self.config_file, values)
        self.reload()

    def section(self, name: str) -> dict:
        return self.cfg.get(name, {})

    def sub(self, rel) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else self.path / p

    # derived folders
    @property
    def resolutions(self) -> list[float]:
        return list(self.section("downsample").get("resolutions", [1, 2, 10]))

    @property
    def folders(self) -> list[str]:
        return list(self.section("downsample").get("folders", ["10x", "5x", "1x"]))

    def folder_for(self, um_per_px: float) -> Path | None:
        """The downsampled-tif folder at this resolution, if it is one of ``resolutions``."""
        for r, f in zip(self.resolutions, self.folders):
            if abs(float(r) - float(um_per_px)) < 1e-9:
                return self.path / f
        return None

    @property
    def reg_images(self) -> Path:
        return self.path / self.folders[-1]

    @property
    def mask_threshold(self) -> float:
        return float(self.section("masks").get("threshold", 10))

    @property
    def registration_fixes(self) -> dict[str, dict]:
        """Per-section fixes of the registration: ``{section name: {onto, flip, rotation, elastic}}``."""
        return {str(k): dict(v) for k, v in self.section("registration").get("sections", {}).items()}

    def set_registration_fixes(self, name: str, fixes: dict | None) -> None:
        set_registration_fixes(self.config_file, name, fixes)
        self.reload()

    def registered_dirs(self) -> list[Path]:
        """Folders of registered images/coordinates made from the registration (``registeredE`` ...)."""
        dirs = [self.path / f / "registeredE" for f in self.folders]
        dirs += [self.classified / "registeredE",
                 self.images / "Hchannel" / "cell_coords" / "cell_coordinates_registered"]
        return list(dict.fromkeys(dirs))

    @property
    def registered(self) -> Path:
        return self.reg_images / "registered" / "elastic registration"

    @property
    def warps(self) -> Path:
        return self.registered / "save_warps"

    @property
    def images(self) -> Path:
        return self.sub(self.section("segmentation").get("images", self.folders[0]))

    @property
    def umpix(self) -> float:
        """Microns per pixel of the segmentation images: the setting, or (when missing or 0) the
        resolution of the images folder."""
        value = float(self.section("segmentation").get("umpix", 0) or 0)
        if value > 0:
            return value
        images = str(self.section("segmentation").get("images", self.folders[0]))
        by_folder = {str(f): float(r) for f, r in zip(self.folders, self.resolutions)}
        return by_folder.get(images, float(self.resolutions[0]))

    @property
    def scale(self) -> float:
        """Resolution ratio between the segmentation images and the registration images."""
        return self.resolutions[-1] / self.umpix

    @property
    def model_name(self) -> str:
        return str(self.section("segmentation").get("name", "model1"))

    @property
    def classified(self) -> Path:
        return self.images / f"classification_{self.model_name}"

    @property
    def model_folder(self) -> Path:
        return self.sub(self.section("segmentation").get("train_annotations", "annotation")) / self.model_name

    @property
    def volume(self) -> Path:
        return self.path / "volume"

    @property
    def mosaic_folder(self) -> Path:
        return self.images / "cell_detection_validation"

    @property
    def classes(self) -> list[dict]:
        return list(self.section("segmentation").get("classes", []))

    @property
    def nwhite(self) -> int:
        """Number (1-based) of the whitespace class, as SegmentationConfig computes it."""
        s = self.section("segmentation")
        try:
            return int(s["combine_classes"][int(s["add_whitespace_to"][0]) - 1])
        except (KeyError, IndexError, ValueError):
            return len(self.classes)

    def segmentation_config(self):
        import numpy as np

        from .segmentation import SegmentationConfig

        s = self.section("segmentation")
        try:
            classes = s["classes"]
            cfg = SegmentationConfig(
                pth=self.sub(s.get("train_annotations", "annotation")),
                pthtest=self.sub(s.get("test_annotations", "annotation/testing")),
                pthim=self.images, pthtestim=self.images, pthclassify=self.images,
                umpix=self.umpix, nm=s.get("name", "model1"),
                sxy=int(s.get("tile_size", 1000)), ntrain=int(s.get("ntrain", 15)),
                annotation_whitespace=s["annotation_whitespace"], add_whitespace_to=s["add_whitespace_to"],
                nesting_order=s["nesting_order"], combine_classes=s["combine_classes"],
                classNames=[c["name"] for c in classes],
                cmap=np.array([c["color"] for c in classes]),
                device=s.get("device") or None,
                backend=str(s.get("backend", "deeplab")),
            )
        except KeyError as e:
            raise CodaError(f"[segmentation] setting {e} missing in {self.config_file}")
        return cfg

    # state of the steps
    def sections(self) -> list[Path]:
        """The whole-slide images (or tifs) of the stack, in section order (excluded ones left out)."""
        from .io import list_images

        for ext in ("ndpi", "svs", "scn", "tif", "jpg"):
            files = list_images(self.path, (ext,))
            if files:
                return files
        return list_images(self.reg_images, ("tif", "jpg"))

    def annotation_folders(self) -> dict[str, Path]:
        """{"training": folder, "testing": folder} of the annotations."""
        s = self.section("segmentation")
        return {"training": self.sub(s.get("train_annotations", "annotation")),
                "testing": self.sub(s.get("test_annotations", "annotation/testing"))}

    def annotation_status(self) -> str:
        """done: training and testing annotations; partial: training only; todo: none."""
        from .segmentation.annotations import annotation_sources

        f = self.annotation_folders()
        if not annotation_sources(f["training"]):
            return "todo"
        return "done" if annotation_sources(f["testing"]) else "partial"

    def status(self) -> dict[str, str]:
        """``{step: "done" | "partial" | "todo"}`` from the files the steps have written."""
        from .io import ORDER_FILE

        n = len(self.sections())

        def count(folder: Path, pattern: str) -> int:
            return len(list(folder.glob(pattern))) if folder.is_dir() else 0

        def state(k: int) -> str:
            return "todo" if k == 0 else "done" if k >= n else "partial"

        out = {"sections": "done" if (self.path / ORDER_FILE).exists() else "todo"}
        out["masks"] = state(count(self.reg_images / "TA", "*.tif"))
        out["registration"] = state(count(self.warps / "D", "*.mat"))  # one per section, reference included
        out["annotation"] = self.annotation_status()
        out["segmentation"] = state(count(self.classified, "*.tif"))
        out["volume"] = "done" if (self.volume / "volume.npz").exists() else (
            "partial" if count(self.classified / "registeredE", "*.tif") else "todo")
        out["cells"] = "done" if (self.volume / "volcell.npz").exists() else (
            "partial" if (self.mosaic_folder / "automatic detection" / "optimized_params.mat").exists() else "todo")
        return out
