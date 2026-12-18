# CODA (Python)

Python port of **CODA**, the pipeline for building 3D tissue and cellular maps from serial
histological sections (Kiemen et al., *Nature Methods* 2022,
https://www.nature.com/articles/s41592-022-01650-9). It converts the MATLAB code in
`../update 12-13-2023` and `../CODA Visium integration scripts 05-07-2024`.
Original repo: https://github.com/ashleylk/CODA
Protocol and sample data: https://labs.pathology.jhu.edu/kiemen/coda-3d/

## Install

```bash
cd coda_python
pip install -e .                 # numpy, scipy, scikit-image, opencv, tifffile, imagecodecs, Pillow, matplotlib, pandas, rich
pip install -e ".[deeplearning]" # + torch / torchvision for model training and classification
pip install -e ".[gui]"          # + napari, for the GUI (coda gui)
pip install -e ".[apoc]"         # optional: APOC pixel classifier, to help annotating in the GUI
pip install openslide-python openslide-bin   # optional: reads only the visible part of a slide in the GUI
python -m pytest tests           # a few minutes; add -m "not slow" to skip the end-to-end registration test
```

## GUI (napari)

```bash
coda gui "C:\path\to\Data\SampleA"
```

This opens [napari](https://napari.org), an image viewer made for microscopy, with a CODA panel on the
right. In napari you can also open the panel from *Plugins → CODA pipeline*. The panel runs the same
steps as the command line, with the same `coda.toml` and output folders, so you can start a sample in
the GUI and finish it in the terminal, or the other way round. On a folder with no settings yet,
*Create settings* does what `coda init` does.

One tab per step; the tab titles show its status (✔ done, ◐ partly done, ○ to do):

| Tab | What you do there |
|---|---|
| Sections | Drag the thumbnails to reorder the sections; untick a damaged one to leave it out of every step. *Save order* writes `image_order.txt`. |
| Tissue masks | Downsampling settings and the mask threshold, *Make images and masks*. Then the table of masks: tissue % of each section and of its neighbours, the suspicious ones in orange; *Show sections and masks*. Select sections to *Recompute selected* (with the threshold set above), or *Edit mask* to paint it with the napari brush and eraser, then *Save mask* (the old one goes to `registration_backup`). |
| Registration | Settings and *Run registration* (with the masks of the previous tab). Then check the 1x sections, the tissue masks over them, the registered stack, and *Displacement*: arrows on the 1x sections showing where the registration moves each part of the tissue (colour = distance in pixels), with layers for the elastic part only (drawn 5× longer) and for the centres of the tiles used by the elastic registration. Sections flipped by the registration are listed in the log. The table lists each section's overlap score, with low scores in red; click a row to go to that section. Under *Fix and redo*, set fixes for the selected section (register onto, flip, start rotation, elastic on/off; see step 2 of the tutorial), then select the bad sections and *Redo selected sections*. A wrong mask is corrected in the Tissue masks tab. |
| Annotation | 1. the table of classes (double-click a colour to change it) and the annotation layers; 2. *Import files…*: ImageScope `.xml` files or label images made elsewhere, for training or testing; 3. *Annotate in napari*: open a section (its saved annotations, or its `.xml`, are loaded), paint each tissue type, save; add a Labels layer made by a plugin (APOC, micro-sam) to the annotations. Below, the annotated sections of each set and the annotated pixels per class. |
| Segmentation | *Ready?*: annotations, images, trained model and classified sections, and *Check PyTorch and GPU*. Model settings. *Train and test* first, then check the confusion matrix and a few sections, then *Classify all sections*; *New training…* trains a new model after the annotations changed. Then the training curve, the confusion matrix, and any section classified over its H&E. *Correct*: *Edit classification* opens the chosen section at full resolution, paint it with the napari brush or bucket in the *Paint class*, then *Save classification* (the old one goes to `segmentation_backup`); then redo the Volume tab, which registers only the corrected sections again. |
| Volume | 1. register the classification, 2. draw the region to keep as a rectangle on the first, middle and last sections, 3. build. Then the tissue volume in 3D, with the class colours and the real section spacing; *3D view*: stretch the height (display only), lower the opacity to see inside, and choose the classes shown. |
| Cells | 1. click one region on each of a few sections picked at random, 2. build the mosaic, 3. click every nucleus of the mosaic and save, 4. optimise the detection and see it against your count (green found, red extra, yellow missed), 5. detect the nuclei of every section. Then the cell volume in 3D (once the tissue volume is built). Counts of other samples can be imported instead of (or as well as) counting. |

* Long steps (registration, segmentation, volume, nuclear detection) run as a separate `coda`
  process, so napari stays responsive and survives whatever happens in the step. The progress bar,
  the time left and the log are shown under the tabs, with the warnings and errors collected in a list
  (click one to find it in the log).
* *Cancel* stops the step after the current image, and the images already processed are kept: run the
  step again to resume. *Force stop* kills it at once, but the image being written can be left
  incomplete, so delete it before resuming.
* *Show details (DEBUG)* passes `-v` to the next steps. Everything is also written to `coda.log`, as
  with the command line.
* *Save settings* in a tab writes those settings to `coda.toml` and keeps its comments. *Edit
  coda.toml* opens the file in your text editor; *Reload* reads it again.
* The GUI needs a screen and OpenGL. Over remote desktop, or on a machine without a proper GPU, the
  3D view can be slow or unavailable, but the 2D checks work.

## Tutorial: running the pipeline from the command line

`pip install -e .` installs a `coda` command; `python -m coda` does the same. Every step takes the
sample folder and reads its settings from `SAMPLE\coda.toml`:

```text
coda init     SAMPLE           create SAMPLE\coda.toml and SAMPLE\image_order.txt
coda masks    SAMPLE           downsample, tissue masks (check them before registering)
coda register SAMPLE           registration (makes the images and masks first if missing)
coda segment  SAMPLE           train the model on your annotations, test it, classify every section
coda volume   SAMPLE           register the classification and build the 3D tissue volume
coda cells-calibrate SAMPLE    (optional, interactive) tune nuclear detection on a manual count
coda cells    SAMPLE           (optional) detect nuclei, register them, build the cell volume
coda export   SAMPLE           gather the final outputs in SAMPLE
esults (also done by volume and cells)
coda gui      SAMPLE           the same steps with their checks in napari (see "GUI" above)
```

**Final outputs.** `coda volume` and `coda cells` gather the results in `SAMPLE
esults`:
`tissue_volume.npy` (class per voxel, z, y, x), `cell_volume.npy` (nuclei per voxel),
`cell_coordinates_registered.mat` (every registered nucleus of every section, in voxel coordinates
of the volumes and in pixels) and `cell_coordinates_registered.csv` (the same nuclei as napari
points), with a `README.txt` giving the voxel size and the classes. Drag them onto napari to open
them: the points overlay the volumes.

Run `coda --help` or `coda <step> --help` for the options. Steps are resumable: images already
processed are skipped, so an interrupted step (Ctrl+C, crash) can just be run again.
Quote paths that contain spaces: `coda register "C:\Data\Sample A"`.

### Logging: following a run and debugging

Every step reports its progress on the console and in a log file, `SAMPLE\coda.log`. In a terminal,
the loops over images show a progress bar (drawn with [rich](https://github.com/Textualize/rich)).
In a Jupyter notebook it is shown as a notebook widget. Messages that need attention are printed
above it:

```text
14:02:27 WARNING  low tissue overlap after global registration (0.71): check MT12MG4L 17 in ...\registered
registering ━━━━━━━━━━╸━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 12/44  25% 0:01:42 ~4m10s left MT12MG4L 16 onto MT12MG4L 15  (last: overlap 0.96)
```

The log file always gets one line per image. So does the console instead of the bar when the
output is redirected to a file or with `--no-progress-bar`, and above the bar with `-v`:

```text
14:02:11 INFO    registering 12/44: MT12MG4L 16 onto MT12MG4L 15
14:02:19 INFO      done in 8s, overlap 0.96 (elapsed 1m42s, about 4m10s left)
```

| Level | What it tells you | Shown on the console |
|---|---|---|
| `ERROR` | the step stopped; the message says why (missing file, wrong setting, ...) | always |
| `WARNING` | the run continued, but a result should be checked: low registration overlap, tissue mask almost empty, skipped image, class without annotations, low test accuracy, training on the CPU, ... | always (even with `-q`) |
| `INFO` | progress: current step, image *k/n*, duration and estimated time left, results and where they were written | by default |
| `DEBUG` | details for debugging: registration scores and chosen reference, displacement sizes, timings of sub-steps, class weights, package versions, ... | with `-v` |

* `-v` / `--verbose` shows the DEBUG details on the console. `-q` / `--quiet` shows only warnings
  and errors, with no progress bar. `--no-progress-bar` prints the per-image lines instead of the
  bar.
* In a terminal, messages are coloured by level: errors in bold red, warnings in yellow, the INFO
  level name in green, DEBUG lines in grey. Numbers and paths in messages are highlighted. The log
  file and redirected output stay plain text. `--no-color`, or setting the `NO_COLOR` environment
  variable, turns colours off. The colours are set in `LEVEL_STYLES` in `coda/log.py`.
* The log file always records everything down to DEBUG, with the module name. New runs are added at
  the end, separated by a line of `=`. `--log-file PATH` writes it elsewhere, and `--no-log-file`
  turns it off.
* Unexpected errors: the console shows a one-line message, and the full traceback goes to the log
  file. With `-v`, the console also shows it as a coloured traceback with the code around each line.
  Attach `coda.log` when reporting a problem.
* Exit codes: `0` success, `1` unexpected error, `2` problem to fix (settings, missing files),
  `130` interrupted.
* From Python, call `coda.setup_logging("INFO", log_file="coda.log")` once (as the scripts in
  `examples/` do). Without it, only warnings and errors are shown.

### 0. Prepare the data

* **One folder per sample.** CODA treats every slide in a folder as one stack of serial sections.
  ```text
  Data\
  ├── SampleA\   SampleA 1.ndpi, SampleA 3.ndpi, SampleA 4.ndpi, ...
  └── SampleB\   SampleB 1.ndpi, ...
  ```
* Names don't need zero-padding. The section order is taken from `image_order.txt` (step 1).
* Disk and memory: the 10x tifs are the largest outputs, up to about 1 GB per 40x slide before
  compression (zlib-compressed on disk). Each slide's full-resolution level is loaded in RAM while
  it is downsampled, about 20 GB for a 40x `.ndpi`.

### 1. Settings and section order

```bash
coda init "C:\path\to\Data\SampleA"
```

This writes two files in the sample folder. Check both before going on:

* `image_order.txt` is the section order, one file per line with the first line as the first
  section, initially in file-explorer order. Reorder the lines if needed. Every step, and every
  derived folder (`10x\`, `1x\registered\`, ...), follows this file. `coda order SAMPLE` prints it again.
  To leave a section out of every step (e.g. a damaged one), put `!` in front of its line:
  `!SampleA 17.ndpi`.
* `coda.toml` holds the settings of every step. Each one is commented in the file. The defaults work for
  registration. The `[segmentation]` part has to be adapted to your annotations (step 3).

### 2. Downsample, tissue masks, registration

```bash
coda masks "C:\path\to\Data\SampleA"
```

This creates `10x\`, `5x\` and `1x\` (1, 2 and 10 µm/pixel), then the tissue masks of the `1x\`
images in `1x\TA\`. **Check them before registering** (Tissue masks tab of the GUI, or the files):
the registration aligns these masks, its overlap score is their overlap, and it picks the angle and
flip that match them best. White should cover the tissue only. A mask more than twice as large or
small as those of the sections around it is reported as a warning. To correct masks:

* If they hold faint debris or miss faint tissue, change `[masks] threshold` (default 10: how much a
  pixel's colour must differ from the background to be tissue; higher = less) and compute them again:
  `coda masks SAMPLE --skip-downsample --redo "SampleA 12" "SampleA 30"`.
* Otherwise correct a mask by hand: in the GUI, *Edit mask*, paint the tissue with label 1 and erase
  the rest, *Save mask*. Any image editor works too (1 for tissue, 0 elsewhere, same size as the 1x
  image).

Then register:

```bash
coda register "C:\path\to\Data\SampleA"
```

* **Check the registration** by scrolling through `1x\registered\elastic registration\`, which holds
  one image per section. Consecutive images should overlap smoothly.

Set `ihc = true` in `[registration]` for IHC stacks.

**Registration method.** `[registration] method` (also in the Registration tab) chooses between:

* `"coda"` (default): CODA's registration, identical to the MATLAB code. A search over rotations,
  flips and shifts (global registration), then the elastic part: cross-correlation of tiles
  (`tile`, `buffer`, `spacing`), interpolated into a displacement field.
* `"simpleitk"` (`pip install SimpleITK`): the same global search, then
  [SimpleITK](https://simpleitk.org) refines the rotation and shift and adds a smooth B-spline
  deformation (control points every `sitk_grid` pixels, `sitk_iterations` iterations), both by
  maximising the mutual information of the two sections. The deformation is smooth, with no tile
  borders. It also copes with sections of different brightness or staining. It takes about 20 s more per section at 1x.
  A result that lowers the tissue overlap of a section is not kept: that section keeps the global
  registration only, with a warning in the log.

Both methods write the same files, so the next steps are unchanged. To compare them on a sample, register it with each
method into a copy of the `1x` folder.

**Faster registration.** With a CUDA build of PyTorch (`pip install -e ".[deeplearning]"`, the GPU
build from pytorch.org), the global registration runs on the GPU, about 3 times faster than on
the CPU with identical results. `[registration] device` chooses: `""` (default) the GPU if PyTorch
sees one, `"cuda"`, or `"cpu"`. The log says `registration on the GPU: ...` when it is used.

For each section, the registration tries about 30 starting angles around
0, 90, 180 and 270°, with and without a vertical flip. If your sections are all mounted the same way
up, set in `[registration]`:

```toml
orientations = [0]      # or [0, 180] if some are upside down; default [0, 90, 180, 270]
flip_search = false     # never try the flipped section (a section's fix can still force it)
```

`orientations = [0]` tries 9 angles instead of 28, so the global step is about 3 times faster.
Turning off the flip search saves another factor of up to 2 on sections with low overlap. To register again after changing
`image_order.txt` or the settings, delete `1x\registered\` and run
`coda register SAMPLE --skip-downsample`.

**Fixing badly registered sections.** Rerunning a section unchanged gives the same result, so first
tell CODA what to do differently. Add a table per section to `coda.toml`, after `[registration]`
(names as in `image_order.txt`, with or without the extension):

```toml
[registration.sections."SampleA 12"]
onto = "SampleA 8"   # register onto this section instead of its neighbour (e.g. to skip a damaged one)
flip = true          # force (true) or forbid (false) the vertical flip
rotation = 180       # starting angle in degrees, counter-clockwise, instead of trying a set of angles
elastic = false      # keep only the rotation and shift, if the elastic step distorts the tissue
```

Any of these fixes can be left out. Then register those sections again:

```bash
coda register "C:\path\to\Data\SampleA" --redo "SampleA 12" "SampleA 30"
```

* Sections are registered from the reference section outwards, each onto a neighbour closer to the
  reference. So `--redo` also redoes every section farther from the reference on the same side
  (they were aligned onto the bad one). It prints the list first.
* `onto` must be a section between this one and the reference (included). The reference section
  itself is never moved, so it can't be redone or fixed. To change it, set `reference` and register
  everything again.
* The previous results of these sections are moved to `SAMPLE\registration_backup\<date-time>\`,
  not deleted. This includes their images already registered by `coda volume` and `coda cells`.
  Run those steps again afterwards: they redo only the sections that were moved.
* Use *Displacement* in the GUI to choose the fix. If all the arrows of a section are wrong together
  (rotated, flipped, shifted), the global step failed: use `onto`, `rotation` or `flip`. If they are
  wrong in one area only, the elastic step failed: use `elastic = false`.
* **A bad tissue mask** (`1x\TA\<section>.tif`) is another common cause. Correct it as above
  (another threshold, or by hand in the Tissue masks tab), then redo the section. A new mask for the
  reference section means registering the whole stack again.

### 3. Train the tissue segmentation model

1. Describe your annotation layers and classes in the `[segmentation]` part of `coda.toml` (or in
   the Annotation tab of the GUI). The four per-layer lists have one entry per annotation layer, and `classes` has one
   name and colour per final class.
2. Pick about 5–10 sections spread through the stack, and annotate them in one of these ways (they
   can be mixed, section by section):
   * **In napari** (`coda gui SAMPLE`, Annotation tab, *Annotate in napari*): choose the section,
     the set (training or testing) and the resolution to paint on, then *Open for annotation*. Paint
     each tissue type with its label value (the legend gives the layer of each value), erase with 0,
     and *Save annotations*. They are saved as `annotation\labels\<section>.tif` (or
     `annotation\testing\labels\`). The default resolution, about 2 µm/px (`5x`), is fine for
     tissue types and much lighter than `10x`. Annotations are resized to the segmentation images
     when loaded. An existing ImageScope `.xml` opens as labels, so you can correct it in napari.
   * **In [Aperio ImageScope](https://www.leicabiosystems.com/digital-pathology/manage/aperio-imagescope/)**:
     open the `10x\*.tif` and draw one annotation layer per tissue type. Save each annotation as an
     `.xml` with the same name as its image (`SampleA 12.xml` for `SampleA 12.tif`), in
     `SampleA\annotation\` (training) or `SampleA\annotation\testing\` (testing).
   * **From another tool** (QuPath, ...): a label image with value *k* for annotation layer *k* and
     0 elsewhere, any size proportional to the image, saved as `annotation\labels\<section>.tif`.

   In the GUI, *Import files…* (Annotation tab) copies `.xml` files and label images (.tif, .png)
   to the right folder, after checking their names and values.

   Put one or two sections in the testing set. When a section has both a `.xml` and a label image,
   the label image is used. You do not need to annotate whole sections: outline representative
   regions of every tissue type.
3. Run:
   ```bash
   coda segment "C:\path\to\Data\SampleA"
   ```
   This needs PyTorch (`pip install -e ".[deeplearning]"`), and a GPU is strongly recommended. Results:
   * `annotation\model1\net.pt`: the trained model.
   * `10x\classification_model1\confusion_matrix.png`: precision and recall per class on the
     testing annotations.
   * `10x\classification_model1\`: every section classified. Check a few against the H&E.

   Use `--no-train` to reuse the trained model, and `--no-test` or `--no-classify` to skip those parts.
   A good order is `--no-classify` first (train and test), then check the confusion matrix and a few
   testing sections, then `--no-train --no-test` to classify every section. Testing classifies only
   the testing sections.

   The model is trained once: later runs reuse `net.pt` and its training tiles. After adding or
   changing annotations, use `--retrain` (*New training…* in the GUI). It moves the old model and
   its tiles to `annotation\model1_backup_<date>`, and sections classified with the old model are
   classified again. The log shows the current step (`== segmentation step 3/5: training the
   model`), and during training the epoch, iteration, loss, speed and time left (about 10 lines per
   epoch, plus each validation). During classification it shows each section, and the progress
   inside large sections every 30 s.

**Helper plugins for annotating.** The *Annotate in napari* box lists the panels of these napari
plugins when they are installed, and *Add* puts any Labels layer into the annotations of the open
section:

* [APOC](https://github.com/haesleinhuepf/napari-accelerated-pixel-and-object-classification)
  (`pip install -e ".[apoc]"`, needs an OpenCL driver): draw a few strokes per tissue type in a
  Labels layer, train its random-forest pixel classifier on the H&E, then add its result with *keep
  its values* (use the annotation layer numbers as its class values). Check and correct the result
  before saving: it becomes training data.
* [micro-sam](https://github.com/computational-cell-analytics/micro-sam) (install with conda, see
  its documentation): click on a structure to get its outline, then add the objects *as layer k*.

**Other segmentation models.** `[segmentation] backend` chooses the model; `deeplab` (DeepLabV3,
as in the MATLAB code) is the only one included. Another one (for example a pixel classifier
trained on the same tiles) can be added by a package without changing CODA: see
`coda/segmentation/backends.py` for what it must provide, and register it under the
`coda.segmentation_backends` entry point. Testing, volumes and cells work with any backend.

### 4. Build the 3D tissue volume

```bash
coda volume "C:\path\to\Data\SampleA"
```

This registers the classified images and stacks them. A window opens to select the region to keep;
close it when you're done. To run without a display, pass `--crop X Y W H` or set `crop` in `[volume]`.
The result is `volume\volume.npz`, a label volume at 4 µm/pixel in xy (`downsample` in `[volume]`)
with one z-plane per section in `image_order.txt` order, plus a z-projection jpg. Load it in Python
with `np.load(r"...\volume\volume.npz")["vol"]`.

> The z axis is the section *rank*. If some sections are missing from the stack (e.g. used for other
> stains), the planes are not evenly spaced in real distance.

### 5. Cells (optional)

```bash
coda cells-calibrate "C:\path\to\Data\SampleA"   # click one region per image, then count nuclei by hand
coda cells "C:\path\to\Data\SampleA"             # all sections; cell volume if step 4 was run
```

`cells-calibrate` builds a mosaic of regions you pick and opens it for a manual count: left-click each
nucleus, `u` to undo, `n` for the next image, `q` to save and quit. It then optimises the detection
parameters on your count. `cells` deconvolves every 10x image, detects the nuclei, registers their
coordinates (`10x\Hchannel\cell_coords\cell_coordinates_registered\`) and writes `volume\volcell.npz`.

**Reusing counts made on other samples.** The nuclei counted on one sample can calibrate the next
ones (same stain and scanner), so you don't have to count again:

```bash
coda cells-calibrate "C:\path\to\Data\SampleB" --counts-from "C:\path\to\Data\SampleA"
```

The counts are copied to `10x\cell_detection_validation\imported counts\<sample>\` and the detection is
optimised on all of them together (plus SampleB's own count, if it has one); the log gives the share of
nuclei found on each sample, to spot one that doesn't fit. In the GUI (Cells tab): *Import the counts of
another sample…*, then *4. Optimise the detection*. To check a new sample quickly, build its mosaic
(buttons 1-2) and click *Start the count from the automatic detection*: the detected nuclei are
pre-placed and you only delete the wrong ones and add the missed ones, then optimise again.

### Visium

```bash
coda visium-count FOLDER
coda visium-register --visium-image V.tif --classified C.tif --classified-color Ccolor.tif ^
    --cells FOLDER\cell_coords\C.tif --positions tissue_positions_list.csv --fiducial-class 8 --titles a b c
```
(`^` continues a line in cmd. Use `` ` `` in PowerShell and `\` in macOS/Linux shells.)

## Python API (same order as the MATLAB README)

The command-line steps call these functions, which can also be used directly from Python:

```python
from coda.downsample import create_downsampled_tif_images
from coda.registration import calculate_tissue_ws, calculate_image_registration, apply_image_registration, register_cell_coordinates
from coda.segmentation import SegmentationConfig, train_image_segmentation
from coda.cells import make_cell_detection_mosaic, manual_cell_count, get_nuclear_detection_parameters, deconvolve_histological_images, cell_detection
from coda.volume import build_tissue_volume, build_cell_volume
```

1. `create_downsampled_tif_images(pth, [1, 2, 10], ["10x", "5x", "1x"])`
2. `calculate_tissue_ws(pth_1x)` then `calculate_image_registration(pth_1x)`
3. `train_image_segmentation(SegmentationConfig(...))` (see `examples/run_segmentation.py`),
   `apply_image_registration(pth_classified, pth_save_warps, scale)`, `build_tissue_volume(...)`
4. `make_cell_detection_mosaic`, `manual_cell_count`, `get_nuclear_detection_parameters`,
   `deconvolve_histological_images`, `cell_detection`, `register_cell_coordinates`, `build_cell_volume`

Visium: `coda.visium.HE_cell_count_visium` and `coda.visium.register_CODA_segmentation_to_visium_slide`.

Complete scripts with the original argument values are in `examples/`.

## MATLAB -> Python map

| MATLAB file | Python |
|---|---|
| `create_downsampled_tif_images.m`, `get_mpp_of_image.m` | `coda.downsample` |
| `calculate_tissue_ws.m`, `find_tissue_area.m`, `get_ims.m` | `coda.registration.tissue` |
| `pad_im_both2.m`, `preprocessing.m` | `coda.registration.preprocess` |
| `bpassW.m`, `xcorrf2.m`, `mskcircle2_rect.m`, `gcnt.m`, `calculate_transform.m`, `getImLocalWindowInd_rf.m` | `coda.registration.piv` (window indexing became plain slicing) |
| `reg_ims_com.m`, `group_of_reg.m`, `calculate_global_reg.m` (+`_IHC`), `register_global_im.m` | `coda.registration.global_reg` |
| `reg_ims_ELS.m`, `calculate_elastic_registration.m`, `make_final_grids.m`, `invert_D.m` | `coda.registration.elastic` |
| `calculate_image_registration.m`, `apply_image_registration.m` | `coda.registration.pipeline` |
| `register_cell_coordinates.m` | `coda.registration.coordinates` |
| `xml2struct2.m`, `load_xml_file.m`, `load_xml_loop.m`, `calculate_tissue_space.m`, `fill_annotations_file.m`, `save_annotation_bounding_boxes.m` | `coda.segmentation.annotations` |
| `random_augmentation.m`, `combine_tiles_density_shuffle.m`, `build_model_tiles.m` | `coda.segmentation.tiles` |
| `train_deeplab.m`, `deeplab_classification.m` | `coda.segmentation.model` (PyTorch, torchvision DeepLabV3-ResNet50) |
| `test_model_performance.m`, `make_confusion_matrix.m`, `make_cmap_legend.m`, `make_check_annotation_classified_image.m` | `coda.segmentation.evaluation` |
| `train_image_segmentation.m`, `train_image_segmentation_lung.m` | `coda.segmentation.pipeline` (`SegmentationConfig` + `train_image_segmentation`) |
| `colordeconv_log10.m`, `deconvolve_histological_images.m`, `im2mat.p` | `coda.cells.deconvolution` |
| `pkfndW.p`, `cell_detection.m` | `coda.cells.detection` |
| `make_cell_detection_mosaic.m`, `manual_cell_count.m`, `cell_cell_dist.m`, `calculate_optimal_vals.m`, `get_nuclear_detection_parameters.m` | `coda.cells.validation` |
| `build_tissue_volume.m`, `combine_z_projections.m` | `coda.volume.tissue_volume` |
| `build_cell_volume.m` | `coda.volume.cell_volume` |
| `HE_cell_count_visium.m` | `coda.visium.cell_count` |
| `register_CODA_segmentation_to_visium_slide.m` | `coda.visium.register` |

Function names, arguments and output folder names (`registered/`, `elastic registration/save_warps/D/`,
`registeredE/`, `classification_<nm>/`, `cell_coords/`, `cell_coordinates_registered/`, ...) are kept so
the Kiemen-lab protocol can be followed directly.

## Conventions and differences from MATLAB

* **Section order** is written to `image_order.txt` (one file name per line) the first time
  `create_downsampled_tif_images`, `calculate_tissue_ws` or `calculate_image_registration` runs on a
  folder, and printed. Edit the lines to change the order; every step then follows the file, also in
  derived folders (`10x/`, `1x/registered/`, ...), since files are matched by name without extension.
  The initial order is the one your file explorer shows when sorting by name: numbers are compared by
  value (`sample 2` before `sample 11`), so names don't need zero-padding. MATLAB's `dir` sorted
  alphabetically (`sample 11` before `sample 2`).
* **Coordinates are 0-based** (x = column, y = row). Class labels in label images stay 1-based
  (0 = unlabelled), as in MATLAB.
* **Transforms.** MATLAB's `affine2d` object is stored as its 3x3 matrix `T` (row-vector convention,
  `[x y 1] @ T`) and applied about the centre point `cent`, reproducing `imwarp(im, imref2d shifted
  by -cent, tform, 'OutputView', same)`. Displacement fields `D` keep MATLAB's *pull* convention.
* **Data files.** Registration data, cell coordinates and detection parameters are `.mat` files
  written with `scipy.io` (plain arrays, readable from MATLAB). Volumes are `volume.npz` /
  `volcell.npz` (no 4 GB limit) and annotation caches are `annotations.npz` instead of
  `annotations.mat`. `.mat` files produced by the MATLAB version are not interchangeable because they
  contain `affine2d`/`dir` objects and 1-based coordinates.
* **Deep learning.** `deeplabv3plusLayers(resnet50)` + `pixelClassificationLayer` with class weights
  became torchvision's `deeplabv3_resnet50` (ImageNet-pretrained backbone) with weighted
  cross-entropy. Training options (Adam, lr 5e-4, 8 epochs, mini-batch 4, LR x0.75 per epoch,
  validation every 128 iterations, patience 6) are reproduced. The model is saved as `net.pt`.
* **Compiled MATLAB files.** `pkfndW.p` (nuclear peak finder) is re-implemented from the published
  Crocker-Grier/Dufresne `pkfnd` algorithm; `im2mat.p` was a reshape. Results may differ slightly
  from the compiled originals.
* **Radon transform.** The MATLAB `radon` call is replaced by an OpenCV implementation matching the
  skimage/MATLAB angle convention; it is only used to estimate rotation offsets.
* **Interactive steps** (`manual_cell_count`, crop selection in `build_tissue_volume` and
  `apply_image_registration(cropim=True)`, ROI clicks in `make_cell_detection_mosaic`) use matplotlib.
  Every one of them also accepts the result as an argument (`rr=`, `cropim=(rot, x, y, w, h)`) so the
  pipeline can run without a display. Figures that MATLAB popped up for checking are saved as
  images (`check_*.png`, `check_first_image.jpg`) next to the outputs.
* **Visium.** The MATLAB `number_of_cells` hard-coded a class merge for the authors' pancreas model
  (`tmp(6)+=tmp(4); tmp(4)=0; tmp(7)=0`). It is now the optional argument
  `cell_class_merge={4: 6, 7: None}`; the default is no merge.
* `calculate_global_reg_IHC.m` (identical to `calculate_global_reg` without the flip test) and the
  always-dead `get_fiducials` branch were folded into their callers.
* Whole-slide images larger than 32k pixels on a side are warped with a slower SciPy path
  (OpenCV's limit); everything else uses OpenCV.

## Tests

`tests/` builds synthetic sections, annotations, nuclei and fiducials and checks: FFT correlation
against `scipy.signal`, shift and rigid-motion recovery, warp/point-transform consistency, the full
`calculate_image_registration -> apply_image_registration -> register_cell_coordinates` chain,
XML -> label masks -> training tiles, peak detection and parameter optimisation, colour
deconvolution, volumes and Visium fiducial alignment. The model training test runs only when
PyTorch is installed.
