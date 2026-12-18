"""DeepLabV3 (ResNet-50) semantic segmentation in PyTorch
(ports of train_deeplab and deeplab_classification; MATLAB used deeplabv3plusLayers/resnet50).

PyTorch and torchvision are imported lazily so the rest of the package works without them.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from ..imutils import rgb2gray
from ..io import ensure_dir, imread, imwrite, list_files, list_images
from ..log import Progress, check_cancel, format_duration
from .evaluation import make_check_annotation_classified_image

log = logging.getLogger(__name__)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MODEL_FILE = "net.pt"


def _torch():
    try:
        import torch  # type: ignore
        import torchvision  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise ImportError("PyTorch and torchvision are required for model training/inference: "
                          "pip install torch torchvision") from e
    return torch, torchvision


def _device(device=None):
    torch, _ = _torch()
    if device is not None:
        dev = torch.device(device)
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device 'cuda' requested but PyTorch sees no GPU (CPU-only PyTorch build?)")
        mem = torch.cuda.get_device_properties(dev).total_memory / 2**30
        log.info(f"using GPU: {torch.cuda.get_device_name(dev)}, {mem:.0f} GB (PyTorch {torch.__version__})")
        torch.backends.cudnn.benchmark = True  # tiles all have the same size
    else:
        log.warning(f"using the CPU (PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}): "
                    "training and classification will be very slow")
    return dev


def build_model(num_classes: int, pretrained_backbone: bool = True):
    """DeepLabV3 with a ResNet-50 backbone (ImageNet-pretrained backbone like MATLAB's resnet50)."""
    torch, tv = _torch()
    from torchvision.models.segmentation import deeplabv3_resnet50

    weights_backbone = None
    if pretrained_backbone:
        try:
            from torchvision.models import ResNet50_Weights
            weights_backbone = ResNet50_Weights.IMAGENET1K_V1
        except Exception:
            weights_backbone = None
    return deeplabv3_resnet50(weights=None, weights_backbone=weights_backbone, num_classes=num_classes, aux_loss=False)


def _to_tensor(im: np.ndarray):
    torch, _ = _torch()
    x = (im.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


class TileDataset:
    """Paired ``im/*.tif`` (RGB) and ``label/*.tif`` (uint8 classes 1..C) tiles."""

    def __init__(self, folder, num_classes: int):
        folder = Path(folder)
        self.ims = list_files(folder / "im", "tif")
        self.labels = [folder / "label" / p.name for p in self.ims]
        self.num_classes = num_classes

    def __len__(self):
        return len(self.ims)

    def __getitem__(self, i):
        torch, _ = _torch()
        im = imread(self.ims[i])
        if im.ndim == 2:
            im = np.repeat(im[..., None], 3, axis=2)
        lab = imread(self.labels[i]).astype(np.int64) - 1  # MATLAB classes 1..C -> 0..C-1
        lab = np.clip(lab, 0, self.num_classes - 1)
        return _to_tensor(im), torch.from_numpy(lab)


def count_each_label(ds: TileDataset, num_classes: int):
    """``countEachLabel``: pixel count per class and total pixels of images containing the class."""
    pixel_count = np.zeros(num_classes, dtype=np.int64)
    image_pixel_count = np.zeros(num_classes, dtype=np.int64)
    for lp in ds.labels:
        lab = imread(lp).astype(np.int64) - 1
        counts = np.bincount(np.clip(lab.ravel(), 0, num_classes - 1), minlength=num_classes)
        pixel_count += counts
        image_pixel_count += (counts > 0) * lab.size
    return pixel_count, image_pixel_count


def train_deeplab(pth, classes, sz: int, classNames, max_epochs: int = 8, batch_size: int = 4, lr: float = 5e-4,
                  lr_drop_factor: float = 0.75, lr_drop_period: int = 1, validation_frequency: int = 128,
                  validation_patience: int = 6, device=None, num_workers: int = 0) -> None:
    """Train the DeepLabV3 model on ``pth/training`` and validate on ``pth/validation``.

    Hyper-parameters follow the MATLAB ``trainingOptions`` (adam, 8 epochs, mini-batch 4,
    piecewise LR x0.75 every epoch, validation every 128 iterations, patience 6, class
    weights = median(freq)/freq).  The model is saved to ``pth/net.pt``.
    """
    torch, _ = _torch()
    pth = Path(pth)
    if (pth / MODEL_FILE).exists():
        log.warning(f"a trained model already exists: {pth / MODEL_FILE}, training skipped. To train again "
                    "(e.g. with new annotations), use --retrain ('New training' in the GUI) or change the model name")
        return
    classes = list(classes)
    num_classes = len(classes)
    dev = _device(device)

    log.info("computing class weights from the training tiles")
    ds_train = TileDataset(pth / "training", num_classes)
    ds_val = TileDataset(pth / "validation", num_classes)
    if len(ds_train) == 0:
        raise RuntimeError(f"no training tiles found in {pth / 'training'}")
    pixel_count, image_pixel_count = count_each_label(ds_train, num_classes)
    with np.errstate(divide="ignore", invalid="ignore"):
        image_freq = pixel_count / np.maximum(image_pixel_count, 1)
        class_weights = np.median(image_freq[image_freq > 0]) / image_freq
    class_weights[~np.isfinite(class_weights)] = 0.0
    log.debug(f"pixels per class {pixel_count.tolist()}, class weights {np.round(class_weights, 3).tolist()}")
    missing = [str(n) for n, c in zip(classNames, pixel_count) if c == 0]
    if missing:
        log.warning("no training pixels for class(es) " + ", ".join(missing) + ": the model can't learn them")
    w = torch.tensor(class_weights, dtype=torch.float32, device=dev)

    from torch.utils.data import DataLoader

    dl_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=False, persistent_workers=num_workers > 0, pin_memory=True)
    dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=num_workers, persistent_workers=num_workers > 0, pin_memory=True)

    per_epoch = len(dl_train)
    log.info(f"training on {len(ds_train)} tiles ({len(ds_val)} for validation): up to {max_epochs} epochs of "
             f"{per_epoch} iterations (batch {batch_size}), learning rate {lr:g}, validation every "
             f"{validation_frequency} iterations, early stop after {validation_patience} checks without "
             "improvement")
    log.info("building the DeepLabV3 / ResNet-50 model (the first time, the ImageNet weights are downloaded)")
    model = build_model(num_classes).to(dev)
    criterion = torch.nn.CrossEntropyLoss(weight=w)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=lr_drop_period, gamma=lr_drop_factor)

    def validate():
        t = time.time()
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for x, y in dl_val:
                out = model(x.to(dev))["out"]
                tot += criterion(out, y.to(dev)).item() * x.shape[0]
                n += x.shape[0]
        model.train()
        log.debug(f"  validation on {n} tiles: {time.time() - t:.1f}s")
        return tot / max(n, 1)

    history = {"iteration": [], "train_loss": [], "val_iteration": [], "val_loss": []}
    best_val, best_state, bad_checks, iteration, stop = np.inf, None, 0, 0, False
    t0 = time.time()
    total = max_epochs * per_epoch
    log_every = max(1, per_epoch // 10)  # about 10 lines per epoch
    prog = Progress(log, total, "training", unit="iterations (fewer if it stops early)", quiet=True)
    model.train()
    for epoch in range(max_epochs):
        t_epoch, epoch_losses, recent = time.time(), [], []
        log.info(f"epoch {epoch + 1}/{max_epochs} (learning rate {scheduler.get_last_lr()[0]:.3g})")
        for x, y in dl_train:
            prog.start()  # also stops here if the user cancelled
            optimizer.zero_grad()
            out = model(x.to(dev))["out"]
            loss = criterion(out, y.to(dev))
            loss.backward()
            optimizer.step()
            iteration += 1
            lv = loss.item()
            history["iteration"].append(iteration)
            history["train_loss"].append(lv)
            epoch_losses.append(lv)
            recent.append(lv)
            prog.done()
            if iteration == 1:
                msg = f"  first iteration done in {format_duration(time.time() - t0)}"
                if dev.type == "cuda":
                    msg += f", GPU memory used {torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GB"
                log.info(msg)
            if iteration % log_every == 0 or iteration % per_epoch == 0:
                rate = iteration / max(time.time() - t0, 1e-9)
                left = prog.time_left()
                log.info(f"  epoch {epoch + 1}/{max_epochs}, iteration {iteration}/{total} "
                         f"({iteration / total * 100:.0f}%): loss {np.mean(recent):.4f}, {rate:.2f} it/s"
                         + (f", at most {format_duration(left)} left" if left else ""))
                recent = []
            if iteration % validation_frequency == 0 and len(ds_val):
                vl = validate()
                history["val_iteration"].append(iteration)
                history["val_loss"].append(vl)
                if vl < best_val:
                    best_val, bad_checks = vl, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    note = "best so far, kept"
                else:
                    bad_checks += 1
                    note = f"no improvement ({bad_checks}/{validation_patience} before stopping)"
                log.info(f"  validation loss {vl:.4f}: {note}")
                if bad_checks >= validation_patience:
                    log.info(f"  validation loss hasn't improved for {validation_patience} checks: stopping early")
                    stop = True
                    break
        log.info(f"epoch {epoch + 1}/{max_epochs} done in {format_duration(time.time() - t_epoch)}: mean loss "
                 f"{np.mean(epoch_losses):.4f} (elapsed {format_duration(time.time() - t0)})")
        if stop:
            break
        scheduler.step()
    prog.finish()

    if len(ds_val):
        vl = validate()
        history["val_iteration"].append(iteration)
        history["val_loss"].append(vl)
        if vl < best_val:
            best_val, best_state = vl, None
    if best_state is not None:
        model.load_state_dict(best_state)
    if np.isfinite(best_val):
        log.info(f"best validation loss {best_val:.4f}")
    torch.save({"state_dict": model.state_dict(), "num_classes": num_classes, "classes": classes,
                "class_names": list(classNames), "sz": sz, "history": history, "class_weights": class_weights},
               pth / MODEL_FILE)
    _save_training_plot(history, pth / "training_process.png")
    log.info(f"model saved to {pth / MODEL_FILE}; training curves in {pth / 'training_process.png'}")


def _save_training_plot(history, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(history["iteration"], history["train_loss"], lw=0.5, label="training")
        if history["val_iteration"]:
            ax.plot(history["val_iteration"], history["val_loss"], "o-", label="validation")
        ax.set_xlabel("iteration")
        ax.set_ylabel("loss")
        ax.legend()
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
    except Exception:
        pass


def load_model(pthDL, device=None):
    """Load ``pthDL/net.pt``. Returns ``(model, meta)``."""
    torch, _ = _torch()
    dev = _device(device)
    ck = torch.load(Path(pthDL) / MODEL_FILE, map_location=dev, weights_only=False)
    model = build_model(ck["num_classes"], pretrained_backbone=False)
    model.load_state_dict(ck["state_dict"])
    model.to(dev).eval()
    return model, ck


def semanticseg(tile, model, device=None) -> np.ndarray:
    """Classify one RGB uint8 tile; returns uint8 labels 1..C (MATLAB ``semanticseg``).

    The tile goes to the device of ``model`` (``device`` is kept for compatibility)."""
    return semanticseg_batch([tile], model)[0]


_NORM_LUT: dict = {}


def _normalised(tiles, dev):
    """``torch.stack([_to_tensor(t) for t in tiles]).to(dev)``: for uint8 RGB tiles the 8-bit pixels go to
    the device (4x less data) and are normalised there with a table of the 256 values of each channel,
    computed by :func:`_to_tensor`'s formula (identical values, no CPU work)."""
    torch, _ = _torch()
    arr = np.stack(tiles)
    if arr.dtype != np.uint8 or arr.ndim != 4 or arr.shape[3] != 3:
        return torch.stack([_to_tensor(t) for t in tiles]).to(dev)
    key = str(dev)
    if key not in _NORM_LUT:
        v = np.arange(256, dtype=np.uint8).reshape(256, 1, 1).repeat(3, axis=2)  # every value, each channel
        _NORM_LUT[key] = _to_tensor(v)[:, :, 0].contiguous().to(dev)              # (3, 256)
    lut = _NORM_LUT[key]
    x = torch.from_numpy(arr).to(dev).permute(0, 3, 1, 2).long()
    return torch.stack([lut[c][x[:, c]] for c in range(3)], dim=1)


def semanticseg_batch(tiles, model) -> list[np.ndarray]:
    """Classify several RGB uint8 tiles of the same size at once (faster on a GPU)."""
    torch, _ = _torch()
    dev = next(model.parameters()).device
    x = _normalised(tiles, dev)
    with torch.inference_mode():
        out = model(x)["out"]
    return list((out.argmax(dim=1).cpu().numpy() + 1).astype(np.uint8))


class BatchSizer:
    """Number of tiles classified at once, tuned on the GPU while classifying.

    Starting from ``start``, the batch is doubled as long as the time per tile goes down by at least
    ``gain`` (5 %); it goes back to the previous size when it does not, or when the GPU runs out of memory
    (with too large a batch, Windows can also move GPU memory to the much slower system memory: that
    shows as a slower time per tile). The time of a size is the median of ``samples`` full batches, after
    one warm-up batch (cuDNN picks its algorithms for each new size). The size found is kept for the next
    images. Without ``tune`` (the CPU), the size only goes down after an out-of-memory error.
    """

    def __init__(self, start: int = 4, tune: bool = True, gain: float = 0.05, samples: int = 3,
                 max_size: int = 256):
        self.n = max(int(start), 1)
        self.tuning = tune
        self.gain, self.nsamples, self.max_size = gain, samples, max_size
        self.prev: int | None = None   # last size that was faster than the one before
        self.best: float | None = None  # its time per tile
        self._times: list[float] = []
        self._warm = True

    def record(self, ntiles: int, seconds: float) -> None:
        """Time of one batch of ``ntiles`` tiles (partial batches, at the end of an image, are ignored)."""
        if not self.tuning or ntiles != self.n:
            return
        if self._warm:
            self._warm = False
            return
        self._times.append(seconds / ntiles)
        if len(self._times) < self.nsamples:
            return
        rate = float(np.median(self._times))
        self._times, self._warm = [], True
        if self.best is None or rate < self.best * (1 - self.gain):
            log.debug(f"  {self.n} tiles at a time: {rate * 1000:.0f} ms per tile")
            self.best, self.prev = rate, self.n
            if self.n * 2 > self.max_size:
                self._stop()
            else:
                self.n *= 2
        else:
            log.debug(f"  {self.n} tiles at a time: {rate * 1000:.0f} ms per tile, not faster")
            self.n = self.prev
            self._stop()

    def out_of_memory(self) -> None:
        """The GPU ran out of memory with ``n`` tiles: go back to the previous size, or halve it."""
        if self.prev is not None and self.prev < self.n:
            self.n = self.prev
        elif self.n == 1:
            raise
        else:
            self.n = max(self.n // 2, 1)
        log.warning(f"  GPU out of memory: classifying {self.n} tile(s) at a time")
        self._stop(quiet=True)

    def _stop(self, quiet: bool = False) -> None:
        if self.tuning and not quiet:
            speed = "" if self.best is None else f" ({self.best * 1000:.0f} ms per tile)"
            log.info(f"  classifying {self.n} tiles at a time{speed}")
        self.tuning = False


def _classify_image(im_p, TA_p, model, sxy: int, b: int, batch: BatchSizer, name: str) -> np.ndarray:
    """Tile-by-tile classification of a padded image, logging its progress on large images.

    ``batch`` gives the number of tiles per batch and is tuned while classifying (see :class:`BatchSizer`).
    """
    torch, _ = _torch()
    H, W = im_p.shape[:2]
    step = sxy - 2 * b
    positions = [(s1, s2) for s1 in range(0, H - sxy, step) for s2 in range(0, W - sxy, step)]
    todo = [(s1, s2) for s1, s2 in positions if TA_p[s1: s1 + sxy, s2: s2 + sxy].sum() >= 100]
    log.debug(f"  {len(positions)} tiles, {len(todo)} with tissue")
    imclassify = np.zeros(TA_p.shape, dtype=np.uint8)  # tiles without tissue stay 0 (-> whitespace)
    t0 = t_log = time.time()
    i = 0
    while i < len(todo):
        check_cancel(f"classification of {name}")
        chunk = todo[i: i + batch.n]
        t_batch = time.perf_counter()
        try:
            labels = semanticseg_batch([im_p[s1: s1 + sxy, s2: s2 + sxy] for s1, s2 in chunk], model)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            batch.out_of_memory()
            continue
        old_n = batch.n
        batch.record(len(chunk), time.perf_counter() - t_batch)
        if batch.n < old_n:
            torch.cuda.empty_cache()  # give back the memory of the larger batches
        for (s1, s2), lab in zip(chunk, labels):
            imclassify[s1 + b: s1 + sxy - b, s2 + b: s2 + sxy - b] = lab[b:-b, b:-b]
        i += len(chunk)
        now = time.time()
        if now - t_log > 30 and i < len(todo):
            left = (now - t0) / i * (len(todo) - i)
            log.info(f"  {name}: {i}/{len(todo)} tiles ({i / len(todo) * 100:.0f}%), about "
                     f"{format_duration(left)} left for this image")
            t_log = now
    return imclassify


def deeplab_classification(pth5x, pthDL, sxy: int, nm: str, cmap, nblack: int, nwhite: int, col: int = 0,
                           device=None, names=None, batch_size: int = 4) -> None:
    """Classify every image in ``pth5x`` (or those named in ``names``) with the trained model, tile by
    tile with overlap.

    Writes ``pth5x/classification_<nm>/<image>.tif`` (uint8 classes), optional colour images and a
    down-sampled overlay in ``check_classification/``. Images classified with an older model are
    classified again.

    ``batch_size``: tiles classified at once to start with; on the GPU it is then doubled while that makes
    the classification faster (see :class:`BatchSizer`).
    """
    pth5x = Path(pth5x)
    model_file = Path(pthDL) / MODEL_FILE
    if not model_file.exists():
        raise FileNotFoundError(f"no trained model {model_file}: train the model first")
    outpth = ensure_dir(pth5x / f"classification_{nm}")
    b = 100
    imlist = list_images(pth5x, ("tif", "jp2", "jpg"))
    if names is not None:
        wanted = set(names)
        imlist = [f for f in imlist if f.stem in wanted]
        absent = sorted(wanted - {f.stem for f in imlist})
        if absent:
            log.warning(f"no image in {pth5x} for {', '.join(absent)}")
    cmap = None if cmap is None else np.asarray(cmap)
    if not imlist:
        log.warning(f"no images to classify in {pth5x}")
        return
    model_time = model_file.stat().st_mtime
    log.info(f"classifying {len(imlist)} image(s) of {pth5x} -> {outpth} (tiles of {sxy} px)")
    log.info(f"loading the model {model_file}")
    model, _ = load_model(pthDL, device)
    batch = BatchSizer(batch_size, tune=next(model.parameters()).device.type == "cuda")
    prog = Progress(log, len(imlist), "classifying")
    for f in imlist:
        prog.start(f.name)
        outfile = outpth / f"{f.stem}.tif"
        if outfile.exists():
            if outfile.stat().st_mtime >= model_time:
                prog.skip("already classified with this model")
                continue
            log.info("  classified with an older model: classifying again")
        im = imread(f)
        if im.ndim == 2:
            im = np.repeat(im[..., None], 3, axis=2)
        ta_file = pth5x / "TA" / f"{f.stem}.tif"
        if ta_file.exists():
            TA = imread(ta_file) > 0
        else:
            TA = rgb2gray(im) < 220

        pad = sxy + b
        im_p = np.pad(im, [(pad, pad), (pad, pad), (0, 0)])
        TA_p = np.pad(TA, pad, constant_values=True)
        imclassify = _classify_image(im_p, TA_p, model, sxy, b, batch, f.stem)
        imclassify = imclassify[pad:-pad, pad:-pad]
        imclassify[(imclassify == nblack) | (imclassify == 0)] = nwhite
        imwrite(outfile, imclassify)

        if col == 1 and cmap is not None:
            outcolor = ensure_dir(outpth / "color")
            imwrite(outcolor / f"{f.stem}.tif", cmap[imclassify - 1].astype(np.uint8))
        if cmap is not None:
            outpth2 = ensure_dir(outpth / "check_classification")
            make_check_annotation_classified_image(im, imclassify, cmap, 2, outpth2 / f"{f.stem}.tif")
        counts = np.bincount(imclassify.ravel(), minlength=nwhite + 1)
        prog.done("classes " + ", ".join(f"{c}: {n / imclassify.size * 100:.0f}%"
                                         for c, n in enumerate(counts) if c and n))
    prog.finish()
