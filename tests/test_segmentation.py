import numpy as np
import pytest

from coda.io import imread, imwrite, list_files
from coda.segmentation import build_model_tiles, load_xml_loop, random_augmentation
from coda.segmentation.evaluation import make_check_annotation_classified_image
from conftest import make_tissue_rgb

XML = """<?xml version="1.0"?>
<Annotations MicronsPerPixel="1.0">
  <Annotation Id="1"><Regions>
    <Region Id="1"><Vertices>{r1}</Vertices></Region>
  </Regions></Annotation>
  <Annotation Id="2"><Regions>
    <Region Id="1"><Vertices>{r2}</Vertices></Region>
    <Region Id="2"><Vertices>{r3}</Vertices></Region>
  </Regions></Annotation>
</Annotations>
"""


def _rect(x0, y0, x1, y1):
    return "".join(f'<Vertex X="{x}" Y="{y}"/>' for x, y in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def _make_dataset(tmp_path, rng):
    pth = tmp_path / "annotations"
    pthim = pth / "10x"
    pthim.mkdir(parents=True)
    im = make_tissue_rgb(rng, n=600)
    imwrite(pthim / "slide.tif", im)
    (pth / "slide.xml").write_text(XML.format(r1=_rect(100, 100, 300, 260), r2=_rect(350, 120, 520, 300),
                                              r3=_rect(120, 350, 280, 520)))
    return pth, pthim, im


def test_load_xml_loop_and_tiles(tmp_path, rng):
    pth, pthim, im = _make_dataset(tmp_path, rng)
    WS = ([2, 2], [2, 2], [1, 2], [1, 2])
    cmap = np.array([[255, 0, 0], [0, 0, 255]], np.uint8)
    ctlist, numann0 = load_xml_loop(pth, pthim, WS, 1.0, "test", 2, cmap)
    lab = imread(pth / "data" / "slide" / "view_annotations.tif")
    assert set(np.unique(lab)) == {0, 1, 2}
    assert lab[180, 200] == 1 and lab[200, 450] == 2 and lab[450, 200] == 2
    assert numann0.shape == (3, 2) and len(ctlist) == 3
    assert (numann0[:, 0] > 0).sum() == 1 and (numann0[:, 1] > 0).sum() == 2
    # second call is served from the cache
    ctlist2, numann2 = load_xml_loop(pth, pthim, WS, 1.0, "test", 2, cmap)
    assert np.array_equal(numann0, numann2) and len(ctlist2) == 3

    pthDL = pth / "test"
    build_model_tiles(pthDL, ["a", "b", "black"], 3, 200, numann0, ctlist, 1, 1,
                      rng=np.random.default_rng(1), stile=800)
    tiles = list_files(pthDL / "training" / "im", "tif")
    labels = list_files(pthDL / "training" / "label", "tif")
    assert len(tiles) == len(labels) >= 1
    t = imread(tiles[0])
    lab = imread(labels[0])
    assert t.shape == (200, 200, 3) and lab.shape == (200, 200)
    assert set(np.unique(lab)) <= {1, 2, 3} and 3 in np.unique(lab)
    assert len(list((pthDL / "validation" / "big_tiles").glob("HE*jpg"))) == 1


def test_random_augmentation_keeps_pairing(rng):
    im = np.full((80, 80, 3), 200.0)
    lab = np.zeros((80, 80))
    lab[20:60, 20:60] = 2
    imh, iml = random_augmentation(im, lab, rng=rng)
    assert imh.shape[:2] == iml.shape
    assert np.all(imh[iml == 0] == 0)
    assert set(np.unique(iml)) <= {0, 2}


def test_check_image():
    im = np.zeros((20, 20, 3), np.uint8)
    J = np.ones((20, 20), np.uint8)
    out = make_check_annotation_classified_image(im, J, np.array([[255, 0, 0]]), ds=2)
    assert out.shape == (10, 10, 3) and out[0, 0, 0] == 102 and out[0, 0, 1] == 0


def test_train_and_classify_tiny(tmp_path, rng, caplog):
    pytest.importorskip("torch", reason="PyTorch not installed")
    import logging
    import os
    caplog.set_level(logging.INFO, logger="coda")
    from coda.segmentation import deeplab_classification, train_deeplab

    pthDL = tmp_path / "model"
    for split in ("training", "validation"):
        for i in range(2):
            im = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
            lab = np.ones((64, 64), np.uint8)
            lab[:, 32:] = 2
            imwrite(pthDL / split / "im" / f"{i + 1}.tif", im)
            imwrite(pthDL / split / "label" / f"{i + 1}.tif", lab)
    train_deeplab(pthDL, [1, 2, 3], 64, ["a", "b", "black"], max_epochs=1, batch_size=2, validation_frequency=1,
                  device="cpu")
    assert (pthDL / "net.pt").exists()
    pth5x = tmp_path / "classify"
    imwrite(pth5x / "x.tif", (rng.random((150, 150, 3)) * 255).astype(np.uint8))
    deeplab_classification(pth5x, pthDL, 64, "m", np.array([[255, 0, 0], [0, 255, 0], [0, 0, 0]]), 3, 2, device="cpu")
    out = imread(pth5x / "classification_m" / "x.tif")
    assert out.shape == (150, 150) and set(np.unique(out)) <= {1, 2}
    text = caplog.text
    assert "epoch 1/1" in text and "iteration 1/1" in text and "first iteration done" in text
    assert "validation loss" in text

    # only the named images; images classified with an older model are classified again
    imwrite(pth5x / "y.tif", (rng.random((150, 150, 3)) * 255).astype(np.uint8))
    caplog.clear()
    deeplab_classification(pth5x, pthDL, 64, "m", None, 3, 2, device="cpu", names=["x"])
    assert not (pth5x / "classification_m" / "y.tif").exists()
    assert "already classified with this model" in caplog.text
    old = (pthDL / "net.pt").stat().st_mtime - 100
    os.utime(pth5x / "classification_m" / "x.tif", (old, old))
    caplog.clear()
    deeplab_classification(pth5x, pthDL, 64, "m", None, 3, 2, device="cpu", names=["x"])
    assert "classified with an older model" in caplog.text
    assert caplog.text.count("using") <= 1  # the device is reported once, not once per tile


def test_label_image_annotations_match_the_xml(tmp_path, rng):
    """The same regions painted as a half-resolution label image give the same tiles as the .xml."""
    from coda.segmentation import annotation_sources, labels_file, save_label_annotations, xml_to_labels

    pth, pthim, im = _make_dataset(tmp_path, rng)
    WS = ([2, 2], [2, 2], [1, 2], [1, 2])
    cmap = np.array([[255, 0, 0], [0, 0, 255]], np.uint8)
    _, from_xml = load_xml_loop(pth, pthim, WS, 1.0, "test", 2, cmap)
    lab_xml = imread(pth / "data" / "slide" / "view_annotations.tif")

    # the .xml as a label image on a half-resolution copy, as the GUI does on the 5x images
    half = xml_to_labels(pth / "slide.xml", (300, 300), 2.0, [1, 2])
    assert set(np.unique(half)) == {0, 1, 2} and half[90, 100] == 1 and half[100, 225] == 2
    save_label_annotations(pth, "slide", half)
    assert annotation_sources(pth)["slide"] == labels_file(pth, "slide")  # wins over the .xml

    ctlist, from_labels = load_xml_loop(pth, pthim, WS, 1.0, "test", 2, cmap)
    lab = imread(pth / "data" / "slide" / "view_annotations.tif")
    assert len(ctlist) == 3 and lab.shape == lab_xml.shape
    assert (lab != lab_xml).mean() < 0.01  # same regions, up to the half-resolution edges
    assert np.allclose(from_labels.sum(axis=0), from_xml.sum(axis=0), rtol=0.03)


def test_backends_registry(tmp_path):
    from coda.segmentation.backends import available_backends, get_backend, register_backend

    assert get_backend().name == "deeplab" and "deeplab" in available_backends()
    with pytest.raises(ValueError, match="unknown segmentation backend 'nope'.*deeplab"):
        get_backend("nope")

    class Fake:
        name, requires = "fake", ()

        def train(self, cfg):
            pass

        def classify(self, cfg, folder):
            pass

    register_backend("fake", Fake)
    assert get_backend("fake").name == "fake" and "fake" in available_backends()
    register_backend("broken", object())
    with pytest.raises(ValueError, match="lacks train"):
        get_backend("broken")


def test_check_image_overlay_and_redrawn_from_cache(tmp_path, rng):
    from coda.segmentation.annotations import CHECK_STYLE, annotation_overlay, load_annotation_data

    im = np.full((200, 300, 3), 230, np.uint8)
    J = np.zeros((200, 300), np.uint8)
    J[20:80, 20:120] = 1
    J[100:180, 150:280] = 2
    ov = annotation_overlay(im, J, [[200, 50, 50], [255, 255, 255]], ["epithelium", "background"])
    band = ov.shape[0] - 100
    assert ov.shape[1:] == (150, 3) and band >= 40
    body = ov[band:]
    assert body[25, 35, 0] > body[25, 35, 1] + 50              # epithelium: red
    assert abs(int(body[70, 107, 0]) - 190) < 3                 # background (white class): shown grey
    assert np.array_equal(body[5, 140], [230, 230, 230])         # unannotated: the H&E unchanged

    pth, pthim, _ = _make_dataset(tmp_path, rng)
    WS = ([2, 2], [2, 2], [1, 2], [1, 2])
    cmap = np.array([[255, 0, 0], [0, 0, 255]], np.uint8)
    load_xml_loop(pth, pthim, WS, 1.0, "test", 2, cmap)
    check = pth / "check_annotations" / "slide.jpg"
    assert check.exists() and int(load_annotation_data(pth / "data" / "slide")["check_style"]) == CHECK_STYLE
    check.unlink()                                              # e.g. an old-style check image removed
    load_xml_loop(pth, pthim, WS, 1.0, "test", 2, cmap, class_names=["a", "b"])
    assert check.exists()                                       # drawn again, annotations still cached


def test_batch_sizer_doubles_while_faster_and_backs_off():
    from coda.segmentation.model import BatchSizer

    def run(sizer, ms_per_tile, n_batches=40):
        for _ in range(n_batches):
            n = sizer.n
            sizer.record(n, ms_per_tile(n) * n / 1000)
        return sizer.n

    # faster up to 16 tiles, then no gain: keeps 16
    assert run(BatchSizer(4), lambda n: {4: 100, 8: 80, 16: 60}.get(n, 59)) == 16
    # slower when doubled (e.g. spilling to system memory): back to the start size
    assert run(BatchSizer(4), lambda n: 100 if n == 4 else 300) == 4
    s = BatchSizer(4)
    run(s, lambda n: 100 if n == 4 else 300)
    assert not s.tuning and run(s, lambda n: 1) == 4  # tuning done: the size stays
    # out of memory while doubling: back to the last size that worked, and stop tuning
    s = BatchSizer(2)
    run(s, lambda n: 100 / n, n_batches=4)  # 1 warm-up + 3 timed batches
    assert s.n == 4 and s.prev == 2
    s.out_of_memory()
    assert s.n == 2 and not s.tuning
    # out of memory at the start size: halve; at 1 tile: the error is raised
    s = BatchSizer(4)
    s.out_of_memory()
    assert s.n == 2
    s = BatchSizer(1)
    with pytest.raises(RuntimeError):
        try:
            raise RuntimeError("out of memory")
        except RuntimeError:
            s.out_of_memory()
    # partial batches and the CPU (no tuning) don't change the size
    s = BatchSizer(4, tune=False)
    assert run(s, lambda n: 1000 / n) == 4
    s = BatchSizer(4)
    for _ in range(10):
        s.record(3, 0.1)
    assert s.n == 4


def test_normalisation_on_device_identical():
    torch = pytest.importorskip("torch")
    from coda.segmentation.model import _normalised, _to_tensor

    rng = np.random.default_rng(0)
    tiles = [rng.integers(0, 256, (64, 80, 3)).astype(np.uint8) for _ in range(3)]
    tiles[0][:16, :16] = np.arange(256, dtype=np.uint8).reshape(16, 16)[..., None]
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        ref = torch.stack([_to_tensor(t) for t in tiles]).to(dev)
        assert torch.equal(_normalised(tiles, torch.device(dev)), ref), dev
    assert torch.equal(_normalised([t.astype(np.float64) for t in tiles], torch.device("cpu")),
                       torch.stack([_to_tensor(t.astype(np.float64)) for t in tiles]))
