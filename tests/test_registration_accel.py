import numpy as np
import pytest
from scipy.signal import correlate2d

from coda.registration import accel
from coda.registration.global_reg import radon
from coda.registration.piv import mskcircle2_rect, xcorrf2


@pytest.fixture
def cpu_after():
    yield
    accel.configure("cpu")


def _has_cuda() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def test_cpu_helpers(rng, cpu_after):
    assert accel.configure("cpu") == "cpu" and not accel.use_gpu()
    a, b = rng.random((40, 50)), rng.random((30, 20))
    assert np.allclose(xcorrf2(a, b), correlate2d(a, b, mode="full"))
    m = mskcircle2_rect((9, 11), 7)
    gy, gx = np.mgrid[0:9, 0:11]  # the original (uncached) formula
    assert np.array_equal(m, (np.hypot(gx - 5, gy - 4) <= 3).astype(float))
    assert m is mskcircle2_rect((9, 11), 7) and not m.flags.writeable


@pytest.mark.skipif(not _has_cuda(), reason="no CUDA GPU")
def test_gpu_matches_cpu(rng, cpu_after):
    img = rng.random((120, 90)) * 50
    theta = np.arange(-90, 90.25, 0.5)
    a, b = rng.random((600, 500)), rng.random((300, 400))
    accel.configure("cpu")
    r_cpu, x_cpu = radon(img, theta), xcorrf2(a, b)
    assert accel.configure("") == "cuda" and accel.use_gpu()
    r_gpu, x_gpu = radon(img, theta), xcorrf2(a, b)
    assert np.abs(r_gpu - r_cpu).max() < 1e-4 * np.abs(r_cpu).max()
    assert np.allclose(x_gpu, x_cpu)


@pytest.mark.skipif(_has_cuda(), reason="a CUDA GPU is available")
def test_cuda_required_but_missing(cpu_after):
    with pytest.raises(RuntimeError, match="device = 'cuda'"):
        accel.configure("cuda")
