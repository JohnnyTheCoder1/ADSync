"""Compare the optional CPU extension with the Python pipeline."""

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from adsync import _native
from adsync.compute import CorrelationBackend
from adsync.hardware import thread_budget
from adsync.models import SegmentMap
from adsync.rebuild.retime import retime_segment
from adsync.rebuild.warp_render import _interp_into


@pytest.fixture
def kernels():
    if _native.kernels is None:
        pytest.skip("Optional adsync-native extension is off")
    return _native.kernels


def test_native_can_be_disabled(monkeypatch):
    monkeypatch.setenv("ADSYNC_NATIVE", "0")
    assert _native._load() is None


@pytest.mark.parametrize("channels, threads", [(1, 1), (2, 4), (6, 2)])
def test_native_matches_strided_warp_and_drift(kernels, monkeypatch, channels, threads):
    sr, start, n = 44100, 127, 312719
    y = np.random.default_rng(42).standard_normal((n, channels), dtype=np.float32).T
    if channels == 1:
        y = y[0]
    y.flags.writeable = False
    x = np.linspace(.05, 7, 791)
    inverse = PchipInterpolator(x, x + np.sin(x * 2) * .017 - .01)
    segment = SegmentMap(src_start=.01, src_end=7., dst_start=.02, dst_end=7.1,
                         offset=.01, stretch=1.0002, confidence=.9)

    def run():
        out = np.full((*y.shape[:-1], n + 4), 17, np.float32)
        _interp_into(y, sr, inverse, out[..., 2:-2], start, start + n)
        assert np.all(out[..., :2] == 17) and np.all(out[..., -2:] == 17)
        return out, retime_segment(y, sr, segment, out_start=start, length=n)

    with thread_budget(threads):
        rendered = run()
        monkeypatch.setattr(_native, "kernels", None)
        reference = run()
    for actual, expected in zip(rendered, reference):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6)


@pytest.mark.parametrize("length", [1, 512, 8000, 96000])
def test_normalization_matches_numpy_including_quiet_windows(kernels, monkeypatch, length):
    x = np.random.default_rng(21).standard_normal(96000)
    x[-24000:] *= 1e-10
    x.flags.writeable = False
    with CorrelationBackend("cpu") as backend:
        actual = backend.normalized_correlation(x, x[:length])
        monkeypatch.setattr(_native, "kernels", None)
        expected = backend.normalized_correlation(x, x[:length])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-14)


def test_native_rejects_mismatched_buffers_and_bad_splines(kernels):
    src = np.ones((2, 100), np.float32)
    dst = np.zeros_like(src)
    with pytest.raises(ValueError):
        kernels.render_linear(src, dst[:1], (0, 100, 1), (0., 0., 1.))
    with pytest.raises(ValueError):
        kernels.render_warp(src, dst, (0, 100, 1), np.array([0., 0.]), np.ones((4, 1)))
    with pytest.raises(ValueError):
        kernels.normalize(np.zeros(10), np.empty(11), 3, 1.)
    assert not np.any(dst)
