import librosa
import numpy as np
import pytest
from scipy.ndimage import maximum_filter

from adsync import _native
from adsync.align import fingerprint as fp


def _full_spectrum_peaks(y, sr):
    spectrum = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))
    db = (20 * np.log10(spectrum + 1e-10))[int(100 * 1024 / sr):int(5000 * 1024 / sr)]
    mask = (db == maximum_filter(db, size=(25, 19))) & (db > np.percentile(db, 70))
    f, t = np.nonzero(mask)
    bucket = (t / (sr / 256)).astype(np.int64)
    order = np.lexsort((-db[f, t], bucket))
    keep = order[fp._running_rank(bucket[order]) < 35]
    keep = keep[np.argsort(t[keep], kind="stable")]
    return t[keep], f[keep]


@pytest.mark.parametrize("sr, dtype", [(16000, np.float32), (8000, np.float64)])
def test_landmark_positions_match_whole_track_at_block_edges(monkeypatch, sr, dtype):
    y = np.random.default_rng(37).normal(0, .1, 256 * 4350 + 1).astype(dtype)
    y[:sr * 12] *= .003
    y[sr * 13:sr * 16] = 0
    y[4096 * 256 - 45:4096 * 256 + 55] *= 5
    expected = _full_spectrum_peaks(y, sr)
    measured = fp._landmark_peaks(y, sr)
    monkeypatch.setattr(_native, "kernels", None)
    fallback = fp._landmark_peaks(y, sr)
    for actual in (measured, fallback):
        np.testing.assert_array_equal(actual, expected)


def test_silence_produces_no_landmarks():
    hashes, times = fp._landmarks(np.zeros(2048, np.float32), 16000)
    assert not len(hashes) and not len(times)
