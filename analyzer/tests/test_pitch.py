import numpy as np

from analyzer.constants import SAMPLE_RATE
from analyzer.pitch import estimate_f0


def make_tone(freq_hz: float, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return (0.5 * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32)


def test_estimate_f0_female_tone():
    f0 = estimate_f0(make_tone(220.0), SAMPLE_RATE)
    assert f0 is not None
    assert abs(f0 - 220.0) < 5.0


def test_estimate_f0_male_tone():
    f0 = estimate_f0(make_tone(120.0), SAMPLE_RATE)
    assert f0 is not None
    assert abs(f0 - 120.0) < 5.0


def test_estimate_f0_returns_none_for_silence_and_short_audio():
    assert estimate_f0(np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE) is None
    assert estimate_f0(np.ones(100, dtype=np.float32), SAMPLE_RATE) is None
    assert estimate_f0(np.array([], dtype=np.float32), SAMPLE_RATE) is None
