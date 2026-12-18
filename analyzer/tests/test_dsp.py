import numpy as np
import pytest
import torch

from analyzer.constants import SAMPLE_RATE
from analyzer.dsp import HF_START_HZ, SpectrumAnalyzer

DSP_KEYS = {
    "flatness",
    "rolloff",
    "spec_var",
    "iqr_flat",
    "formant_flat",
    "upper_band_ratio",
}


def make_analyzer():
    return SpectrumAnalyzer(torch.device("cpu"))


def test_spectrum_analyzer_returns_finite_features():
    rng = np.random.default_rng(0)
    audio = rng.normal(0.0, 0.1, SAMPLE_RATE).astype(np.float32)

    result = make_analyzer().analyze(audio)

    assert set(result) == DSP_KEYS
    assert all(np.isfinite(value) for value in result.values())
    assert result["rolloff"] > 0.0
    assert result["spec_var"] > 0.0
    assert 0.0 <= result["flatness"] <= 1.0
    assert result["iqr_flat"] >= 0.0
    assert result["formant_flat"] >= 0.0
    assert result["upper_band_ratio"] >= 0.0


def test_spectrum_analyzer_handles_silence():
    result = make_analyzer().analyze(np.zeros(SAMPLE_RATE, dtype=np.float32))

    assert set(result) == DSP_KEYS
    assert all(np.isfinite(value) for value in result.values())
    assert all(value == 0.0 for value in result.values())


def test_spectrum_analyzer_handles_short_audio():
    result = make_analyzer().analyze(np.ones(100, dtype=np.float32) * 0.1)

    assert set(result) == DSP_KEYS
    assert all(np.isfinite(value) for value in result.values())


def test_spectrum_analyzer_handles_exact_vad_window():
    result = make_analyzer().analyze(np.ones(512, dtype=np.float32) * 0.1)

    assert set(result) == DSP_KEYS
    assert all(np.isfinite(value) for value in result.values())


def test_pure_tone_rolloff_is_near_tone_frequency():
    t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    tone = np.sin(2 * np.pi * 1000 * t).astype(np.float32) * 0.5

    result = make_analyzer().analyze(tone)

    assert 800.0 <= result["rolloff"] <= 1500.0
    assert result["spec_var"] < 1000.0


def test_noise_has_wider_spectrum_than_tone():
    t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    tone = (np.sin(2 * np.pi * 1000 * t) * 0.5).astype(np.float32)
    noise = np.random.default_rng(0).normal(0.0, 0.1, SAMPLE_RATE).astype(np.float32)
    analyzer = make_analyzer()

    tone_result = analyzer.analyze(tone)
    noise_result = analyzer.analyze(noise)

    assert noise_result["spec_var"] > tone_result["spec_var"]
    assert noise_result["rolloff"] > tone_result["rolloff"]
    assert noise_result["upper_band_ratio"] > tone_result["upper_band_ratio"]


def test_silence_does_not_change_active_frame_features():
    burst = np.random.default_rng(0).normal(0.0, 0.1, SAMPLE_RATE // 5).astype(np.float32)
    silence = np.zeros(SAMPLE_RATE * 3, dtype=np.float32)
    analyzer = make_analyzer()

    burst_result = analyzer.analyze(burst)
    padded_result = analyzer.analyze(np.concatenate([burst, silence]))

    assert padded_result["rolloff"] == pytest.approx(burst_result["rolloff"], rel=1e-3)
    assert padded_result["spec_var"] == pytest.approx(burst_result["spec_var"], rel=1e-3)
    assert padded_result["flatness"] > 0.0
    assert padded_result["rolloff"] > 0.0


def test_hf_band_starts_at_six_khz():
    assert HF_START_HZ == 6000.0
