import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import analyzer.pipeline as pipeline
from analyzer.constants import SAMPLE_RATE
from analyzer.pipeline import Analyzer


def test_analyzer_initialization_wires_components(monkeypatch):
    calls = {}

    class FakeVad:
        def __init__(self, path):
            calls["vad"] = path

    class FakeDetector:
        def __init__(self, model_path, device):
            calls["detector"] = (model_path, device)

    class FakeSpectrum:
        def __init__(self, device):
            calls["spectrum"] = device

    class FakeGender:
        def __init__(self, model_path, device):
            calls["gender"] = (model_path, device)

    monkeypatch.setattr(pipeline, "resolve_device", lambda device: torch.device("cpu"))
    monkeypatch.setattr(pipeline, "ensure_silero_vad", lambda path: path + ".vad")
    monkeypatch.setattr(
        pipeline,
        "ensure_wav2vec2",
        lambda path, model_id: f"{path}:{model_id}",
    )
    monkeypatch.setattr(
        pipeline,
        "ensure_gender_model",
        lambda path, model_id: f"{path}:{model_id}",
    )
    monkeypatch.setattr(pipeline, "SileroVAD", FakeVad)
    monkeypatch.setattr(pipeline, "Wav2Vec2AntiSpoof", FakeDetector)
    monkeypatch.setattr(pipeline, "Wav2Vec2GenderClassifier", FakeGender)
    monkeypatch.setattr(pipeline, "SpectrumAnalyzer", FakeSpectrum)

    analyzer = Analyzer(
        vad_path="vad.onnx",
        model_path="model-dir",
        model_id="model-id",
        gender_model_path="gender-dir",
        gender_model_id="gender-id",
        device="cpu",
    )

    assert analyzer.device == torch.device("cpu")
    assert calls == {
        "vad": "vad.onnx.vad",
        "detector": ("model-dir:model-id", torch.device("cpu")),
        "gender": ("gender-dir:gender-id", torch.device("cpu")),
        "spectrum": torch.device("cpu"),
    }


def test_collect_speech_limits_to_fifteen_seconds():
    audio = np.ones(SAMPLE_RATE * 30, dtype=np.float32)
    segments = [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)]

    speech, reason = Analyzer._collect_speech(audio, segments)

    assert speech is not None
    assert len(speech) == SAMPLE_RATE * 15
    assert reason == ""


def test_collect_speech_truncates_mid_segment():
    audio = np.arange(SAMPLE_RATE * 20, dtype=np.float32)
    segments = [(0.0, 10.0), (10.0, 20.0)]

    speech, reason = Analyzer._collect_speech(audio, segments)

    assert speech is not None
    expected = np.concatenate([
        audio[: 10 * SAMPLE_RATE],
        audio[10 * SAMPLE_RATE : 15 * SAMPLE_RATE],
    ])
    np.testing.assert_array_equal(speech, expected)
    assert reason == ""


def test_collect_speech_concatenates_segments_and_skips_tiny():
    audio = np.arange(SAMPLE_RATE * 12, dtype=np.float32)
    segments = [(0.0, 0.01), (1.0, 2.0), (5.0, 6.0)]

    speech, reason = Analyzer._collect_speech(audio, segments)

    assert speech is not None
    expected = np.concatenate([
        audio[SAMPLE_RATE : 2 * SAMPLE_RATE],
        audio[5 * SAMPLE_RATE : 6 * SAMPLE_RATE],
    ])
    np.testing.assert_array_equal(speech, expected)
    assert reason == ""


def test_collect_speech_reports_missing_speech():
    speech, reason = Analyzer._collect_speech(np.zeros(SAMPLE_RATE), [])

    assert speech is None
    assert reason == "VAD: речь не найдена"


def test_collect_speech_skips_tiny_segments():
    audio = np.ones(SAMPLE_RATE, dtype=np.float32)

    speech, reason = Analyzer._collect_speech(audio, [(0.0, 0.01)])

    assert speech is None
    assert reason == "VAD: речь слишком короткая"


DSP_RESULT = {
    "flatness": 0.4,
    "rolloff": 3000.0,
    "spec_var": 2500.0,
    "iqr_flat": 0.1,
    "formant_flat": 0.2,
    "upper_band_ratio": 0.1,
}


class ExplodingComponent:
    def analyze(self, *args, **kwargs):
        raise AssertionError("spectrum must not be called")

    def predict(self, *args, **kwargs):
        raise AssertionError("detector must not be called")


def make_analyzer(segments, spectrum_result=None, model_score=0.5, gender_result=None):
    if gender_result is None:
        gender_result = {
            "label": "female",
            "confidence": 0.9,
            "female": 0.9,
            "male": 0.1,
        }
    analyzer = Analyzer.__new__(Analyzer)
    analyzer.vad = SimpleNamespace(speech_segments=lambda audio: segments)
    analyzer.spectrum = SimpleNamespace(
        calls=[],
        analyze=lambda speech: (
            analyzer.spectrum.calls.append(speech) or spectrum_result
        ),
    )
    analyzer.detector = SimpleNamespace(
        calls=[],
        predict=lambda speech: (
            analyzer.detector.calls.append(speech) or model_score
        ),
    )
    analyzer.gender = SimpleNamespace(
        calls=[],
        predict=lambda speech: (
            analyzer.gender.calls.append(speech) or gender_result
        ),
    )
    return analyzer


def test_analyze_returns_no_speech_result(monkeypatch):
    audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
    monkeypatch.setattr(pipeline, "load_audio", lambda path: audio)
    analyzer = make_analyzer(segments=[])
    analyzer.spectrum = ExplodingComponent()
    analyzer.detector = ExplodingComponent()

    result = analyzer.analyze("voice.wav", spoof_threshold=0.5)

    assert result["file"] == "voice.wav"
    assert result["spoof_score"] == 0.0
    assert result["verdict"] == "bonafide"
    assert result["dsp_reason"] == "VAD: речь не найдена"
    assert result["duration"] == 0.0
    assert result["num_segments"] == 0
    assert result["model_score"] == 0.0
    assert result["predicted_gender"] == "unknown"
    assert result["gender_confidence"] == 0.0
    assert result["gender_female_probability"] == 0.0
    assert result["gender_male_probability"] == 0.0
    assert result["flatness"] == 0.0
    assert result["rolloff_hz"] == 0.0
    assert result["latency_ms"] >= 0.0


def test_analyze_returns_insufficient_data_result(monkeypatch):
    audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
    monkeypatch.setattr(pipeline, "load_audio", lambda path: audio)
    analyzer = make_analyzer(segments=[(0.0, 0.01)])
    analyzer.spectrum = ExplodingComponent()
    analyzer.detector = ExplodingComponent()

    result = analyzer.analyze("voice.wav")

    assert result["dsp_reason"] == "VAD: речь слишком короткая"
    assert result["num_segments"] == 1
    assert result["duration"] == pytest.approx(0.01)
    assert result["verdict"] == "bonafide"


def test_analyze_combines_dsp_model_and_decision(monkeypatch):
    audio = np.arange(SAMPLE_RATE * 2, dtype=np.float32)
    monkeypatch.setattr(pipeline, "load_audio", lambda path: audio)
    analyzer = make_analyzer(
        segments=[(0.5, 1.0)],
        spectrum_result=DSP_RESULT,
        model_score=0.9,
    )

    result = analyzer.analyze("voice.ogg", spoof_threshold=0.5)

    expected_speech = audio[SAMPLE_RATE // 2 : SAMPLE_RATE]
    np.testing.assert_array_equal(analyzer.spectrum.calls[0], expected_speech)
    np.testing.assert_array_equal(analyzer.detector.calls[0], expected_speech)
    np.testing.assert_array_equal(analyzer.gender.calls[0], expected_speech)
    assert result["file"] == "voice.ogg"
    assert result["duration"] == pytest.approx(0.5)
    assert result["num_segments"] == 1
    assert result["spoof_score"] == 0.9
    assert result["verdict"] == "spoof"
    assert result["dsp_reason"] == "DSP: .ogg/.opus отключает flatness-лимит"
    assert result["model_score"] == 0.9
    assert result["predicted_gender"] == "female"
    assert result["gender_confidence"] == 0.9
    assert result["gender_female_probability"] == 0.9
    assert result["gender_male_probability"] == 0.1
    assert result["flatness"] == 0.4
    assert result["rolloff_hz"] == 3000.0
    assert result["spectrum_variance"] == 2500.0
    assert result["iqr_flatness"] == 0.1
    assert result["formant_flatness"] == 0.2
    assert result["upper_band_ratio"] == 0.1
    assert result["latency_ms"] >= 0.0


@pytest.mark.parametrize(
    ("threshold", "expected_verdict"),
    [(0.4, "bonafide"), (0.39, "spoof")],
)
def test_analyze_verdict_uses_strict_threshold(monkeypatch, threshold, expected_verdict):
    audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
    monkeypatch.setattr(pipeline, "load_audio", lambda path: audio)
    analyzer = make_analyzer(
        segments=[(0.0, 0.1)],
        spectrum_result={
            **DSP_RESULT,
            "flatness": 0.5,
        },
        model_score=0.4,
    )

    result = analyzer.analyze("voice.wav", spoof_threshold=threshold)

    assert result["dsp_reason"] == "ML: базовая оценка"
    assert result["spoof_score"] == 0.4
    assert result["verdict"] == expected_verdict


def test_analyze_propagates_audio_read_error(monkeypatch):
    def fail_load(path):
        raise RuntimeError("cannot read")

    monkeypatch.setattr(pipeline, "load_audio", fail_load)
    analyzer = make_analyzer(segments=[])

    with pytest.raises(RuntimeError, match="cannot read"):
        analyzer.analyze("voice.wav")


def test_build_result_defaults_for_empty_dsp():
    analyzer = Analyzer.__new__(Analyzer)

    result = analyzer._build_result(
        "voice.wav",
        [],
        0.2,
        "reason",
        0.5,
        time.perf_counter(),
    )

    assert result["duration"] == 0.0
    assert result["num_segments"] == 0
    assert result["spoof_score"] == 0.2
    assert result["verdict"] == "bonafide"
    assert result["model_score"] == 0.0
    assert result["predicted_gender"] == "unknown"
    assert result["gender_confidence"] == 0.0
    assert result["gender_female_probability"] == 0.0
    assert result["gender_male_probability"] == 0.0
    for key in (
        "flatness",
        "rolloff_hz",
        "spectrum_variance",
        "iqr_flatness",
        "formant_flatness",
        "upper_band_ratio",
    ):
        assert result[key] == 0.0
