from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

import analyzer.audio as audio_module
from analyzer.audio import SR, SileroVAD, VAD_CONTEXT, VAD_WINDOW, load_audio
from analyzer.constants import SAMPLE_RATE


def test_load_audio_reads_mono_and_keeps_dtype(tmp_path):
    path = tmp_path / "mono.wav"
    data = np.linspace(-0.5, 0.5, SR, dtype=np.float32)
    sf.write(path, data, SR)

    loaded = load_audio(str(path))

    assert loaded.dtype == np.float32
    assert loaded.ndim == 1
    assert len(loaded) == SR
    np.testing.assert_allclose(loaded, data, atol=1e-4)


def test_load_audio_downmixes_stereo(tmp_path):
    path = tmp_path / "stereo.wav"
    left = np.full(SR, 0.8, dtype=np.float32)
    right = np.full(SR, 0.2, dtype=np.float32)
    sf.write(path, np.stack([left, right], axis=1), SR)

    loaded = load_audio(str(path))

    assert loaded.ndim == 1
    np.testing.assert_allclose(loaded, 0.5, atol=1e-4)


def test_load_audio_resamples_to_requested_rate(tmp_path):
    path = tmp_path / "8k.wav"
    source_sr = 8000
    data = np.linspace(-0.5, 0.5, source_sr, dtype=np.float32)
    sf.write(path, data, source_sr)

    loaded = load_audio(str(path), sr=16000)

    assert loaded.dtype == np.float32
    assert abs(len(loaded) - 16000) <= 2


def test_load_audio_falls_back_to_ffmpeg(tmp_path, monkeypatch):
    path = tmp_path / "codec.mp3"
    path.write_bytes(b"fake")
    expected = np.array([0.25, -0.5], dtype="<f4")
    captured = {}

    def fail_sf_read(*args, **kwargs):
        raise RuntimeError("unsupported codec")

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return SimpleNamespace(stdout=expected.tobytes())

    monkeypatch.setattr(audio_module.sf, "read", fail_sf_read)
    monkeypatch.setattr(audio_module.shutil, "which", lambda name: "/fake/ffmpeg")
    monkeypatch.setattr(audio_module.subprocess, "run", fake_run)

    loaded = load_audio(str(path), sr=8000)

    assert loaded.dtype == np.float32
    np.testing.assert_array_equal(loaded, expected)
    command = captured["command"]
    assert command[0] == "/fake/ffmpeg"
    assert str(path) in command
    assert "-ac" in command and command[command.index("-ac") + 1] == "1"
    assert "-ar" in command and command[command.index("-ar") + 1] == "8000"
    assert "aresample=resampler=soxr" in command
    assert captured["kwargs"]["check"] is True


def test_load_audio_fails_clearly_without_ffmpeg(tmp_path, monkeypatch):
    path = tmp_path / "codec.wma"
    path.write_bytes(b"fake")

    monkeypatch.setattr(audio_module.sf, "read", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bad")))
    monkeypatch.setattr(audio_module.shutil, "which", lambda name: None)

    with pytest.raises(RuntimeError, match="ffmpeg не найден"):
        load_audio(str(path))


def test_silero_vad_initializes_cpu_session(monkeypatch):
    created = {}

    def fake_session(model_path, sess_options, providers):
        created["path"] = model_path
        created["options"] = sess_options
        created["providers"] = providers
        return SimpleNamespace(run=None)

    monkeypatch.setattr(audio_module.ort, "InferenceSession", fake_session)

    vad = SileroVAD("vad.onnx")

    assert created["path"] == "vad.onnx"
    assert created["providers"] == ["CPUExecutionProvider"]
    assert created["options"].log_severity_level == 3
    assert created["options"].intra_op_num_threads == 1
    assert created["options"].inter_op_num_threads == 1
    assert vad._input_buf.shape == (1, VAD_CONTEXT + VAD_WINDOW)
    assert vad._sr_tensor.dtype == np.int64
    assert int(vad._sr_tensor) == SAMPLE_RATE


class FakeVadSession:
    def __init__(self, probs):
        self.probs = list(probs)
        self.calls = []

    def run(self, _, feed):
        index = len(self.calls)
        self.calls.append({
            "input": feed["input"].copy(),
            "state": feed["state"].copy(),
            "sr": feed["sr"].copy(),
        })
        prob = np.array([[self.probs[index]]], dtype=np.float32)
        return prob, feed["state"] + 1


def make_vad(probs):
    vad = SileroVAD.__new__(SileroVAD)
    vad.session = FakeVadSession(probs)
    vad._input_buf = np.zeros((1, VAD_CONTEXT + VAD_WINDOW), dtype=np.float32)
    vad._sr_tensor = np.array(SR, dtype=np.int64)
    return vad


def test_speech_segments_returns_empty_for_short_audio():
    vad = make_vad([])

    assert vad.speech_segments(np.zeros(VAD_WINDOW - 1, dtype=np.float32)) == []
    assert vad.session.calls == []


def test_speech_segments_passes_context_and_state():
    probs = [0.1, 0.1, 0.1, 0.1]
    vad = make_vad(probs)
    audio = np.arange(len(probs) * VAD_WINDOW, dtype=np.float32)

    vad.speech_segments(audio)

    assert len(vad.session.calls) == len(probs)
    first = vad.session.calls[0]
    assert np.all(first["input"][0, :VAD_CONTEXT] == 0.0)
    np.testing.assert_array_equal(first["state"], np.zeros((2, 1, 128), dtype=np.float32))
    expected_context = audio[VAD_WINDOW - VAD_CONTEXT : VAD_WINDOW]
    np.testing.assert_array_equal(vad.session.calls[1]["input"][0, :VAD_CONTEXT], expected_context)
    assert int(first["sr"]) == SR


def assert_segments(actual, expected):
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        assert got == pytest.approx(want)


def test_speech_segments_groups_windows_and_handles_open_tail():
    probs = [0.0] + [0.9] * 8 + [0.1] + [0.9] * 8
    vad = make_vad(probs)
    audio = np.zeros(len(probs) * VAD_WINDOW, dtype=np.float32)

    segments = vad.speech_segments(audio)

    assert_segments(segments, [
        (1 * VAD_WINDOW / SR, 9 * VAD_WINDOW / SR),
        (10 * VAD_WINDOW / SR, 18 * VAD_WINDOW / SR),
    ])


def test_speech_segments_filters_short_bursts():
    probs = [0.0, 0.9, 0.9, 0.0]
    vad = make_vad(probs)

    assert vad.speech_segments(np.zeros(len(probs) * VAD_WINDOW, dtype=np.float32)) == []

    short_probs = [0.0, 0.9, 0.9, 0.0]
    vad = make_vad(short_probs)
    segments = vad.speech_segments(
        np.zeros(len(short_probs) * VAD_WINDOW, dtype=np.float32),
        min_speech_ms=50,
    )
    assert_segments(segments, [(1 * VAD_WINDOW / SR, 3 * VAD_WINDOW / SR)])


def test_speech_segments_respects_threshold():
    probs = [0.4] * 8
    audio = np.zeros(len(probs) * VAD_WINDOW, dtype=np.float32)

    assert make_vad(probs).speech_segments(audio, threshold=0.5) == []
    assert_segments(make_vad(probs).speech_segments(audio, threshold=0.3), [
        (0.0, 8 * VAD_WINDOW / SR),
    ])


def test_maybe_append_uses_min_speech_ms():
    segments = []
    SileroVAD._maybe_append(segments, 0, 1, 33)
    assert segments == []
    SileroVAD._maybe_append(segments, 0, 8, 250)
    assert_segments(segments, [(0.0, 8 * VAD_WINDOW / SR)])
