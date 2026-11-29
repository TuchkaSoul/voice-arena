import shutil

import numpy as np
import pytest

from synth.processing import apply_effects, parse_effects


def tone(sr):
    return (0.2 * np.sin(2 * np.pi * 440 * np.arange(sr * 2) / sr)).astype(np.float32)


def dominant(audio, sr):
    return np.argmax(abs(np.fft.rfft(audio))) * sr / len(audio)


@pytest.mark.parametrize("spec", [None, {}, [{"type": "missing"}],
    [{"type": "tempo", "enabled": "false"}], [{"type": "tempo", "params": {"rate": 0}}],
    [{"type": "normalize", "params": {"lufs": float("inf")}}],
    [{"type": "pitch", "params": {"unknown": 1}}]])
def test_invalid_effect_configs(spec):
    with pytest.raises(ValueError, match="processing"):
        parse_effects(spec)


@pytest.mark.parametrize("audio, sr", [(np.array([]), 16000), (np.array([np.nan]), 16000),
    (np.array([1]), 16000), (np.ones((2, 0)), 16000), (np.ones(8), 0)])
def test_invalid_audio(audio, sr):
    with pytest.raises(ValueError, match="float-сигнал"):
        apply_effects(audio, sr, ())


def test_disabled_effect_preserves_stereo():
    audio = np.stack([tone(16000), tone(16000)], axis=1)
    effects = parse_effects([{"type": "pitch", "enabled": False}])
    np.testing.assert_array_equal(apply_effects(audio, 16000, effects), audio)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="требуется FFmpeg")
@pytest.mark.parametrize("sr", [16000, 44100])
def test_tempo_and_sequential_effects(sr):
    audio = tone(sr)
    effects = parse_effects([{"type": "tempo", "params": {"rate": 1.25}},
                             {"type": "lowpass", "params": {"frequency": 150}}])
    result = apply_effects(np.stack([audio, audio], axis=1), sr, effects)
    assert result.shape[1] == 2 and result.dtype == np.float32
    assert len(result) / sr == pytest.approx(1.6, abs=0.06)
    assert dominant(result[:, 0], sr) == pytest.approx(440, abs=2)
    assert np.std(result) < np.std(audio) / 3


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="требуется FFmpeg")
@pytest.mark.parametrize("name, params", [
    ("normalize", {"lufs": -26}), ("compressor", {"threshold_db": -34}), ("highpass", {"frequency": 800}),
    ("equalizer", {"frequency": 440, "gain_db": -10}),
])
def test_level_effects(name, params):
    audio = tone(16000)
    result = apply_effects(audio, 16000, parse_effects([{"type": name, "params": params}]))
    assert result.shape == audio.shape
    assert np.std(result) != pytest.approx(np.std(audio), abs=0.01)


def test_pitch():
    import subprocess
    if not shutil.which("ffmpeg"):
        pytest.skip("требуется FFmpeg")
    filters = subprocess.check_output(["ffmpeg", "-hide_banner", "-filters"], text=True)
    if "rubberband" not in filters:
        pytest.skip("требуется фильтр rubberband")
    sr = 22050
    audio = tone(sr)
    result = apply_effects(audio, sr, parse_effects([{"type": "pitch", "params": {"semitones": 3}}]))
    assert len(result) / sr == pytest.approx(2, abs=0.1)
    assert dominant(result, sr) == pytest.approx(440 * 2 ** (3 / 12), abs=3)


def test_cutoff_must_be_below_nyquist():
    chain = parse_effects([{"type": "lowpass", "params": {"frequency": 8000}}])
    with pytest.raises(ValueError, match=r"processing\[1\].*8000"):
        apply_effects(tone(16000), 16000, chain)


def test_preset_compatibility_and_validation(tmp_path):
    from synth.presets import load

    directory = tmp_path / "presets" / "open"
    directory.mkdir(parents=True)
    path = directory / "sample.yaml"
    path.write_text("engine: piper\n", encoding="utf-8")
    assert load("sample", tmp_path).processing == ()
    path.write_text("engine: piper\nprocessing: [{type: tempo, enabled: false}]\n", encoding="utf-8")
    assert not load("sample", tmp_path).processing[0].enabled
    path.write_text("engine: piper\nprocessing: [{type: tempo, params: {rate: 0}}]\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"sample.yaml: processing\[1\].*tempo.rate"):
        load("sample", tmp_path)


def test_preset_reports_invalid_yaml(tmp_path):
    from synth.presets import load

    directory = tmp_path / "presets" / "open"
    directory.mkdir(parents=True)
    (directory / "sample.yaml").write_text("engine: [", encoding="utf-8")
    with pytest.raises(ValueError, match="sample.yaml: некорректный YAML"):
        load("sample", tmp_path)
