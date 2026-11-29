import json

import numpy as np
import pytest
import soundfile as sf

from synth.diagnostics import Track, write_report


def test_pause_clipping_and_rtf(tmp_path):
    sr = 16000
    source = tmp_path / "source.wav"
    signal = np.ones((sr, 2), dtype=np.float32) * 0.1
    signal[:sr // 5] = 0
    signal[0, 0] = 1.1
    sf.write(source, signal, sr, subtype="FLOAT")
    report = Track.read(source, generation_sec=0.5).summary
    assert report["channels"] == 2
    assert report["overload_fraction"] == 1 / (2 * sr)
    assert report["pause_count"] == 1
    assert report["pause_total_sec"] == pytest.approx(0.18)
    assert report["generation_rtf"] == 0.5


def test_short_audio_and_invalid_generation_time(tmp_path):
    source = tmp_path / "short.wav"
    sf.write(source, np.zeros(4), 8000)
    assert Track.read(source).summary["pause_count"] == 0
    with pytest.raises(ValueError, match="время генерации"):
        Track.read(source, generation_sec=float("nan"))


def test_headless_pair_report(tmp_path):
    pytest.importorskip("librosa")
    pytest.importorskip("matplotlib")
    source = tmp_path / "source.wav"
    processed = tmp_path / "processed.wav"
    sr = 8000
    audio = 0.2 * np.sin(2 * np.pi * 200 * np.arange(sr // 2) / sr)
    sf.write(source, audio, sr)
    sf.write(processed, audio * 0.5, sr)
    output = tmp_path / "report"
    report = write_report(source, output, processed)
    assert report["processed"]["rms_dbfs"] < report["source"]["rms_dbfs"]
    assert json.loads((output / "audio.json").read_text(encoding="utf-8")) == report
    assert (output / "audio.png").read_bytes().startswith(b"\x89PNG")
