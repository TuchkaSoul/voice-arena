import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from synth import track


def test_track_preserves_order_when_a_preset_repeats(tmp_path, monkeypatch):
    monkeypatch.setattr(track.presets, "load", lambda name: SimpleNamespace(name=name))
    called = []

    class FakeRun:
        def __init__(self, preset, channel, out_dir, run_id, **kwargs):
            self.name, self.output = preset.name, out_dir

        def run(self, phrases):
            called.append(self.name)
            rows = []
            for phrase in phrases:
                path = self.output / f"{phrase.utt_id}.wav"
                i = int(phrase.utt_id[-1])
                sf.write(path, np.full(480, i / 10), track.TRACK_SR, subtype="FLOAT")
                rows.append(SimpleNamespace(utt_id=phrase.utt_id, source_path=path, processed_path=None))
            return {"clean": rows}

    monkeypatch.setattr(track, "SynthRun", FakeRun)
    script = tmp_path / "script.yaml"
    script.write_text("""segments:
  - {text: Начало, preset: quiet, style: calm, pause_after_sec: 0.01}
  - {text: Середина, preset: bright, style: excited, pause_after_sec: 0}
  - {text: Конец, preset: quiet}
""", encoding="utf-8")
    output = tmp_path / "run"
    wav = track.synthesize_track(script, output)
    assert called == ["quiet", "bright"]
    info = json.loads((output / "track.json").read_text())
    assert [row["start_sample"] for row in info["segments"]] == [0, 720, 1200]
    assert [row["text"] for row in info["segments"]] == ["Начало", "Середина", "Конец"]
    waveform, sr = sf.read(wav)
    assert sr == 24000
    assert len(waveform) == 1680
    assert waveform[[240, 960, 1440]] == pytest.approx([.1, .2, .3], abs=.0001)
    assert not waveform[480:720].any()


@pytest.mark.parametrize("line", ["{}", "{text: Hi, preset: abc, pause_after_sec: -1}",
                                  "{text: Hi, preset: abc, style: false}"])
def test_track_rejects_invalid_lines(tmp_path, line):
    script = tmp_path / "script.yaml"
    script.write_text(f"segments: [{line}]")
    with pytest.raises(ValueError, match=r"segments\[1\]"):
        track.load_script(script)


def test_track_uses_processed_audio_and_resamples(tmp_path, monkeypatch):
    import shutil

    if not shutil.which("ffmpeg"):
        pytest.skip("требуется FFmpeg")
    source = tmp_path / "source.wav"
    processed = tmp_path / "processed.wav"
    sf.write(source, np.full(1600, .1), 16000)
    sf.write(processed, np.full(1600, .2), 16000)
    monkeypatch.setattr(track.presets, "load", lambda name: SimpleNamespace(name=name))

    class FakeRun:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, phrases):
            row = SimpleNamespace(utt_id=phrases[0].utt_id, source_path=source,
                                  processed_path=processed)
            return {"clean": [row]}

    monkeypatch.setattr(track, "SynthRun", FakeRun)
    script = tmp_path / "script.yaml"
    script.write_text("segments: [{text: Hi, preset: a, pause_after_sec: 1}]")
    wav = track.synthesize_track(script, tmp_path / "run")
    signal, sr = sf.read(wav)
    assert sr == 24000
    assert len(signal) == 2400
    assert signal[1000] == pytest.approx(.2, abs=.0001)


def test_assemble_crossfade_has_no_silent_gap(tmp_path):
    audio = np.full(1200, .2, dtype=np.float32)
    path = tmp_path / "line.wav"
    sf.write(path, audio, track.TRACK_SR, subtype="FLOAT")
    script = tmp_path / "scene.yaml"
    script.write_text("""segments:
  - {text: First, preset: a, trim_end_sec: 0.01, crossfade_after_sec: 0.01}
  - {text: Second, preset: b, trim_start_sec: 0.02}
""")
    result = track.assemble(track.load_script(script), [path, path], tmp_path)
    signal, _ = sf.read(result)
    timeline = json.loads((tmp_path / "track.json").read_text())["segments"]
    assert len(signal) == 1440
    assert timeline[1]["start_sample"] == 720
    assert timeline[0]["end_sample"] == 960
    assert np.min(signal[720:960]) >= .1999


def test_pause_and_crossfade_are_mutually_exclusive(tmp_path):
    script = tmp_path / "scene.yaml"
    script.write_text("segments: [{text: Hi, preset: a, pause_after_sec: 1, crossfade_after_sec: 1}]")
    with pytest.raises(ValueError, match="паузу или перекрытие"):
        track.load_script(script)
