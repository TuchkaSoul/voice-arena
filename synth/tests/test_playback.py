import json
import shutil

import numpy as np
import pytest
import soundfile as sf

from synth.playback import audit, measure_playback


def test_playback_measures_dropouts_and_edges():
    sr = 16000
    audio = np.full(sr, 0.1, dtype=np.float32)
    audio[3200:4800] = 0
    audio[6400:8000] = 0.0001
    audio[-1] = 0.5
    result = measure_playback(audio, sr)
    assert result["exact_zero_runs_sec"] == [[0.2, 0.3]]
    assert result["quiet_runs_sec"] == [[0.2, 0.3], [0.4, 0.5]]
    assert result["last_edge_peak"] == 0.5
    assert result["large_jump_count"] == 1


@pytest.mark.skipif(not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")),
                    reason="требуются FFmpeg и ffprobe")
def test_playback_round_trip(tmp_path):
    src = tmp_path / "input.wav"
    sr = 22050
    signal = 0.15 * np.sin(2 * np.pi * 200 * np.arange(sr) / sr)
    sf.write(src, signal, sr)
    out = tmp_path / "report"
    result = audit(src, src, out)
    assert json.loads((out / "playback.json").read_text(encoding="utf-8")) == result
    assert result["source"]["decoded_sample_rate"] == sr
    assert result["normalized"]["codec"] == "pcm_f32le"
    assert result["normalized"]["decoded_sample_rate"] == 16000
    for channel, codec in {"clean": "pcm_s16le", "mp3_64": "mp3", "opus_24k": "opus"}.items():
        assert result[channel]["codec"] == codec
        # MP3 can retain encoder priming/padding depending on the FFmpeg build.
        tolerance = .075 if codec == "mp3" else 1 / 16000
        assert result[channel]["delta_from_normalized_sec"] == pytest.approx(0, abs=tolerance)
    assert result["control_48k_stereo"]["decoded_channels"] == 2
    assert result["control_48k_stereo"]["decoded_sample_rate"] == 48000
