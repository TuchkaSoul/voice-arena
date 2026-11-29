from types import SimpleNamespace

import numpy as np
import pytest

from synth.engines.piper import PiperEngine


def test_piper_inserts_pause_only_between_sentences(monkeypatch):
    engine = PiperEngine({"sentence_pause_sec": 0.15})
    monkeypatch.setattr(engine, "ensure_loaded", lambda: None)
    monkeypatch.setattr(engine, "_syn_config", lambda: None)
    chunk = SimpleNamespace(audio_float_array=np.ones(100, dtype=np.float32), sample_rate=16000)
    engine._voice = SimpleNamespace(synthesize=lambda _: iter([chunk, chunk]))

    result = engine.say("Первая фраза. Вторая фраза.")
    assert result.sr == 16000
    np.testing.assert_array_equal(result.audio, np.r_[np.ones(100), np.zeros(2400), np.ones(100)])


@pytest.mark.parametrize("pause", [True, "0.1", -1, 2.01, float("nan")])
def test_piper_rejects_invalid_pause(pause):
    with pytest.raises(ValueError, match="sentence_pause_sec"):
        PiperEngine({"sentence_pause_sec": pause})
