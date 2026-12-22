from analyzer.decision import decide


def dsp(**overrides):
    values = {
        "flatness": 0.50,
        "rolloff": 3000.0,
        "spec_var": 2500.0,
        "iqr_flat": 0.10,
        "formant_flat": 0.20,
        "upper_band_ratio": 0.10,
    }
    values.update(overrides)
    return values


def test_ml_absolute_priority():
    score, reason = decide(dsp(flatness=0.99), 0.99, ".wav", 0.5)
    assert score == 0.99
    assert reason == "ML: оценка ≥ 0.985"


def test_low_rolloff_forces_spoof():
    score, reason = decide(dsp(rolloff=1000.0), 0.10, ".wav", 0.5)
    assert score == 0.95
    assert reason == "DSP: rolloff < 1400 Гц / UBR < 0.04"


def test_low_upper_band_ratio_with_ml_signal():
    score, reason = decide(dsp(upper_band_ratio=0.01), 0.30, ".wav", 0.5)
    assert score == 0.95
    assert reason == "DSP: rolloff < 1400 Гц / UBR < 0.04"


def test_flatness_shield_limits_score():
    score, reason = decide(dsp(flatness=0.40), 0.90, ".wav", 0.5)
    assert score == 0.40
    assert reason == "DSP: flatness-лимит (0.30–0.48)"


def test_lossy_codec_closes_shield():
    score, reason = decide(dsp(flatness=0.40), 0.90, ".ogg", 0.5)
    assert score == 0.90
    assert reason == "DSP: .ogg/.opus отключает flatness-лимит"


def test_f5_anomaly_keeps_ml_score():
    score, reason = decide(
        dsp(flatness=0.40, rolloff=2000.0, spec_var=4000.0),
        0.98,
        ".wav",
        0.5,
    )
    assert score == 0.98
    assert reason == "ML: F5-синтез (оценка > 0.97)"


def test_high_flatness_is_smoothing_artifact():
    score, reason = decide(dsp(flatness=0.60), 0.10, ".wav", 0.5)
    assert score == 0.99
    assert reason == "DSP: flatness > 0.55 — сглаживание"


def test_low_flatness_is_artifact():
    score, reason = decide(dsp(flatness=0.10), 0.10, ".wav", 0.5)
    assert score == 0.99
    assert reason == "DSP: flatness < 0.20 — шум ВЧ"


def test_default_uses_model_score():
    score, reason = decide(dsp(flatness=0.50), 0.42, ".wav", 0.5)
    assert score == 0.42
    assert reason == "ML: базовая оценка"


def test_ml_absolute_threshold_is_inclusive():
    score, reason = decide(dsp(flatness=0.99), 0.985, ".wav", 0.5)
    assert score == 0.985
    assert reason == "ML: оценка ≥ 0.985"


def test_low_upper_band_ratio_with_weak_ml_score_is_ignored():
    score, reason = decide(dsp(upper_band_ratio=0.01, flatness=0.50), 0.25, ".wav", 0.5)
    assert score == 0.25
    assert reason == "ML: базовая оценка"


def test_flatness_shield_requires_alive_vocal_tract():
    dead_iqr = dsp(flatness=0.40, iqr_flat=0.01)
    score, reason = decide(dead_iqr, 0.90, ".wav", 0.5)
    assert score == 0.90
    assert reason == "DSP: тракт не жив → нет flatness-лимита"

    dead_formant = dsp(flatness=0.40, formant_flat=0.80)
    score, reason = decide(dead_formant, 0.90, ".wav", 0.5)
    assert score == 0.90
    assert reason == "DSP: тракт не жив → нет flatness-лимита"


def test_flatness_shield_clamps_score_to_zero():
    score, reason = decide(dsp(flatness=0.40), 0.02, ".wav", 0.05)
    assert score == 0.0
    assert reason == "DSP: flatness-лимит (0.30–0.48)"


def test_flatness_shield_boundaries_are_inclusive():
    for flatness in (0.30, 0.48):
        score, reason = decide(dsp(flatness=flatness), 0.90, ".wav", 0.5)
        assert score == 0.40
        assert reason == "DSP: flatness-лимит (0.30–0.48)"


def test_f5_anomaly_requires_score_above_threshold_and_both_features():
    score, reason = decide(
        dsp(flatness=0.40, rolloff=2000.0, spec_var=4000.0),
        0.97,
        ".wav",
        0.5,
    )
    assert score == 0.40
    assert reason == "DSP: flatness-лимит (0.30–0.48)"

    score, reason = decide(
        dsp(flatness=0.40, rolloff=3000.0, spec_var=4000.0),
        0.98,
        ".wav",
        0.5,
    )
    assert score == 0.40
    assert reason == "DSP: flatness-лимит (0.30–0.48)"

    score, reason = decide(
        dsp(flatness=0.40, rolloff=2000.0, spec_var=3000.0),
        0.98,
        ".wav",
        0.5,
    )
    assert score == 0.40
    assert reason == "DSP: flatness-лимит (0.30–0.48)"


def test_opus_is_treated_as_lossy_codec():
    score, reason = decide(dsp(flatness=0.40), 0.90, ".opus", 0.5)
    assert score == 0.90
    assert reason == "DSP: .ogg/.opus отключает flatness-лимит"


def test_flatness_regions_above_shield():
    score, reason = decide(dsp(flatness=0.49), 0.42, ".wav", 0.5)
    assert score == 0.42
    assert reason == "ML: базовая оценка"

    score, reason = decide(dsp(flatness=0.55), 0.42, ".wav", 0.5)
    assert score == 0.42
    assert reason == "ML: базовая оценка"

    score, reason = decide(dsp(flatness=0.20), 0.42, ".wav", 0.5)
    assert score == 0.42
    assert reason == "ML: базовая оценка"
