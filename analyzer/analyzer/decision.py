"""Правила объединения оценок Wav2Vec2 и DSP в итоговый вердикт."""
from __future__ import annotations

LOSSY_EXTS = frozenset({".ogg", ".opus"})

ML_ABSOLUTE_THRESHOLD = 0.985
F5_ML_THRESHOLD = 0.97
F5_ROLLOFF_MAX_HZ = 2200.0
F5_VARIANCE_MIN = 3800.0

ROLLOFF_MIN_HZ = 1400.0
UBR_MIN = 0.04
UBR_MODEL_MIN = 0.25

FLATNESS_SHIELD_MIN = 0.30
FLATNESS_SHIELD_MAX = 0.48
IQR_FLATNESS_MIN = 0.08
FORMANT_FLATNESS_MIN = 0.02
FORMANT_FLATNESS_MAX = 0.65

FLATNESS_SMOOTH_MIN = 0.55
FLATNESS_ARTIFACT_MAX = 0.20

FORCED_SPOOF_SCORE = 0.99
DEGRADED_SPOOF_SCORE = 0.95
SHIELD_MARGIN = 0.1

RULE_ML_ABSOLUTE = "ML: оценка ≥ 0.985"
RULE_DSP_DEGRADATION = "DSP: rolloff < 1400 Гц / UBR < 0.04"
RULE_ML_F5_PRIORITY = "ML: F5-синтез (оценка > 0.97)"
RULE_DSP_LOSSY_SHIELD_OFF = "DSP: .ogg/.opus отключает flatness-лимит"
RULE_DSP_DEAD_TRACT_SHIELD_OFF = "DSP: тракт не жив → нет flatness-лимита"
RULE_DSP_FLATNESS_LIMIT = "DSP: flatness-лимит (0.30–0.48)"
RULE_DSP_HF_SMOOTHING = "DSP: flatness > 0.55 — сглаживание"
RULE_DSP_HF_ARTIFACT = "DSP: flatness < 0.20 — шум ВЧ"
RULE_ML_BASE = "ML: базовая оценка"


def decide(
    dsp: dict[str, float],
    model_score: float,
    ext: str,
    threshold: float,
) -> tuple[float, str]:
    flatness = dsp["flatness"]
    rolloff = dsp["rolloff"]
    spec_var = dsp["spec_var"]
    iqr_flat = dsp["iqr_flat"]
    formant_flat = dsp["formant_flat"]
    ubr = dsp["upper_band_ratio"]
    lossy_compressed = ext in LOSSY_EXTS

    if model_score >= ML_ABSOLUTE_THRESHOLD:
        return model_score, RULE_ML_ABSOLUTE

    if rolloff < ROLLOFF_MIN_HZ or (ubr < UBR_MIN and model_score > UBR_MODEL_MIN):
        return max(model_score, DEGRADED_SPOOF_SCORE), RULE_DSP_DEGRADATION

    if FLATNESS_SHIELD_MIN <= flatness <= FLATNESS_SHIELD_MAX:
        vocal_tract_alive = (
            iqr_flat >= IQR_FLATNESS_MIN
            and FORMANT_FLATNESS_MIN <= formant_flat <= FORMANT_FLATNESS_MAX
        )
        shield_allowed = vocal_tract_alive and not lossy_compressed
        is_f5_anomaly = rolloff < F5_ROLLOFF_MAX_HZ and spec_var > F5_VARIANCE_MIN

        if model_score > F5_ML_THRESHOLD and is_f5_anomaly:
            return model_score, RULE_ML_F5_PRIORITY
        if not shield_allowed and model_score >= threshold:
            if lossy_compressed:
                return model_score, RULE_DSP_LOSSY_SHIELD_OFF
            return model_score, RULE_DSP_DEAD_TRACT_SHIELD_OFF
        return max(0.0, min(model_score, threshold - SHIELD_MARGIN)), RULE_DSP_FLATNESS_LIMIT

    if flatness > FLATNESS_SMOOTH_MIN:
        return FORCED_SPOOF_SCORE, RULE_DSP_HF_SMOOTHING

    if flatness < FLATNESS_ARTIFACT_MAX:
        return FORCED_SPOOF_SCORE, RULE_DSP_HF_ARTIFACT

    return model_score, RULE_ML_BASE
