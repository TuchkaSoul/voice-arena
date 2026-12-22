"""Оценка частоты основного тона (F0) для уточнения пола голоса."""
from __future__ import annotations

import numpy as np

F0_MIN_HZ = 60.0
F0_MAX_HZ = 400.0
FRAME_SECONDS = 0.04
HOP_SECONDS = 0.02
MIN_VOICED_FRAMES = 3
MIN_ENERGY = 0.001
ENERGY_RATIO = 0.15
VOICING_THRESHOLD = 0.35


def estimate_f0(audio: np.ndarray, sr: int) -> float | None:
    samples = np.asarray(audio, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0:
        return None

    samples = samples - np.mean(samples)
    frame_len = int(FRAME_SECONDS * sr)
    hop = int(HOP_SECONDS * sr)
    if frame_len < 2 or samples.size < frame_len:
        return None

    min_lag = max(1, int(sr / F0_MAX_HZ))
    max_lag = min(frame_len - 1, int(sr / F0_MIN_HZ))
    if max_lag <= min_lag:
        return None

    window = np.hanning(frame_len)
    starts = list(range(0, samples.size - frame_len + 1, hop))
    rms = np.array(
        [np.sqrt(np.mean(samples[start : start + frame_len] ** 2)) for start in starts]
    )
    gate = max(MIN_ENERGY, ENERGY_RATIO * float(np.max(rms)))
    nfft = 1 << (2 * frame_len - 1).bit_length()
    values: list[float] = []

    for start, level in zip(starts, rms):
        if level < gate:
            continue

        frame = samples[start : start + frame_len] * window
        spectrum = np.fft.rfft(frame, nfft)
        corr = np.fft.irfft(spectrum * np.conj(spectrum), nfft)[:frame_len]
        if corr[0] <= 0:
            continue

        lags = corr[min_lag : max_lag + 1]
        lag = min_lag + int(np.argmax(lags))
        if corr[lag] / corr[0] < VOICING_THRESHOLD:
            continue

        if 1 <= lag < frame_len - 1:
            denom = corr[lag - 1] - 2.0 * corr[lag] + corr[lag + 1]
            if abs(denom) > 1e-12:
                delta = 0.5 * (corr[lag - 1] - corr[lag + 1]) / denom
                lag += float(np.clip(delta, -0.5, 0.5))

        f0 = sr / lag
        if F0_MIN_HZ <= f0 <= F0_MAX_HZ:
            values.append(f0)

    if len(values) < MIN_VOICED_FRAMES:
        return None
    return float(np.median(values))
