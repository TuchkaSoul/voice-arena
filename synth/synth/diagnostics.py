"""Offline audio measurements and headless rendering."""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path

import numpy as np
import soundfile as sf

from synth.processing import validate_audio
from synth.quality import diagnostics


@dataclass(frozen=True)
class Track:
    audio: np.ndarray
    sr: int
    summary: dict
    loudness: np.ndarray
    pause_spans: np.ndarray

    @classmethod
    def read(cls, path: Path, generation_sec: float | None = None) -> Track:
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        validate_audio(audio, sr)
        mono = audio.mean(axis=1)
        summary = diagnostics(mono, sr)
        summary.update(file=str(path), channels=audio.shape[1],
                       peak=float(np.max(np.abs(audio))),
                       overload_fraction=float(np.mean(np.abs(audio) > 1)),
                       rail_fraction=float(np.mean(np.abs(audio) >= .999)))
        width = max(1, round(0.02 * sr))
        starts = np.arange(0, len(audio), width)
        ends = np.minimum(starts + width, len(audio))
        frame_energy = np.add.reduceat(np.mean(audio.astype(np.float64) ** 2, axis=1), starts)
        levels = 10 * np.log10(np.maximum(frame_energy / (ends - starts), 1e-12))
        quiet = levels < -45
        transitions = np.diff(np.r_[False, quiet, False].astype(np.int8))
        spans = np.column_stack((starts[transitions[:-1] == 1], ends[transitions[1:] == -1])) / sr
        lengths = spans[:, 1] - spans[:, 0]
        spans = spans[lengths >= 0.1 - 1e-9]
        lengths = spans[:, 1] - spans[:, 0]
        summary.update(
            pause_threshold_dbfs=-45, pause_min_sec=0.1, pause_count=len(spans),
            pause_total_sec=float(lengths.sum()), pause_durations_sec=lengths.tolist(),
            pause_spans_sec=spans.tolist(),
        )
        if generation_sec is not None:
            if not isfinite(generation_sec) or generation_sec < 0:
                raise ValueError("время генерации должно быть конечным числом ≥ 0")
            summary.update(generation_sec=generation_sec, generation_rtf=generation_sec * sr / len(audio))
        return cls(mono, sr, summary, levels, spans)


def _draw(axes, track: Track, label: str, librosa) -> None:
    audio, sr = track.audio, track.sr
    axes[0].plot(np.arange(len(audio)) / sr, audio, linewidth=.6)
    for start, end in track.pause_spans:
        axes[0].axvspan(start, end, color="tab:orange", alpha=.2)
    axes[0].set(title=f"{label} · Осциллограмма", ylabel="Амплитуда")

    fft_size = 1024
    hop = 256
    padded = np.pad(audio, (0, max(0, fft_size - len(audio))))
    power = np.abs(librosa.stft(padded, n_fft=fft_size, hop_length=hop)) ** 2
    mel = librosa.feature.melspectrogram(S=power, sr=sr, n_fft=fft_size, n_mels=40)
    span = (0, len(padded) / sr, 0, sr / 2)
    spectrogram = librosa.power_to_db(power, ref=float(power.max()) or 1.0)
    mel_db = librosa.power_to_db(mel, ref=float(mel.max()) or 1.0)
    axes[1].imshow(spectrogram, origin="lower", aspect="auto", extent=span, vmin=-80, vmax=0)
    axes[1].set(title="Спектрограмма · дБ относительно максимума", ylabel="Гц")
    axes[2].imshow(mel_db, origin="lower", aspect="auto",
                   extent=(0, len(padded) / sr, 0, mel.shape[0]), vmin=-80, vmax=0)
    axes[2].set(title="Mel-спектрограмма · дБ относительно максимума", ylabel="Mel-полоса")

    if sr >= 2000 and len(audio) / sr >= 0.1 and np.max(np.abs(audio)) > 0:
        pitch_audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        f0, _, _ = librosa.pyin(pitch_audio, fmin=65, fmax=500, sr=16000,
                                frame_length=1024, hop_length=160)
        times = np.arange(len(f0)) * .01
        axes[3].plot(times, f0, ".", markersize=2)
        if not np.isfinite(f0).any():
            axes[3].text(.5, .5, "Нет надёжных оценок F0", transform=axes[3].transAxes, ha="center")
    else:
        axes[3].text(.5, .5, "Недостаточно данных для F0", transform=axes[3].transAxes, ha="center")
    axes[3].set(title="Контур F0", ylabel="Гц", ylim=(60, 505))

    bins = np.arange(-120, max(7, int(np.ceil(track.loudness.max())) + 6), 3)
    axes[4].hist(track.loudness, bins=bins)
    axes[4].set(title="Распределение громкости по окнам 20 мс",
                xlabel="RMS, дБFS", ylabel="Окна")
    lengths = track.pause_spans[:, 1] - track.pause_spans[:, 0]
    if lengths.size:
        axes[5].hist(lengths, bins="auto")
    else:
        axes[5].text(.5, .5, "Нет пауз ≥ 0,1 с", transform=axes[5].transAxes, ha="center")
    axes[5].set(title="Распределение длительности пауз", xlabel="Длительность, с", ylabel="Паузы")
    for ax in axes[:4]:
        ax.set(xlabel="Время, с", xlim=(0, len(audio) / sr))


def write_report(
    source: Path, output: Path, processed: Path | None = None,
    *, generation_sec: float | None = None,
) -> dict:
    """Write audio.json and audio.png for one recording or a matched pair."""
    try:
        import librosa
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise ValueError("для диагностики установите зависимости requirements-diagnostics.txt") from exc

    tracks = {"source": Track.read(source, generation_sec)}
    if processed is not None:
        tracks["processed"] = Track.read(processed)
    summary = {key: track.summary for key, track in tracks.items()}
    labels = {"source": "Исходная запись", "processed": "Обработанная запись"}
    figure = Figure(figsize=(7 * len(tracks), 15), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(6, len(tracks), squeeze=False)
    for index, (key, track) in enumerate(tracks.items()):
        _draw(axes[:, index], track, labels[key], librosa)

    peak = max(1.0, *(track.summary["peak"] for track in tracks.values()))
    for ax in axes[0]:
        ax.set_ylim(-peak * 1.05, peak * 1.05)

    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / "audio.png", dpi=120)
    (output / "audio.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary
