"""Inspect decoded audio at each stage of the playback path."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from synth import channel
from synth.ffmpeg import ffmpeg_path
from synth.processing import validate_audio


def _runs(mask: np.ndarray, sr: int, min_sec: float) -> list[list[float]]:
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return [[start / sr, end / sr] for start, end in zip(edges[::2], edges[1::2])
            if (end - start) / sr >= min_sec]


def measure_playback(audio: np.ndarray, sr: int) -> dict:
    signal = validate_audio(audio, sr)
    if signal.ndim == 1:
        signal = signal[:, None]
    width = max(1, round(.02 * sr))
    starts = np.arange(0, len(signal), width)
    ends = np.minimum(starts + width, len(signal))
    samples = signal.astype(np.float64)
    power = np.mean(samples ** 2, axis=1)
    rms = np.sqrt(np.add.reduceat(power, starts) / (ends - starts))
    quiet_edges = np.flatnonzero(np.diff(np.r_[False, rms < 10 ** (-55 / 20), False].astype(np.int8)))
    quiet = [[starts[start] / sr, ends[end - 1] / sr]
             for start, end in zip(quiet_edges[::2], quiet_edges[1::2])
             if (ends[end - 1] - starts[start]) / sr >= .06]
    active = np.flatnonzero(rms >= 10 ** (-45 / 20))
    jumps = np.max(np.abs(np.diff(samples, axis=0)), axis=1)
    max_jump = float(jumps.max()) if len(jumps) else 0.0
    # Candidate discontinuities for listening, not a click classifier.
    candidates = np.flatnonzero(jumps >= .25)
    jump_count = len(candidates)
    if jump_count > 20:
        candidates = candidates[np.argpartition(jumps[candidates], -20)[-20:]]
    strongest = np.sort(candidates)
    return {
        "decoded_sample_rate": sr,
        "decoded_channels": signal.shape[1],
        "frames": len(signal),
        "duration_sec": len(signal) / sr,
        "exact_zero_runs_sec": _runs(np.all(signal == 0, axis=1), sr, .02),
        "quiet_runs_sec": quiet,
        "first_active_sec": starts[active[0]] / sr if len(active) else None,
        "last_active_sec": ends[active[-1]] / sr if len(active) else None,
        "first_edge_peak": float(np.max(np.abs(signal[:max(1, round(.005 * sr))]))),
        "last_edge_peak": float(np.max(np.abs(signal[-max(1, round(.005 * sr)):]))),
        "max_sample_jump": max_jump,
        "large_jump_count": jump_count,
        "large_jump_candidates_sec": [(int(index) + 1) / sr for index in strongest],
        "peak": float(np.max(np.abs(signal))),
        "rms_dbfs": float(10 * np.log10(max(float(power.mean()), 1e-12))),
        "rail_fraction": float(np.mean(np.abs(signal) >= .999)),
    }


def inspect_file(path: Path) -> dict:
    probe = shutil.which("ffprobe")
    if probe is None:
        raise channel.FfmpegMissing("ffprobe не найден в PATH")
    data = _run([probe, "-v", "error", "-select_streams", "a:0", "-show_streams",
                 "-show_format", "-of", "json", str(path)])
    metadata = json.loads(data)
    if not metadata.get("streams"):
        raise ValueError(f"нет аудиодорожки: {path}")
    stream = metadata["streams"][0]
    sr, channels = int(stream["sample_rate"]), int(stream["channels"])
    decoded = _run([ffmpeg_path(), "-nostdin", "-v", "error", "-xerror", "-i", str(path),
                    "-map", "0:a:0", "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1"])
    audio = np.frombuffer(decoded, dtype="<f4").reshape(-1, channels)
    return {
        "path": str(path),
        "codec": stream["codec_name"],
        "container": metadata["format"]["format_name"],
        "header_duration_sec": stream.get("duration", metadata["format"].get("duration")),
        **measure_playback(audio, sr),
    }


def _run(args: list[str]) -> bytes:
    result = subprocess.run(args, capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip())
    return result.stdout


def audit(source: Path, processed: Path, output: Path) -> dict:
    """Round-trip standard channels and inspect the source, intermediate and decoded files."""
    report = {"source": inspect_file(source), "processed": inspect_file(processed)}
    output.mkdir(parents=True, exist_ok=False)
    normalized = output / "normalized.wav"
    # Use the same common filters as the production channels, with a float
    # PCM intermediate so changes from the final encoders stay observable.
    common = channel.common_audio_args()
    _run([ffmpeg_path(), "-nostdin", "-v", "error", "-xerror", "-i", str(processed),
          *common, "-c:a", "pcm_f32le", str(normalized)])
    report["normalized"] = inspect_file(normalized)
    for name in ("clean", "mp3_64", "opus_24k"):
        encoded = channel.apply(processed, output, name, name)
        stage = inspect_file(encoded)
        stage["delta_from_normalized_sec"] = stage["duration_sec"] - report["normalized"]["duration_sec"]
        report[name] = stage
    control = output / "control_48k_stereo.wav"
    _run([ffmpeg_path(), "-nostdin", "-v", "error", "-xerror", "-i", report["clean"]["path"],
          "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(control)])
    report["control_48k_stereo"] = inspect_file(control)
    (output / "playback.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    return report
