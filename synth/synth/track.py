"""Synthesize and assemble a track from independently directed lines."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import numpy as np
import soundfile as sf
import yaml

from synth import presets
from synth.corpus import Phrase
from synth.ffmpeg import ffmpeg_path
from synth.manifest import sha256_file
from synth.pipeline import SynthRun
from synth.processing import Parameter, validate_audio

TRACK_SR = 24000
PAUSE = Parameter(default=0.25, minimum=0, maximum=10)


@dataclass(frozen=True)
class Line:
    text: str
    preset: str
    style: str
    pause_after_sec: float
    trim_start_sec: float = 0
    trim_end_sec: float = 0
    crossfade_after_sec: float = 0


def load_script(path: Path) -> list[Line]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: некорректный YAML: {exc}") from exc
    if not isinstance(data, dict) or set(data) != {"segments"}:
        raise ValueError("сценарий должен содержать поле segments")
    segments = data["segments"]
    if not isinstance(segments, list) or not segments:
        raise ValueError("segments: нужен непустой список реплик")
    return [_parse_line(index, row) for index, row in enumerate(segments, 1)]


def _parse_line(index: int, row: object) -> Line:
    try:
        fields = {"text", "preset", "style", "pause_after_sec", "crossfade_after_sec",
                  "trim_start_sec", "trim_end_sec"}
        if not isinstance(row, dict) or set(row) - fields:
            raise ValueError(f"допустимые поля: {', '.join(sorted(fields))}")
        text, preset, style = row.get("text"), row.get("preset"), row.get("style", "")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("поле text должно содержать текст реплики")
        if not isinstance(preset, str) or not preset.strip() or Path(preset).name != preset:
            raise ValueError("поле preset должно содержать имя пресета")
        if not isinstance(style, str):
            raise ValueError("поле style должно содержать подпись подачи")
        overlap = PAUSE.validate(row.get("crossfade_after_sec", 0))
        pause = PAUSE.validate(row.get("pause_after_sec", 0 if overlap else PAUSE.default))
        if pause and overlap:
            raise ValueError("для перехода задайте паузу или перекрытие")
        return Line(text.strip(), preset, style, pause,
                    PAUSE.validate(row.get("trim_start_sec", 0)),
                    PAUSE.validate(row.get("trim_end_sec", 0)), overlap)
    except ValueError as exc:
        raise ValueError(f"segments[{index}]: {exc}") from exc


def _read_mono(path: Path) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    audio = validate_audio(audio, sr)
    if audio.ndim != 1:
        raise ValueError(f"{path}: ожидался моно-WAV")
    if sr == TRACK_SR:
        return audio.copy()
    result = subprocess.run(
        [ffmpeg_path(), "-nostdin", "-v", "error", "-i", str(path), "-ar",
         str(TRACK_SR), "-f", "f32le", "-c:a", "pcm_f32le", "pipe:1"],
        capture_output=True,
    )
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip())
    return validate_audio(np.frombuffer(result.stdout, dtype="<f4"), TRACK_SR).copy()


def assemble(lines: list[Line], files: list[Path], output: Path) -> Path:
    """Join line audio in script order and save sample-accurate timing."""
    if not lines or len(lines) != len(files):
        raise ValueError("нужен один аудиофайл на каждую реплику")
    chunks, timeline = [], []
    position = incoming = 0
    for index, (line, path) in enumerate(zip(lines, files)):
        audio = _read_mono(path)
        trim_start = round(line.trim_start_sec * TRACK_SR)
        trim_end = round(line.trim_end_sec * TRACK_SR)
        audio = audio[trim_start:len(audio) - trim_end]
        if not len(audio):
            raise ValueError(f"реплика {index + 1}: обрезка удаляет весь сигнал")
        final = index == len(lines) - 1
        outgoing = 0 if final else round(line.crossfade_after_sec * TRACK_SR)
        pause = 0 if final else round(line.pause_after_sec * TRACK_SR)
        if outgoing and pause:
            raise ValueError(f"реплика {index + 1}: для перехода задайте паузу или перекрытие")
        if incoming + outgoing >= len(audio):
            raise ValueError(f"реплика {index + 1}: перекрытие слишком длинное")
        fade = min(round(.008 * TRACK_SR), len(audio) // 2)
        if fade:
            ramp = np.linspace(0, 1, fade, dtype=np.float32)
            if not incoming:
                audio[:fade] *= ramp
            if not outgoing:
                audio[-fade:] *= ramp[::-1]
        if incoming:
            angle = np.linspace(0, np.pi / 2, incoming, dtype=np.float32)
            chunks[-1][-incoming:] *= np.cos(angle)
            chunks[-1][-incoming:] += audio[:incoming] * np.sin(angle)
        start = position - incoming
        end = start + len(audio)
        timeline.append({
            "text": line.text, "preset": line.preset, "style": line.style,
            "start_sample": start, "end_sample": end, "pause_samples": pause,
            "trim_start_samples": trim_start, "trim_end_samples": trim_end,
            "crossfade_after_samples": outgoing,
            "source": str(path), "source_sha256": sha256_file(path),
        })
        chunks.append(audio[incoming:])
        if pause:
            chunks.append(np.zeros(pause, dtype=np.float32))
        position = end + pause
        incoming = outgoing

    waveform = np.concatenate(chunks)
    peak = float(np.max(np.abs(waveform)))
    gain = min(1.0, 0.999 / peak) if peak else 1.0
    wav = output / "track.wav"
    sf.write(wav, waveform * gain, TRACK_SR, subtype="PCM_16")
    (output / "track.json").write_text(json.dumps({
        "sample_rate": TRACK_SR, "frames": len(waveform), "gain": gain,
        "sha256": sha256_file(wav), "segments": timeline,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return wav


def synthesize_track(script: Path, output: Path, *, seed: int = 1337) -> Path:
    lines = load_script(script)
    grouped: dict[str, list[Phrase]] = defaultdict(list)
    order = []
    for index, line in enumerate(lines, 1):
        utt_id = f"line{index:04d}"
        order.append(utt_id)
        grouped[line.preset].append(Phrase(utt_id, line.text))
    configured = {name: presets.load(name) for name in grouped}
    preset_names = {preset.name for preset in configured.values()}
    if len(preset_names) != len(configured):
        raise ValueError("пресеты сценария должны иметь уникальные значения name")
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, phrases in grouped.items():
        run = SynthRun(configured[name], "clean", output, "segments", seed=seed, keep_source=True)
        rows = run.run(phrases)["clean"]
        for row in rows:
            path = row.processed_path or row.source_path
            if path is None:
                raise ValueError(f"нет WAV для реплики {row.utt_id}")
            files[row.utt_id] = Path(path)
    return assemble(lines, [files[utt_id] for utt_id in order], output)
