"""Ordered, engine-independent voice processing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from numbers import Real
import subprocess

import numpy as np

from synth.channel import ffmpeg_path


@dataclass(frozen=True)
class Effect:
    name: str
    params: dict[str, float]
    enabled: bool = True

    def describe(self) -> dict:
        return {"type": self.name, "enabled": self.enabled, "params": dict(self.params)}


@dataclass(frozen=True)
class Parameter:
    default: float
    minimum: float
    maximum: float

    def validate(self, value: object) -> float:
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not self.minimum <= value <= self.maximum or not isfinite(value)):
            raise ValueError(f"ожидается число от {self.minimum} до {self.maximum}")
        return float(value)


@dataclass(frozen=True)
class Processor:
    description: str
    parameters: dict[str, Parameter]
    filter_spec: Callable[[dict[str, float]], str]
    frequency_parameter: str | None = None

    def apply(self, audio: np.ndarray, sr: int, params: dict[str, float]) -> np.ndarray:
        if self.frequency_parameter and params[self.frequency_parameter] >= sr / 2:
            raise ValueError(f"{self.frequency_parameter} должна быть ниже {sr / 2:g} Гц")
        channels = audio.shape[1] if audio.ndim == 2 else 1
        result = subprocess.run(
            [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-f", "f32le",
             "-ar", str(sr), "-ac", str(channels), "-i", "pipe:0", "-af",
             self.filter_spec(params), "-ar", str(sr), "-ac", str(channels), "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1"],
            input=audio.astype("<f4", copy=False).tobytes(), capture_output=True,
        )
        if result.returncode:
            raise ValueError(result.stderr.decode(errors="replace").strip())
        samples = np.frombuffer(result.stdout, dtype="<f4")
        return samples.reshape(-1, channels) if audio.ndim == 2 else samples


P = Parameter
PROCESSORS = {
    "pitch": Processor("Высота тона в полутонах, длительность сохраняется",
                       {"semitones": P(0, -12, 12)},
                       lambda p: f"rubberband=pitch={2 ** (p['semitones'] / 12)}:formant=preserved"),
    "tempo": Processor("Темп с сохранением высоты тона", {"rate": P(1, 0.5, 2)},
                       lambda p: f"atempo={p['rate']}"),
    "equalizer": Processor("Пиковый эквалайзер",
                           {"frequency": P(1000, 20, 24000), "width": P(1, 0.1, 5),
                            "gain_db": P(0, -24, 24)},
                           lambda p: f"equalizer=f={p['frequency']}:t=o:w={p['width']}:g={p['gain_db']}",
                           "frequency"),
    "highpass": Processor("Фильтр высоких частот", {"frequency": P(80, 20, 24000)},
                          lambda p: f"highpass=f={p['frequency']}", "frequency"),
    "lowpass": Processor("Фильтр низких частот", {"frequency": P(6000, 20, 24000)},
                         lambda p: f"lowpass=f={p['frequency']}", "frequency"),
    "compressor": Processor("Динамическая компрессия",
                            {"threshold_db": P(-18, -60, 0), "ratio": P(3, 1, 20),
                             "attack_ms": P(10, 0.01, 1000), "release_ms": P(100, 0.01, 5000)},
                            lambda p: f"acompressor=threshold={10 ** (p['threshold_db'] / 20)}:"
                            f"ratio={p['ratio']}:attack={p['attack_ms']}:release={p['release_ms']}"),
    "normalize": Processor("Нормализация интегральной громкости EBU R128",
                           {"lufs": P(-18, -40, -10), "true_peak_db": P(-1.5, -9, 0)},
                           lambda p: f"loudnorm=I={p['lufs']}:TP={p['true_peak_db']}:LRA=7"),
}


def parse_effects(data: object) -> tuple[Effect, ...]:
    if not isinstance(data, list):
        raise ValueError("processing: ожидается список эффектов")
    effects = []
    for index, entry in enumerate(data, 1):
        try:
            effects.append(_parse_effect(entry))
        except ValueError as exc:
            raise ValueError(f"processing[{index}]: {exc}") from exc
    return tuple(effects)


def _parse_effect(entry: object) -> Effect:
    if not isinstance(entry, dict) or set(entry) - {"type", "enabled", "params"}:
        raise ValueError("ожидаются поля type, enabled и params")
    name = entry.get("type")
    if not isinstance(name, str) or name not in PROCESSORS:
        raise ValueError(f"неизвестный эффект {name!r}")
    enabled = entry.get("enabled", True)
    params = entry.get("params", {})
    if not isinstance(enabled, bool) or not isinstance(params, dict):
        raise ValueError("enabled должен быть логическим значением, params — словарём")
    schema = PROCESSORS[name].parameters
    if params.keys() - schema.keys():
        raise ValueError(f"{name}: неизвестные параметры {params.keys() - schema.keys()}")
    validated = {}
    for key, parameter in schema.items():
        try:
            validated[key] = parameter.validate(params.get(key, parameter.default))
        except ValueError as exc:
            raise ValueError(f"{name}.{key}: {exc}") from exc
    return Effect(name, validated, enabled)


def validate_audio(audio: np.ndarray, sr: int) -> np.ndarray:
    signal = np.asarray(audio)
    if (isinstance(sr, bool) or not isinstance(sr, (int, np.integer)) or sr <= 0
            or signal.ndim not in (1, 2) or not signal.size
            or not np.issubdtype(signal.dtype, np.floating) or not np.isfinite(signal).all()):
        raise ValueError("ожидался непустой конечный float-сигнал и целая частота > 0")
    with np.errstate(over="ignore"):
        signal = signal.astype(np.float32, copy=False)
    if not np.isfinite(signal).all():
        raise ValueError("амплитуда сигнала вне диапазона float32")
    return signal


def apply_effects(audio: np.ndarray, sr: int, effects: tuple[Effect, ...]) -> np.ndarray:
    """Apply each enabled effect in order, preserving sample rate and channels."""
    signal = validate_audio(audio, sr)
    for index, effect in enumerate(effects, 1):
        if effect.enabled:
            try:
                signal = validate_audio(PROCESSORS[effect.name].apply(signal, sr, effect.params), sr)
            except ValueError as exc:
                raise ValueError(f"processing[{index}] ({effect.name}): {exc}") from exc
    return signal
