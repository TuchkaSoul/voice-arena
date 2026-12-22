from __future__ import annotations

import os
import time

import numpy as np

from analyzer.audio import SileroVAD, load_audio
from analyzer.constants import SAMPLE_RATE
from analyzer.decision import decide
from analyzer.dsp import SpectrumAnalyzer
from analyzer.models import (
    GENDER_MODEL_ID,
    Wav2Vec2AntiSpoof,
    Wav2Vec2GenderClassifier,
    ensure_gender_model,
    ensure_silero_vad,
    ensure_wav2vec2,
    resolve_device,
)

MAX_SPEECH_SECONDS = 15
MIN_SEGMENT_SAMPLES = 512
REASON_NO_SPEECH = "VAD: речь не найдена"
REASON_INSUFFICIENT_SPEECH = "VAD: речь слишком короткая"


class Analyzer:
    def __init__(
        self,
        vad_path: str = "models/silero_vad.onnx",
        model_path: str = "models/wav2vec2-deepfake-voice-detector",
        model_id: str = "garystafford/wav2vec2-deepfake-voice-detector",
        gender_model_path: str = "models/wav2vec2-gender-classifier",
        gender_model_id: str = GENDER_MODEL_ID,
        device: str = "auto",
    ):
        self.device = resolve_device(device)

        actual_vad_path = ensure_silero_vad(vad_path)
        actual_w2v2_path = ensure_wav2vec2(model_path, model_id)
        actual_gender_path = ensure_gender_model(gender_model_path, gender_model_id)

        self.vad = SileroVAD(actual_vad_path)
        self.detector = Wav2Vec2AntiSpoof(model_path=actual_w2v2_path, device=self.device)
        self.gender = Wav2Vec2GenderClassifier(model_path=actual_gender_path, device=self.device)
        self.spectrum = SpectrumAnalyzer(self.device)

    @staticmethod
    def _collect_speech(
        audio: np.ndarray,
        segments: list[tuple[float, float]],
    ) -> tuple[np.ndarray | None, str]:
        if not segments:
            return None, REASON_NO_SPEECH

        max_samples = SAMPLE_RATE * MAX_SPEECH_SECONDS
        valid_chunks = []
        collected = 0
        for start, end in segments:
            start_idx, end_idx = int(start * SAMPLE_RATE), int(end * SAMPLE_RATE)
            seg_len = end_idx - start_idx
            if seg_len < MIN_SEGMENT_SAMPLES:
                continue
            need = max_samples - collected
            chunk = audio[start_idx : start_idx + min(seg_len, need)]
            valid_chunks.append(chunk)
            collected += len(chunk)
            if collected >= max_samples:
                break

        if not valid_chunks:
            return None, REASON_INSUFFICIENT_SPEECH

        return np.concatenate(valid_chunks), ""

    def analyze(self, path: str, spoof_threshold: float = 0.5) -> dict:
        t0 = time.perf_counter()

        audio = load_audio(path)
        segments = self.vad.speech_segments(audio)

        speech_audio, reason = self._collect_speech(audio, segments)
        if speech_audio is None:
            return self._build_result(path, segments, 0.0, reason, spoof_threshold, t0)

        dsp = self.spectrum.analyze(speech_audio)
        model_score = self.detector.predict(speech_audio)
        gender = self.gender.predict(speech_audio)
        final_score, reason = decide(
            dsp,
            model_score,
            os.path.splitext(path)[1].lower(),
            spoof_threshold,
        )

        return self._build_result(
            path,
            segments,
            final_score,
            reason,
            spoof_threshold,
            t0,
            model_score=model_score,
            dsp=dsp,
            gender=gender,
        )

    def _build_result(
        self,
        path: str,
        segments: list[tuple[float, float]],
        spoof_score: float,
        reason: str,
        threshold: float,
        t0: float,
        model_score: float = 0.0,
        dsp: dict[str, float] | None = None,
        gender: dict[str, float | str] | None = None,
    ) -> dict:
        d = dsp or {}
        g = gender or {}
        return {
            "file": path,
            "duration": sum(e - s for s, e in segments) if segments else 0.0,
            "num_segments": len(segments),
            "spoof_score": spoof_score,
            "verdict": "spoof" if spoof_score > threshold else "bonafide",
            "dsp_reason": reason,
            "latency_ms": (time.perf_counter() - t0) * 1000,
            "model_score": model_score,
            "predicted_gender": g.get("label", "unknown"),
            "gender_confidence": g.get("confidence", 0.0),
            "gender_female_probability": g.get("female", 0.0),
            "gender_male_probability": g.get("male", 0.0),
            "flatness": d.get("flatness", 0.0),
            "rolloff_hz": d.get("rolloff", 0.0),
            "spectrum_variance": d.get("spec_var", 0.0),
            "iqr_flatness": d.get("iqr_flat", 0.0),
            "formant_flatness": d.get("formant_flat", 0.0),
            "upper_band_ratio": d.get("upper_band_ratio", 0.0),
        }
