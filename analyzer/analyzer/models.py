import math
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from analyzer.constants import SAMPLE_RATE
from analyzer.pitch import estimate_f0

SR = SAMPLE_RATE
ort.set_default_logger_severity(3)

SILERO_VAD_URLS = [
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
    "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx",
]

MODEL_CONFIG_FILES = ("config.json", "preprocessor_config.json")
MODEL_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin", "model.onnx")
SPOOF_LABELS = ("fake", "spoof", "deepfake", "spoofed")
GENDER_MODEL_ID = "empiriolabsai/speaker-gender"
GENDER_LABEL_ALIASES = {
    "female": ("female", "f", "woman", "женский"),
    "male": ("male", "m", "man", "мужской"),
}
F0_FEMALE_MEAN_HZ = 205.0
F0_FEMALE_STD_HZ = 35.0
F0_MALE_MEAN_HZ = 120.0
F0_MALE_STD_HZ = 30.0
F0_LOGIT_WEIGHT = 0.6
F0_UNCERTAINTY_FULL = 0.30


def resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _download_file(urls: list[str], path: str, name: str) -> str:
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    print(f"[*] Downloading {name} to '{path}'...", file=sys.stderr)

    for url in urls:
        try:
            tmp_path = path + ".part"
            urllib.request.urlretrieve(url, tmp_path)
            os.replace(tmp_path, path)
            return path
        except Exception as e:
            print(f"[!] Failed {url}: {e}", file=sys.stderr)
    raise RuntimeError(f"Failed to download {name}")


def ensure_silero_vad(path: str) -> str:
    return _download_file(SILERO_VAD_URLS, path, "Silero VAD")


def _has_wav2vec2_files(local_dir: str) -> bool:
    directory = Path(local_dir)
    if not directory.is_dir():
        return False
    has_config = all((directory / name).is_file() for name in MODEL_CONFIG_FILES)
    has_weights = any((directory / name).is_file() for name in MODEL_WEIGHT_FILES)
    return has_config and has_weights


def _ensure_audio_classifier(local_dir: str, model_id: str, name: str) -> str:
    if _has_wav2vec2_files(local_dir):
        return local_dir
    os.makedirs(local_dir, exist_ok=True)
    print(f"[*] Downloading {name} '{model_id}' to '{local_dir}'...", file=sys.stderr)
    fe = AutoFeatureExtractor.from_pretrained(model_id)
    model = AutoModelForAudioClassification.from_pretrained(model_id)
    fe.save_pretrained(local_dir)
    model.save_pretrained(local_dir)
    return local_dir


def ensure_wav2vec2(local_dir: str, model_id: str) -> str:
    return _ensure_audio_classifier(local_dir, model_id, "Wav2Vec2")


def ensure_gender_model(local_dir: str, model_id: str = GENDER_MODEL_ID) -> str:
    return _ensure_audio_classifier(local_dir, model_id, "Gender classifier")


def _spoof_index(config) -> int:
    label2id = getattr(config, "label2id", None) or {}
    for label in SPOOF_LABELS:
        if label in label2id:
            return int(label2id[label])
    return 1


def _label_index(config, aliases: tuple[str, ...]) -> int | None:
    label2id = getattr(config, "label2id", None) or {}
    normalized = {str(label).lower(): int(index) for label, index in label2id.items()}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]

    id2label = getattr(config, "id2label", None) or {}
    normalized = {str(label).lower(): int(index) for index, label in id2label.items()}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    return None


def _gender_indices(config) -> tuple[int, int]:
    female = _label_index(config, GENDER_LABEL_ALIASES["female"])
    male = _label_index(config, GENDER_LABEL_ALIASES["male"])
    if female is None or male is None:
        raise ValueError("gender model must expose 'female' and 'male' labels")
    return female, male


def _gaussian_log_density(value: float, mean: float, std: float) -> float:
    z = (value - mean) / std
    return -math.log(std) - 0.5 * z * z


def _f0_log_odds(f0: float) -> float:
    female = _gaussian_log_density(f0, F0_FEMALE_MEAN_HZ, F0_FEMALE_STD_HZ)
    male = _gaussian_log_density(f0, F0_MALE_MEAN_HZ, F0_MALE_STD_HZ)
    return female - male


def fuse_gender_probabilities(
    female: float,
    male: float,
    f0_hz: float | None = None,
) -> tuple[float, float]:
    total = female + male
    if total > 0:
        female /= total
        male /= total
    female = max(float(female), 1e-9)
    male = max(float(male), 1e-9)

    logit = math.log(female) - math.log(male)
    if f0_hz is not None and f0_hz > 0:
        confidence = max(female, male)
        weight = F0_LOGIT_WEIGHT * min(
            1.0, (1.0 - confidence) / F0_UNCERTAINTY_FULL
        )
        logit += weight * _f0_log_odds(f0_hz)

    logit = max(-20.0, min(20.0, logit))
    fused_female = 1.0 / (1.0 + math.exp(-logit))
    return fused_female, 1.0 - fused_female


class Wav2Vec2AntiSpoof:
    def __init__(self, model_path: str, device: str | torch.device | None = None):
        self.device = resolve_device(device)

        self.processor = AutoFeatureExtractor.from_pretrained(model_path)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModelForAudioClassification.from_pretrained(
            model_path, torch_dtype=dtype
        ).to(device=self.device, dtype=dtype)
        self.model.eval()
        self.spoof_idx = _spoof_index(self.model.config)

    @torch.inference_mode()
    def predict(self, audio: np.ndarray) -> float:
        chunk_samples = SR * 5
        chunks = []
        weights = []

        for i in range(0, len(audio), chunk_samples):
            chunk = audio[i : i + chunk_samples]
            valid_len = len(chunk)
            if valid_len < SR:
                chunk = np.pad(chunk, (0, SR - valid_len), "constant")
            chunks.append(chunk)
            weights.append(valid_len)

        if not chunks:
            return 0.0

        inputs = self.processor(chunks, sampling_rate=SR, return_tensors="pt", padding=True)
        inputs = {
            k: v.to(self.device, dtype=self.model.dtype) if v.dtype.is_floating_point else v.to(self.device)
            for k, v in inputs.items()
        }

        outputs = self.model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        scores = probs[:, self.spoof_idx].cpu().tolist()

        return float(np.average(scores, weights=weights)) if scores else 0.0


class Wav2Vec2GenderClassifier:
    def __init__(self, model_path: str, device: str | torch.device | None = None):
        self.device = resolve_device(device)

        self.processor = AutoFeatureExtractor.from_pretrained(model_path)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModelForAudioClassification.from_pretrained(
            model_path, torch_dtype=dtype
        ).to(device=self.device, dtype=dtype)
        self.model.eval()
        self.female_idx, self.male_idx = _gender_indices(self.model.config)

    @torch.inference_mode()
    def predict(self, audio: np.ndarray) -> dict[str, float | str]:
        if len(audio) == 0:
            return {
                "label": "unknown",
                "confidence": 0.0,
                "female": 0.0,
                "male": 0.0,
            }

        if len(audio) < SR:
            audio = np.pad(audio, (0, SR - len(audio)))

        inputs = self.processor([audio], sampling_rate=SR, return_tensors="pt")
        inputs = {
            k: v.to(self.device, dtype=self.model.dtype) if v.dtype.is_floating_point else v.to(self.device)
            for k, v in inputs.items()
        }

        outputs = self.model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
        female = float(probs[self.female_idx].item())
        male = float(probs[self.male_idx].item())
        female, male = fuse_gender_probabilities(
            female, male, estimate_f0(audio, SR)
        )
        if female >= male:
            label, confidence = "female", female
        else:
            label, confidence = "male", male

        return {
            "label": label,
            "confidence": confidence,
            "female": female,
            "male": male,
        }
