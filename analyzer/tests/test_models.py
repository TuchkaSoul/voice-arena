from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import analyzer.models as models
from analyzer.models import (
    GENDER_MODEL_ID,
    SR,
    Wav2Vec2AntiSpoof,
    Wav2Vec2GenderClassifier,
    _download_file,
    _gender_indices,
    _has_wav2vec2_files,
    _spoof_index,
    ensure_gender_model,
    ensure_silero_vad,
    ensure_wav2vec2,
    fuse_gender_probabilities,
    resolve_device,
)


def test_resolve_device_auto_and_explicit(monkeypatch):
    monkeypatch.setattr(models.torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == torch.device("cpu")
    assert resolve_device(None) == torch.device("cpu")

    monkeypatch.setattr(models.torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == torch.device("cuda")

    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(torch.device("cpu")) == torch.device("cpu")


def test_download_file_reuses_existing_non_empty_file(tmp_path, monkeypatch):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"weights")

    def should_not_download(*args, **kwargs):
        raise AssertionError("urlretrieve must not be called")

    monkeypatch.setattr(models.urllib.request, "urlretrieve", should_not_download)
    assert _download_file(["https://example.invalid"], str(path), "Test") == str(path)


def test_download_file_tries_urls_and_replaces_part_file(tmp_path, monkeypatch):
    path = tmp_path / "nested" / "model.onnx"
    calls = []

    def fake_urlretrieve(url, target):
        calls.append(url)
        if url == "https://bad.invalid":
            raise OSError("network error")
        Path(target).write_bytes(b"payload")

    monkeypatch.setattr(models.urllib.request, "urlretrieve", fake_urlretrieve)

    result = _download_file(
        ["https://bad.invalid", "https://good.invalid"],
        str(path),
        "Test model",
    )

    assert result == str(path)
    assert path.read_bytes() == b"payload"
    assert not Path(str(path) + ".part").exists()
    assert calls == ["https://bad.invalid", "https://good.invalid"]


def test_download_file_fails_after_all_urls(tmp_path, monkeypatch):
    path = tmp_path / "model.onnx"
    monkeypatch.setattr(
        models.urllib.request,
        "urlretrieve",
        lambda url, target: (_ for _ in ()).throw(OSError("down")),
    )

    with pytest.raises(RuntimeError, match="Failed to download Test model"):
        _download_file(["https://one.invalid", "https://two.invalid"], str(path), "Test model")


def test_ensure_silero_vad_uses_known_urls(tmp_path, monkeypatch):
    captured = {}
    path = str(tmp_path / "vad.onnx")

    def fake_download(urls, target, name):
        captured.update(urls=urls, target=target, name=name)
        return target

    monkeypatch.setattr(models, "_download_file", fake_download)

    assert ensure_silero_vad(path) == path
    assert captured["urls"] == models.SILERO_VAD_URLS
    assert captured["target"] == path
    assert captured["name"] == "Silero VAD"


def test_has_wav2vec2_files_requires_config_and_weights(tmp_path):
    model_dir = tmp_path / "model"
    assert not _has_wav2vec2_files(str(model_dir))

    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    assert not _has_wav2vec2_files(str(model_dir))

    (model_dir / "preprocessor_config.json").write_text("{}")
    assert not _has_wav2vec2_files(str(model_dir))

    (model_dir / "pytorch_model.bin").write_bytes(b"weights")
    assert _has_wav2vec2_files(str(model_dir))

    (model_dir / "pytorch_model.bin").unlink()
    (model_dir / "model.safetensors").write_bytes(b"weights")
    assert _has_wav2vec2_files(str(model_dir))


def test_ensure_wav2vec2_skips_download_for_complete_dir(tmp_path, monkeypatch):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
        (model_dir / name).write_bytes(b"x")

    monkeypatch.setattr(
        models,
        "AutoFeatureExtractor",
        SimpleNamespace(from_pretrained=lambda *a, **k: (_ for _ in ()).throw(AssertionError())),
    )
    monkeypatch.setattr(
        models,
        "AutoModelForAudioClassification",
        SimpleNamespace(from_pretrained=lambda *a, **k: (_ for _ in ()).throw(AssertionError())),
    )

    assert ensure_wav2vec2(str(model_dir), "some/model") == str(model_dir)


def test_ensure_wav2vec2_downloads_and_saves(tmp_path, monkeypatch):
    model_dir = tmp_path / "downloaded"
    calls = []

    class FakeFeatureExtractor:
        @classmethod
        def from_pretrained(cls, model_id):
            calls.append(("load_fe", model_id))
            return cls()

        def save_pretrained(self, local_dir):
            calls.append(("save_fe", local_dir))

    class FakeModel:
        @classmethod
        def from_pretrained(cls, model_id):
            calls.append(("load_model", model_id))
            return cls()

        def save_pretrained(self, local_dir):
            calls.append(("save_model", local_dir))

    monkeypatch.setattr(models, "AutoFeatureExtractor", FakeFeatureExtractor)
    monkeypatch.setattr(models, "AutoModelForAudioClassification", FakeModel)

    result = ensure_wav2vec2(str(model_dir), "some/model")

    assert result == str(model_dir)
    assert model_dir.is_dir()
    assert calls == [
        ("load_fe", "some/model"),
        ("load_model", "some/model"),
        ("save_fe", str(model_dir)),
        ("save_model", str(model_dir)),
    ]


@pytest.mark.parametrize(
    ("label2id", "expected"),
    [
        (None, 1),
        ({}, 1),
        ({"real": 0, "fake": 1}, 1),
        ({"real": 0, "spoof": 0}, 0),
        ({"deepfake": 2, "real": 0}, 2),
        ({"spoofed": 3}, 3),
    ],
)
def test_spoof_index_from_config(label2id, expected):
    config = SimpleNamespace(label2id=label2id)
    assert _spoof_index(config) == expected


def test_spoof_index_without_label2id_attribute():
    assert _spoof_index(SimpleNamespace()) == 1


@pytest.mark.parametrize(
    ("device_name", "expected_dtype"),
    [("cpu", torch.float32), ("cuda", torch.float16)],
)
def test_wav2vec2_initialization(monkeypatch, device_name, expected_dtype):
    loaded = {}
    model_instances = []

    class FakeProcessor:
        pass

    class FakeFeatureExtractor:
        @classmethod
        def from_pretrained(cls, model_path):
            loaded["processor_path"] = model_path
            return FakeProcessor()

    class FakeModel:
        def __init__(self):
            self.config = SimpleNamespace(label2id={"real": 0, "fake": 1})
            self.to_kwargs = None
            self.eval_called = False

        def to(self, **kwargs):
            self.to_kwargs = kwargs
            return self

        def eval(self):
            self.eval_called = True
            return self

    class FakeModelClass:
        @classmethod
        def from_pretrained(cls, model_path, torch_dtype=None):
            loaded["model_path"] = model_path
            loaded["torch_dtype"] = torch_dtype
            instance = FakeModel()
            model_instances.append(instance)
            return instance

    monkeypatch.setattr(models, "AutoFeatureExtractor", FakeFeatureExtractor)
    monkeypatch.setattr(models, "AutoModelForAudioClassification", FakeModelClass)
    monkeypatch.setattr(models, "resolve_device", lambda device: torch.device(device_name))

    detector = Wav2Vec2AntiSpoof("local/model", device=device_name)

    assert isinstance(detector.processor, FakeProcessor)
    assert detector.device == torch.device(device_name)
    assert loaded == {
        "processor_path": "local/model",
        "model_path": "local/model",
        "torch_dtype": expected_dtype,
    }
    model = model_instances[0]
    assert model.to_kwargs == {"device": torch.device(device_name), "dtype": expected_dtype}
    assert model.eval_called is True
    assert detector.spoof_idx == 1


def make_detector(logits, spoof_idx=1, input_len=SR * 5):
    calls = []

    class FakeProcessor:
        def __call__(self, chunks, **kwargs):
            calls.append((chunks, kwargs))
            batch = len(chunks)
            return {
                "input_values": torch.zeros(batch, input_len, dtype=torch.float32),
                "attention_mask": torch.ones(batch, input_len, dtype=torch.int64),
            }

    class FakeModel:
        dtype = torch.float32

        def __call__(self, input_values, attention_mask):
            return SimpleNamespace(logits=torch.tensor(logits, dtype=torch.float32))

    detector = Wav2Vec2AntiSpoof.__new__(Wav2Vec2AntiSpoof)
    detector.device = torch.device("cpu")
    detector.model = FakeModel()
    detector.processor = FakeProcessor()
    detector.spoof_idx = spoof_idx
    return detector, calls


def test_predict_returns_zero_for_empty_audio():
    detector, calls = make_detector([[0.0, 0.0]])

    assert detector.predict(np.array([], dtype=np.float32)) == 0.0
    assert calls == []


def test_predict_pads_short_audio_to_one_second():
    detector, calls = make_detector([[0.0, 0.0]], input_len=SR)
    audio = np.zeros(SR // 2, dtype=np.float32)

    score = detector.predict(audio)

    assert score == pytest.approx(0.5, abs=1e-4)
    assert len(calls) == 1
    chunks, kwargs = calls[0]
    assert len(chunks) == 1
    assert len(chunks[0]) == SR
    assert kwargs == {"sampling_rate": SR, "return_tensors": "pt", "padding": True}


def test_predict_uses_configured_spoof_index():
    detector, _ = make_detector([[2.0, 0.0]], spoof_idx=0, input_len=SR)
    expected = torch.softmax(torch.tensor([2.0, 0.0]), dim=-1)[0].item()

    score = detector.predict(np.zeros(SR, dtype=np.float32))

    assert score == pytest.approx(expected, abs=1e-4)


def test_ensure_gender_model_uses_default_id(tmp_path, monkeypatch):
    calls = []

    def fake_ensure(local_dir, model_id, name):
        calls.append((local_dir, model_id, name))
        return local_dir

    monkeypatch.setattr(models, "_ensure_audio_classifier", fake_ensure)

    assert ensure_gender_model(str(tmp_path)) == str(tmp_path)
    assert calls == [(str(tmp_path), GENDER_MODEL_ID, "Gender classifier")]


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (SimpleNamespace(label2id={"female": 0, "male": 1}), (0, 1)),
        (SimpleNamespace(label2id={"male": 0, "female": 1}), (1, 0)),
        (SimpleNamespace(id2label={0: "female", 1: "male"}), (0, 1)),
        (SimpleNamespace(label2id={"woman": 0, "man": 1}), (0, 1)),
    ],
)
def test_gender_indices_from_config(config, expected):
    assert _gender_indices(config) == expected


def test_gender_indices_reject_model_without_gender_labels():
    with pytest.raises(ValueError, match="female.*male"):
        _gender_indices(SimpleNamespace(label2id={"real": 0, "fake": 1}))


@pytest.mark.parametrize(
    ("device_name", "expected_dtype"),
    [("cpu", torch.float32), ("cuda", torch.float16)],
)
def test_gender_classifier_initialization(monkeypatch, device_name, expected_dtype):
    loaded = {}

    class FakeProcessor:
        pass

    class FakeFeatureExtractor:
        @classmethod
        def from_pretrained(cls, model_path):
            loaded["processor_path"] = model_path
            return FakeProcessor()

    class FakeModel:
        def __init__(self):
            self.config = SimpleNamespace(label2id={"female": 1, "male": 0})
            self.to_kwargs = None
            self.eval_called = False

        def to(self, **kwargs):
            self.to_kwargs = kwargs
            return self

        def eval(self):
            self.eval_called = True
            return self

    class FakeModelClass:
        @classmethod
        def from_pretrained(cls, model_path, torch_dtype=None):
            loaded["model_path"] = model_path
            loaded["torch_dtype"] = torch_dtype
            return FakeModel()

    monkeypatch.setattr(models, "AutoFeatureExtractor", FakeFeatureExtractor)
    monkeypatch.setattr(models, "AutoModelForAudioClassification", FakeModelClass)
    monkeypatch.setattr(models, "resolve_device", lambda device: torch.device(device_name))

    classifier = Wav2Vec2GenderClassifier("local/gender-model", device=device_name)

    assert isinstance(classifier.processor, FakeProcessor)
    assert classifier.device == torch.device(device_name)
    assert loaded == {
        "processor_path": "local/gender-model",
        "model_path": "local/gender-model",
        "torch_dtype": expected_dtype,
    }
    assert classifier.model.to_kwargs == {
        "device": torch.device(device_name),
        "dtype": expected_dtype,
    }
    assert classifier.model.eval_called is True
    assert (classifier.female_idx, classifier.male_idx) == (1, 0)


def make_gender_classifier(logits, female_idx=0, male_idx=1, input_len=SR):
    calls = []

    class FakeProcessor:
        def __call__(self, chunks, **kwargs):
            calls.append((chunks, kwargs))
            return {
                "input_values": torch.zeros(len(chunks), input_len, dtype=torch.float32),
                "attention_mask": torch.ones(len(chunks), input_len, dtype=torch.int64),
            }

    class FakeModel:
        dtype = torch.float32

        def __call__(self, input_values, attention_mask):
            return SimpleNamespace(logits=torch.tensor(logits, dtype=torch.float32))

    classifier = Wav2Vec2GenderClassifier.__new__(Wav2Vec2GenderClassifier)
    classifier.device = torch.device("cpu")
    classifier.model = FakeModel()
    classifier.processor = FakeProcessor()
    classifier.female_idx = female_idx
    classifier.male_idx = male_idx
    return classifier, calls


def test_gender_predict_returns_unknown_for_empty_audio():
    classifier, calls = make_gender_classifier([[0.0, 0.0]])

    result = classifier.predict(np.array([], dtype=np.float32))

    assert result == {
        "label": "unknown",
        "confidence": 0.0,
        "female": 0.0,
        "male": 0.0,
    }
    assert calls == []


def test_gender_predict_returns_label_and_probabilities():
    classifier, calls = make_gender_classifier([[2.0, 0.0]])
    probs = torch.softmax(torch.tensor([2.0, 0.0]), dim=-1)

    result = classifier.predict(np.zeros(SR, dtype=np.float32))

    assert result["label"] == "female"
    assert result["confidence"] == pytest.approx(probs[0].item(), abs=1e-4)
    assert result["female"] == pytest.approx(probs[0].item(), abs=1e-4)
    assert result["male"] == pytest.approx(probs[1].item(), abs=1e-4)
    chunks, kwargs = calls[0]
    assert len(chunks) == 1
    assert len(chunks[0]) == SR
    assert kwargs == {"sampling_rate": SR, "return_tensors": "pt"}


def test_gender_predict_pads_short_audio_to_one_second():
    classifier, calls = make_gender_classifier([[0.0, 2.0]])
    audio = np.zeros(SR // 2, dtype=np.float32)

    result = classifier.predict(audio)

    assert result["label"] == "male"
    chunks, _ = calls[0]
    assert len(chunks[0]) == SR
    assert np.all(chunks[0][len(audio):] == 0)


def test_gender_predict_uses_configured_label_indices():
    classifier, _ = make_gender_classifier([[2.0, 0.0]], female_idx=1, male_idx=0)
    probs = torch.softmax(torch.tensor([2.0, 0.0]), dim=-1)

    result = classifier.predict(np.zeros(SR, dtype=np.float32))

    assert result["label"] == "male"
    assert result["confidence"] == pytest.approx(probs[0].item(), abs=1e-4)
    assert result["female"] == pytest.approx(probs[1].item(), abs=1e-4)


def test_fuse_gender_probabilities_without_pitch_is_identity():
    female, male = fuse_gender_probabilities(0.3, 0.7)
    assert female == pytest.approx(0.3, abs=1e-6)
    assert male == pytest.approx(0.7, abs=1e-6)


def test_fuse_gender_probabilities_uses_pitch_when_model_uncertain():
    female, male = fuse_gender_probabilities(0.45, 0.55, 242.0)
    assert female > 0.9
    assert female + male == pytest.approx(1.0, abs=1e-6)


def test_fuse_gender_probabilities_keeps_confident_male_prediction():
    female, male = fuse_gender_probabilities(0.06, 0.94, 174.0)
    assert male > 0.9
    assert female + male == pytest.approx(1.0, abs=1e-6)


def test_gender_predict_applies_pitch_fusion(monkeypatch):
    classifier, _ = make_gender_classifier([[0.0, 0.1]])
    monkeypatch.setattr(models, "estimate_f0", lambda audio, sr: 242.0)

    result = classifier.predict(np.zeros(SR, dtype=np.float32))

    assert result["label"] == "female"
    assert result["confidence"] > 0.9
    assert result["female"] + result["male"] == pytest.approx(1.0, abs=1e-6)
