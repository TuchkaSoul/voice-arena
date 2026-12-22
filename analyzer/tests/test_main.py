import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import main
from provenance import sha256_file


def make_args(**overrides):
    values = {
        "audio_dir": "audio",
        "recursive": False,
        "threshold": 0.5,
        "jsonl": None,
        "manifest": None,
        "manifest_root": ".",
        "device": "auto",
        "vad_path": "models/silero_vad.onnx",
        "model_path": "models/wav2vec2-deepfake-voice-detector",
        "model_id": "garystafford/wav2vec2-deepfake-voice-detector",
        "gender_model_path": "models/wav2vec2-gender-classifier",
        "gender_model_id": "empiriolabsai/speaker-gender",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_parse_args_defaults(monkeypatch):
    monkeypatch.setattr(main.sys, "argv", ["main.py"])

    args = main.parse_args()

    assert args.audio_dir == "audio"
    assert args.recursive is False
    assert args.threshold == 0.5
    assert args.jsonl is None
    assert args.manifest is None
    assert args.manifest_root == "."
    assert args.device == "auto"
    assert args.gender_model_path == "models/wav2vec2-gender-classifier"
    assert args.gender_model_id == "empiriolabsai/speaker-gender"


def test_parse_args_reads_options(monkeypatch):
    monkeypatch.setattr(
        main.sys,
        "argv",
        [
            "main.py",
            "clips",
            "--recursive",
            "--threshold",
            "0.7",
            "--jsonl",
            "results/out.jsonl",
            "--manifest",
            "a.jsonl",
            "b.jsonl",
            "--manifest-root",
            "/data",
            "--device",
            "cpu",
            "--vad-path",
            "v.onnx",
            "--model-path",
            "m",
            "--model-id",
            "id",
            "--gender-model-path",
            "gm",
            "--gender-model-id",
            "gid",
        ],
    )

    args = main.parse_args()

    assert args.audio_dir == "clips"
    assert args.recursive is True
    assert args.threshold == 0.7
    assert args.jsonl == "results/out.jsonl"
    assert args.manifest == ["a.jsonl", "b.jsonl"]
    assert args.manifest_root == "/data"
    assert args.device == "cpu"
    assert args.vad_path == "v.onnx"
    assert args.model_path == "m"
    assert args.model_id == "id"
    assert args.gender_model_path == "gm"
    assert args.gender_model_id == "gid"


def test_collect_files_non_recursive_and_recursive(tmp_path):
    audio_dir = tmp_path / "audio"
    (audio_dir / "sub").mkdir(parents=True)
    (audio_dir / "a.wav").write_bytes(b"a")
    (audio_dir / "b.MP3").write_bytes(b"b")
    (audio_dir / "c.txt").write_bytes(b"c")
    (audio_dir / "sub" / "d.flac").write_bytes(b"d")

    flat = main.collect_files(str(audio_dir), recursive=False)
    recursive = main.collect_files(str(audio_dir), recursive=True)

    assert {Path(p).name for p in flat} == {"a.wav", "b.MP3"}
    assert {Path(p).name for p in recursive} == {"a.wav", "b.MP3", "d.flac"}
    assert main.collect_files(str(tmp_path / "missing"), recursive=False) == []


def test_collect_manifest_files_resolves_relative_and_absolute(tmp_path):
    file_a = tmp_path / "a.wav"
    file_b = tmp_path / "nested" / "b.wav"
    file_b.parent.mkdir()
    file_a.write_bytes(b"a")
    file_b.write_bytes(b"b")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "\n"
        + json.dumps({"path": "a.wav"})
        + "\n"
        + json.dumps({"path": str(file_b)})
        + "\n",
        encoding="utf-8",
    )

    files = main.collect_manifest_files([str(manifest)], str(tmp_path))

    assert files == [str(file_a.resolve()), str(file_b.resolve())]


def test_collect_manifest_files_rejects_duplicates_and_missing(tmp_path):
    file_a = tmp_path / "a.wav"
    file_a.write_bytes(b"a")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({"path": "a.wav"}) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="повторяется"):
        main.collect_manifest_files([str(manifest), str(manifest)], str(tmp_path))

    missing_manifest = tmp_path / "missing.jsonl"
    missing_manifest.write_text(json.dumps({"path": "missing.wav"}) + "\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        main.collect_manifest_files([str(missing_manifest)], str(tmp_path))

    bad_manifest = tmp_path / "bad.jsonl"
    bad_manifest.write_text(json.dumps({"other": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(KeyError):
        main.collect_manifest_files([str(bad_manifest)], str(tmp_path))


class FakeModel:
    dtype = "torch.float32"
    config = SimpleNamespace(
        _attn_implementation="eager",
        id2label={"0": "real", "1": "fake"},
    )


class FakeDetector:
    def __init__(self):
        self.model = FakeModel()
        self.spoof_idx = 1


class FakeGenderModel:
    dtype = "torch.float32"
    config = SimpleNamespace(id2label={"0": "female", "1": "male"})


class FakeGenderClassifier:
    def __init__(self):
        self.model = FakeGenderModel()


class FakeAnalyzer:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.device = "cpu"
        self.detector = FakeDetector()
        self.gender = FakeGenderClassifier()
        self.analyzed = []
        FakeAnalyzer.instances.append(self)

    def analyze(self, path, spoof_threshold=0.5):
        self.analyzed.append((path, spoof_threshold))
        if "bad" in Path(path).name:
            raise RuntimeError("boom")
        return {
            "file": path,
            "duration": 1.0,
            "num_segments": 1,
            "spoof_score": 0.2,
            "verdict": "bonafide",
            "dsp_reason": "ML: базовая оценка",
            "latency_ms": 1.0,
            "model_score": 0.2,
            "predicted_gender": "female",
            "gender_confidence": 0.9,
            "gender_female_probability": 0.9,
            "gender_male_probability": 0.1,
            "flatness": 0.5,
            "rolloff_hz": 3000.0,
            "spectrum_variance": 2500.0,
            "iqr_flatness": 0.1,
            "formant_flatness": 0.2,
            "upper_band_ratio": 0.1,
        }


@pytest.fixture(autouse=True)
def reset_fake_analyzer():
    FakeAnalyzer.instances = []
    yield
    FakeAnalyzer.instances = []


def test_main_reports_no_files(tmp_path, monkeypatch, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(main, "parse_args", lambda: make_args(audio_dir=str(empty)))

    code = main.main()
    captured = capsys.readouterr()

    assert code == 0
    assert "No audio files found" in captured.err


def test_main_reports_invalid_manifest(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        main,
        "parse_args",
        lambda: make_args(
            manifest=[str(tmp_path / "missing.jsonl")],
            manifest_root=str(tmp_path),
        ),
    )

    code = main.main()
    captured = capsys.readouterr()

    assert code == 2
    assert "Invalid manifest" in captured.err


def test_main_reports_initialization_error(tmp_path, monkeypatch, capsys):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    (audio_dir / "a.wav").write_bytes(b"a")

    def fail_analyzer(**kwargs):
        raise RuntimeError("init fail")

    monkeypatch.setattr(main, "parse_args", lambda: make_args(audio_dir=str(audio_dir)))
    monkeypatch.setattr(main, "Analyzer", fail_analyzer)

    code = main.main()
    captured = capsys.readouterr()

    assert code == 2
    assert "Initialization error: init fail" in captured.err


def test_main_analyzes_files_without_jsonl(tmp_path, monkeypatch, capsys):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    good = audio_dir / "good.wav"
    good.write_bytes(b"audio-data")
    monkeypatch.setattr(
        main,
        "parse_args",
        lambda: make_args(audio_dir=str(audio_dir), threshold=0.6),
    )
    monkeypatch.setattr(main, "Analyzer", FakeAnalyzer)

    code = main.main()
    captured = capsys.readouterr()

    assert code == 0
    assert "good.wav" in captured.out
    assert "ЖИВОЙ" in captured.out
    assert "ЖЕН" in captured.out
    assert "ИТОГО: 1" in captured.out
    assert "Inference device: CPU" in captured.err
    assert "Found 1 file(s)" in captured.err
    assert "Scanning directory" in captured.err
    instance = FakeAnalyzer.instances[0]
    assert instance.kwargs == {
        "vad_path": "models/silero_vad.onnx",
        "model_path": "models/wav2vec2-deepfake-voice-detector",
        "model_id": "garystafford/wav2vec2-deepfake-voice-detector",
        "gender_model_path": "models/wav2vec2-gender-classifier",
        "gender_model_id": "empiriolabsai/speaker-gender",
        "device": "auto",
    }
    assert instance.analyzed == [(str(good), 0.6)]


def test_main_reads_manifest_and_reports_manifest_count(tmp_path, monkeypatch, capsys):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    good = audio_dir / "good.wav"
    good.write_bytes(b"audio-data")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({"path": "audio/good.wav"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        main,
        "parse_args",
        lambda: make_args(
            audio_dir=str(tmp_path / "unused"),
            manifest=[str(manifest)],
            manifest_root=str(tmp_path),
        ),
    )
    monkeypatch.setattr(main, "Analyzer", FakeAnalyzer)

    code = main.main()
    captured = capsys.readouterr()

    assert code == 0
    assert "Reading 1 manifest(s)" in captured.err
    assert FakeAnalyzer.instances[0].analyzed == [(str(good.resolve()), 0.5)]


def test_main_records_errors_and_writes_jsonl_and_metadata(tmp_path, monkeypatch, capsys):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    good = audio_dir / "good.wav"
    bad = audio_dir / "bad.wav"
    good.write_bytes(b"audio-data")
    bad.write_bytes(b"bad-data")
    output = tmp_path / "results" / "analysis.jsonl"
    provenance_calls = []

    def fake_collect(model_path, vad_path, gender_model_path=None):
        provenance_calls.append((model_path, vad_path, gender_model_path))
        return {"schema": "test-provenance"}

    monkeypatch.setattr(
        main,
        "parse_args",
        lambda: make_args(
            audio_dir=str(audio_dir),
            jsonl=str(output),
            threshold=0.7,
            vad_path="vad.onnx",
            model_path="model-dir",
            gender_model_path="gender-model-dir",
        ),
    )
    monkeypatch.setattr(main, "Analyzer", FakeAnalyzer)
    monkeypatch.setattr(main, "collect_provenance", fake_collect)

    code = main.main()
    captured = capsys.readouterr()

    assert code == 0
    assert "Error analyzing" in captured.out
    assert "Run metadata:" in captured.err
    assert provenance_calls == [(Path("model-dir"), Path("vad.onnx"), Path("gender-model-dir"))]

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    by_name = {Path(row["file"]).name: row for row in rows}
    good_row = by_name["good.wav"]
    assert good_row["file"] == os.path.abspath(str(good))
    assert good_row["audio_sha256"] == hashlib.sha256(b"audio-data").hexdigest()
    assert good_row["verdict"] == "bonafide"
    assert good_row["spoof_score"] == 0.2
    bad_row = by_name["bad.wav"]
    assert bad_row["file"] == os.path.abspath(str(bad))
    assert bad_row["error"] == "boom"
    assert "audio_sha256" not in bad_row

    metadata_path = Path(str(output) + ".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["schema"] == "test-provenance"
    assert metadata["threshold"] == 0.7
    assert metadata["device"] == "cpu"
    assert metadata["model_dtype"] == "torch.float32"
    assert metadata["spoof_idx"] == 1
    assert metadata["attention_implementation"] == "eager"
    assert metadata["id2label"] == {"0": "real", "1": "fake"}
    assert metadata["gender_model_path"] == "gender-model-dir"
    assert metadata["gender_model_id"] == "empiriolabsai/speaker-gender"
    assert metadata["gender_model_dtype"] == "torch.float32"
    assert metadata["gender_id2label"] == {"0": "female", "1": "male"}
    assert metadata["results_sha256"] == sha256_file(output)
    assert metadata["files"] == 2
    assert metadata["errors"] == 1
    assert set(FakeAnalyzer.instances[0].analyzed) == {
        (str(good), 0.7),
        (str(bad), 0.7),
    }
