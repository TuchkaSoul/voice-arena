import hashlib
import json
from pathlib import Path

import provenance
from provenance import collect, fingerprint, sha256_file


def test_hash_is_for_file_bytes_and_changes_after_edit(tmp_path):
    path = tmp_path / "audio.wav"
    path.write_bytes(b"old recording")
    assert sha256_file(path) == hashlib.sha256(b"old recording").hexdigest()
    path.write_bytes(b"new recording")
    assert sha256_file(path) != hashlib.sha256(b"old recording").hexdigest()


def test_fingerprint_contains_resolved_path_size_and_hash(tmp_path):
    path = tmp_path / "file.bin"
    path.write_bytes(b"12345")

    result = fingerprint(path)

    assert result == {
        "path": str(path.resolve()),
        "size": 5,
        "sha256": hashlib.sha256(b"12345").hexdigest(),
    }


def test_model_and_vad_fingerprints_can_be_compared_without_loading_models(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    weights = model_dir / "model.safetensors"
    weights.write_bytes(b"test weights")
    (model_dir / "config.json").write_text(json.dumps({"id2label": {"0": "real", "1": "fake"}}))
    (model_dir / "unrelated.txt").write_text("not a model file")
    vad = tmp_path / "vad.onnx"
    vad.write_bytes(b"vad")

    first = collect(model_dir, vad)
    assert first["schema"] == "voice-arena/analyzer-provenance@1"
    assert {Path(row["path"]).name for row in first["model_files"]} == {"config.json", "model.safetensors"}
    assert first["vad"]["sha256"] == hashlib.sha256(b"vad").hexdigest()
    assert "torch" in first["versions"] and "transformers" in first["versions"]
    assert "librosa" not in first["versions"]
    assert "soxr" in first["versions"]
    assert first["source_files"]
    source_names = {Path(row["path"]).name for row in first["source_files"]}
    assert {"constants.py", "decision.py", "dsp.py", "pipeline.py", "metrics.py"} <= source_names
    assert first["created_at"]
    assert first["python"]
    assert first["platform"]

    weights.write_bytes(b"other weights")
    second = collect(model_dir, vad)
    assert first["model_files"] != second["model_files"]
    assert first["source_files"] == second["source_files"]


def test_collect_filters_model_file_extensions(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    for name in (
        "config.json",
        "model.safetensors",
        "pytorch_model.bin",
        "old.pt",
        "old.pth",
        "notes.txt",
    ):
        (model_dir / name).write_bytes(b"x")

    result = collect(model_dir, tmp_path / "missing-vad.onnx")

    assert {Path(row["path"]).name for row in result["model_files"]} == {
        "config.json",
        "model.safetensors",
        "pytorch_model.bin",
        "old.pt",
        "old.pth",
    }
    assert result["vad"] is None


def test_collect_accepts_missing_model_and_vad(tmp_path):
    result = collect(tmp_path / "missing-model", tmp_path / "missing-vad.onnx")

    assert result["model_files"] == []
    assert result["gender_model_files"] == []
    assert result["vad"] is None


def test_collect_includes_gender_model_fingerprints(tmp_path):
    gender_dir = tmp_path / "gender"
    gender_dir.mkdir()
    (gender_dir / "config.json").write_text("{}")
    (gender_dir / "model.safetensors").write_bytes(b"gender weights")

    result = collect(tmp_path / "missing-model", tmp_path / "missing-vad.onnx", gender_dir)

    assert {Path(row["path"]).name for row in result["gender_model_files"]} == {
        "config.json",
        "model.safetensors",
    }
    assert result["model_files"] == []


def test_provenance_cli_writes_json(tmp_path, monkeypatch, capsys):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    (model_dir / "model.safetensors").write_bytes(b"weights")
    gender_dir = tmp_path / "gender"
    gender_dir.mkdir()
    (gender_dir / "config.json").write_text("{}")
    (gender_dir / "model.safetensors").write_bytes(b"gender weights")
    vad = tmp_path / "vad.onnx"
    vad.write_bytes(b"vad")
    output = tmp_path / "nested" / "provenance.json"
    monkeypatch.setattr(
        provenance.sys,
        "argv",
        [
            "provenance.py",
            "--model-path",
            str(model_dir),
            "--gender-model-path",
            str(gender_dir),
            "--vad-path",
            str(vad),
            "--output",
            str(output),
        ],
    )

    provenance.main()

    captured = capsys.readouterr()
    assert str(output) in captured.out
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["schema"] == "voice-arena/analyzer-provenance@1"
    assert {Path(row["path"]).name for row in data["model_files"]} == {
        "config.json",
        "model.safetensors",
    }
    assert {Path(row["path"]).name for row in data["gender_model_files"]} == {
        "config.json",
        "model.safetensors",
    }
    assert data["vad"]["sha256"] == hashlib.sha256(b"vad").hexdigest()
