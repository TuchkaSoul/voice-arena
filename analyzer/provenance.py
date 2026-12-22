"""Версии и контрольные суммы для сравнения запусков, без загрузки нейросети."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import sys


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(path: Path) -> dict:
    return {"path": str(path.resolve()), "size": path.stat().st_size, "sha256": sha256_file(path)}


def _model_files(path: Path | None) -> list[Path]:
    if path is None or not path.is_dir():
        return []
    return sorted(
        p for p in path.iterdir()
        if p.is_file() and p.suffix in (".json", ".safetensors", ".bin", ".pt", ".pth")
    )


def collect(model_path: Path, vad_path: Path, gender_model_path: Path | None = None) -> dict:
    source = Path(__file__).resolve().parent
    code = sorted((source / "analyzer").glob("*.py"))
    code += [source / name for name in ("main.py", "report.py", "provenance.py")]
    versions = {}
    for name in (
        "torch", "transformers", "safetensors", "numpy",
        "onnxruntime", "onnxruntime-gpu", "soundfile", "soxr",
    ):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None

    return {
        "schema": "voice-arena/analyzer-provenance@1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "versions": versions,
        "source_files": [fingerprint(p) for p in code],
        "model_files": [fingerprint(p) for p in _model_files(model_path)],
        "gender_model_files": [fingerprint(p) for p in _model_files(gender_model_path)],
        "vad": fingerprint(vad_path) if vad_path.is_file() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=Path("models/wav2vec2-deepfake-voice-detector"))
    parser.add_argument("--gender-model-path", type=Path, default=Path("models/wav2vec2-gender-classifier"))
    parser.add_argument("--vad-path", type=Path, default=Path("models/silero_vad.onnx"))
    parser.add_argument("--output", type=Path, default=Path("analyzer-provenance.json"))
    args = parser.parse_args()
    result = collect(args.model_path, args.vad_path, args.gender_model_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()