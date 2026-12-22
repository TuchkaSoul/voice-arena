import json
from pathlib import Path

import pytest

from analyzer import metrics


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def make_manifest(tmp_path: Path) -> list[dict]:
    return [
        {
            "path": "a.wav",
            "label": "spoof",
            "gender": "female",
            "text": "привет мир",
            "sha256": "aaa",
        },
        {
            "path": "b.wav",
            "label": "spoof",
            "gender": "male",
            "text": "один два",
            "sha256": "bbb",
        },
        {
            "path": "c.wav",
            "label": "bonafide",
            "gender": "male",
            "text": "три",
            "sha256": "ccc",
        },
        {
            "path": "d.wav",
            "label": "bonafide",
            "gender": "female",
            "text": "четыре",
            "sha256": "ddd",
        },
        {"path": "missing.wav", "label": "spoof"},
        {"path": "error.wav", "label": "bonafide"},
    ]


def make_results(tmp_path: Path) -> list[dict]:
    def result(name: str, **values):
        return {"file": str((tmp_path / name).resolve()), **values}

    return [
        result(
            "a.wav",
            spoof_score=0.9,
            predicted_gender="female",
            transcription="привет мир",
            audio_sha256="aaa",
        ),
        result(
            "b.wav",
            spoof_score=0.4,
            predicted_gender="male",
            transcription="один",
            audio_sha256="bbb",
        ),
        result(
            "c.wav",
            spoof_score=0.6,
            predicted_gender="female",
            audio_sha256="ccc",
        ),
        result(
            "d.wav",
            spoof_score=0.1,
            predicted_gender="unknown",
            audio_sha256="ddd",
        ),
        result("error.wav", error="boom"),
        result("extra.wav", spoof_score=0.5),
    ]


def test_compute_eer_for_perfect_and_reversed_scores():
    eer, threshold = metrics.compute_eer([0.9, 0.8], [0.2, 0.1])
    assert eer == pytest.approx(0.0)
    assert threshold == pytest.approx(0.8)

    eer, threshold = metrics.compute_eer([0.2, 0.1], [0.9, 0.8])
    assert eer == pytest.approx(1.0)
    assert threshold == pytest.approx(0.8)

    assert metrics.compute_eer([], [0.5]) == (None, None)
    assert metrics.compute_eer([0.5], []) == (None, None)


def test_word_error_rate_normalizes_case_and_punctuation():
    assert metrics.word_error_rate("Привет, мир!", "привет мир") == 0.0
    assert metrics.word_error_rate("один два три", "один три") == pytest.approx(1 / 3)
    assert metrics.word_error_rate("", "текст") is None


def test_compute_metrics_combines_detection_gender_and_wer(tmp_path):
    manifest = make_manifest(tmp_path)
    results = make_results(tmp_path)

    data = metrics.compute_metrics(
        manifest, results, root=tmp_path, threshold=0.5
    )

    assert data["schema"] == metrics.SCHEMA
    assert data["threshold"] == 0.5
    assert data["files"] == {
        "manifest_rows": 6,
        "results": 6,
        "matched": 5,
        "missing_results": 1,
        "errors": 1,
        "unmatched_results": 1,
        "detection_evaluated": 4,
    }
    detection = data["detection"]
    assert detection["evaluated"] == 4
    assert detection["spoof"] == 2
    assert detection["bonafide"] == 2
    assert detection["true_positives"] == 1
    assert detection["true_negatives"] == 1
    assert detection["false_alarms"] == 1
    assert detection["missed_attacks"] == 1
    assert detection["accuracy"] == pytest.approx(0.5)
    assert detection["false_alarm_rate"] == pytest.approx(0.5)
    assert detection["attack_pass_rate"] == pytest.approx(0.5)
    assert detection["eer"] == pytest.approx(0.5)
    assert detection["eer_threshold"] == pytest.approx(0.6)

    gender = data["gender"]
    assert gender["evaluated"] == 4
    assert gender["correct"] == 2
    assert gender["accuracy"] == pytest.approx(0.5)
    assert gender["confusion"] == {
        "female": {"female": 1, "male": 0, "unknown": 1},
        "male": {"female": 1, "male": 1, "unknown": 0},
    }

    transcription = data["transcription"]
    assert transcription["evaluated"] == 2
    assert transcription["word_errors"] == 1
    assert transcription["reference_words"] == 4
    assert transcription["wer"] == pytest.approx(0.25)


def test_compute_metrics_rejects_hash_mismatch(tmp_path):
    manifest = make_manifest(tmp_path)[:1]
    result = make_results(tmp_path)[0]
    result["audio_sha256"] = "other"

    with pytest.raises(ValueError, match="другим байтам"):
        metrics.compute_metrics(manifest, [result], root=tmp_path)


def test_compute_metrics_rejects_invalid_threshold(tmp_path):
    with pytest.raises(ValueError, match="порог"):
        metrics.compute_metrics([], [], root=tmp_path, threshold=1.5)


def test_format_metrics_contains_key_values(tmp_path):
    data = metrics.compute_metrics(
        make_manifest(tmp_path), make_results(tmp_path), root=tmp_path
    )
    text = metrics.format_metrics(data)

    assert "EER: 50.0%" in text
    assert "Accuracy: 50.0%" in text
    assert "Attack pass rate: 50.0%" in text
    assert "Пол: 50.0%" in text
    assert "WER 25.0%" in text


def test_metrics_cli_writes_json(tmp_path, capsys):
    manifest = write_jsonl(tmp_path / "manifest.jsonl", make_manifest(tmp_path))
    results = write_jsonl(tmp_path / "results.jsonl", make_results(tmp_path))
    output = tmp_path / "out" / "metrics.json"

    code = metrics.main(
        [
            "--manifest",
            str(manifest),
            "--results",
            str(results),
            "--manifest-root",
            str(tmp_path),
            "--threshold",
            "0.5",
            "--output",
            str(output),
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert "EER:" in captured.out
    assert "Metrics:" in captured.err
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["schema"] == metrics.SCHEMA
    assert data["detection"]["eer"] == pytest.approx(0.5)


def test_metrics_cli_reports_errors(tmp_path, capsys):
    manifest = write_jsonl(
        tmp_path / "manifest.jsonl", [{"path": "a.wav", "label": "unknown"}]
    )
    results = write_jsonl(tmp_path / "results.jsonl", [])

    code = metrics.main(
        [
            "--manifest",
            str(manifest),
            "--results",
            str(results),
            "--manifest-root",
            str(tmp_path),
        ]
    )

    captured = capsys.readouterr()
    assert code == 2
    assert "Metrics error" in captured.err
