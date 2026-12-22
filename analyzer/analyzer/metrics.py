"""Метрики качества анализатора по размеченному манифесту и JSONL результатов."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

SCHEMA = "voice-arena/analyzer-metrics@1"

SPOOF_ALIASES = frozenset({"spoof", "fake", "synthetic", "deepfake", "синтез", "синтетика"})
BONAFIDE_ALIASES = frozenset({"bonafide", "real", "live", "живой", "живая", "оригинал"})
GENDER_ALIASES = {
    "female": frozenset({"female", "f", "woman", "женский", "жен", "ж"}),
    "male": frozenset({"male", "m", "man", "мужской", "муж", "м"}),
}
TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _normalize_label(value) -> str:
    if value is None:
        raise ValueError("в манифесте отсутствует поле label")
    key = str(value).strip().casefold()
    if key in SPOOF_ALIASES:
        return "spoof"
    if key in BONAFIDE_ALIASES:
        return "bonafide"
    raise ValueError(f"неизвестная метка: {value!r}")


def _normalize_gender(value) -> str | None:
    if value is None:
        return None
    key = str(value).strip().casefold()
    if not key:
        return None
    for label, aliases in GENDER_ALIASES.items():
        if key in aliases:
            return label
    raise ValueError(f"неизвестный пол: {value!r}")


def _resolve_path(value, root: Path) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no}: битая строка JSON: {e}") from e
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: ожидался JSON-объект")
            rows.append(row)
    return rows


def _words(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).casefold())


def _word_edits(reference: str, hypothesis: str) -> tuple[int, int]:
    ref = _words(reference)
    hyp = _words(hypothesis)
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, 1):
        current = [i]
        for j, hyp_word in enumerate(hyp, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (ref_word != hyp_word),
                )
            )
        previous = current
    return previous[-1], len(ref)


def word_error_rate(reference: str, hypothesis: str) -> float | None:
    edits, ref_words = _word_edits(reference, hypothesis)
    return edits / ref_words if ref_words else None


def compute_eer(
    spoof_scores: list[float],
    bonafide_scores: list[float],
) -> tuple[float | None, float | None]:
    if not spoof_scores or not bonafide_scores:
        return None, None

    items = sorted(
        [(float(score), 1) for score in spoof_scores]
        + [(float(score), 0) for score in bonafide_scores],
        key=lambda item: item[0],
        reverse=True,
    )
    total_pos = len(spoof_scores)
    total_neg = len(bonafide_scores)
    points: list[tuple[float, float, float | None]] = [(0.0, 0.0, None)]
    tp = fp = 0
    index = 0
    while index < len(items):
        score = items[index][0]
        while index < len(items) and items[index][0] == score:
            if items[index][1]:
                tp += 1
            else:
                fp += 1
            index += 1
        points.append((fp / total_neg, tp / total_pos, score))

    for (fpr0, tpr0, t0), (fpr1, tpr1, t1) in zip(points, points[1:]):
        d0 = fpr0 + tpr0 - 1.0
        d1 = fpr1 + tpr1 - 1.0
        if d0 <= 0.0 <= d1:
            alpha = 0.0 if d1 == d0 else -d0 / (d1 - d0)
            fpr = fpr0 + alpha * (fpr1 - fpr0)
            tpr = tpr0 + alpha * (tpr1 - tpr0)
            if t0 is None:
                threshold = t1
            elif t1 is None:
                threshold = t0
            else:
                threshold = t0 + alpha * (t1 - t0)
            eer = (fpr + (1.0 - tpr)) / 2.0
            return float(eer), None if threshold is None else float(threshold)

    return 1.0, None


def _finite_score(row: dict) -> float | None:
    value = row.get("spoof_score")
    if value is None:
        return None
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        return None
    return score


def _reference_text(row: dict) -> str | None:
    for key in ("reference_text", "text", "expected_text"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    return None


def _transcription(row: dict) -> str | None:
    for key in ("transcription", "transcript", "hypothesis"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    return None


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def compute_metrics(
    manifest_rows: list[dict],
    result_rows: list[dict],
    *,
    root: Path | str = ".",
    threshold: float = 0.5,
) -> dict:
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("порог детектора должен быть от 0 до 1")

    root_path = Path(root)
    results: dict[Path, dict] = {}
    for row in result_rows:
        if "file" not in row:
            raise ValueError("в результате отсутствует поле file")
        path = _resolve_path(row["file"], root_path)
        if path in results:
            raise ValueError(f"повторный результат файла: {path}")
        results[path] = row

    seen_manifest: set[Path] = set()
    detection: list[tuple[str, float]] = []
    gender_pairs: list[tuple[str, str]] = []
    missing_results = 0
    errors = 0
    matched = 0
    wer_errors = 0
    wer_reference_words = 0
    wer_evaluated = 0

    for row in manifest_rows:
        if "path" not in row:
            raise ValueError("в манифесте отсутствует поле path")
        path = _resolve_path(row["path"], root_path)
        if path in seen_manifest:
            raise ValueError(f"файл повторяется в манифесте: {path}")
        seen_manifest.add(path)

        label = _normalize_label(row.get("label"))
        gender_value = row.get("gender")
        if gender_value is None:
            gender_value = row.get("expected_gender")
        expected_gender = _normalize_gender(gender_value)

        result = results.get(path)
        if result is None:
            missing_results += 1
            continue
        matched += 1
        if "error" in result:
            errors += 1
            continue

        expected_sha = row.get("sha256")
        actual_sha = result.get("audio_sha256")
        if expected_sha and actual_sha and expected_sha != actual_sha:
            raise ValueError(f"оценка относится к другим байтам аудио: {path}")

        score = _finite_score(result)
        if score is None:
            errors += 1
            continue
        detection.append((label, score))

        if expected_gender is not None:
            predicted_gender = result.get("predicted_gender")
            try:
                predicted = _normalize_gender(predicted_gender)
            except ValueError:
                predicted = None
            gender_pairs.append((expected_gender, predicted or "unknown"))

        reference = _reference_text(row)
        hypothesis = _transcription(result)
        if reference is not None and hypothesis is not None:
            edits, ref_words = _word_edits(reference, hypothesis)
            if ref_words:
                wer_errors += edits
                wer_reference_words += ref_words
                wer_evaluated += 1

    spoof_scores = [score for label, score in detection if label == "spoof"]
    bonafide_scores = [score for label, score in detection if label == "bonafide"]
    tp = sum(1 for label, score in detection if label == "spoof" and score > threshold)
    fn = len(spoof_scores) - tp
    fp = sum(
        1 for label, score in detection if label == "bonafide" and score > threshold
    )
    tn = len(bonafide_scores) - fp
    eer, eer_threshold = compute_eer(spoof_scores, bonafide_scores)

    gender_confusion = {
        expected: {"female": 0, "male": 0, "unknown": 0}
        for expected in ("female", "male")
    }
    for expected, predicted in gender_pairs:
        gender_confusion[expected][predicted] += 1
    gender_correct = sum(expected == predicted for expected, predicted in gender_pairs)

    wer = _ratio(wer_errors, wer_reference_words)
    return {
        "schema": SCHEMA,
        "threshold": threshold,
        "files": {
            "manifest_rows": len(manifest_rows),
            "results": len(result_rows),
            "matched": matched,
            "missing_results": missing_results,
            "errors": errors,
            "unmatched_results": sum(
                1 for path in results if path not in seen_manifest
            ),
            "detection_evaluated": len(detection),
        },
        "detection": {
            "evaluated": len(detection),
            "spoof": len(spoof_scores),
            "bonafide": len(bonafide_scores),
            "accuracy": _ratio(tp + tn, len(detection)),
            "false_alarm_rate": _ratio(fp, len(bonafide_scores)),
            "attack_pass_rate": _ratio(fn, len(spoof_scores)),
            "false_alarms": fp,
            "missed_attacks": fn,
            "true_positives": tp,
            "true_negatives": tn,
            "eer": eer,
            "eer_threshold": eer_threshold,
        },
        "gender": {
            "evaluated": len(gender_pairs),
            "correct": gender_correct,
            "accuracy": _ratio(gender_correct, len(gender_pairs)),
            "confusion": gender_confusion,
        },
        "transcription": {
            "evaluated": wer_evaluated,
            "word_errors": wer_errors,
            "reference_words": wer_reference_words,
            "wer": wer,
        },
    }


def _format_percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def format_metrics(metrics: dict) -> str:
    files = metrics["files"]
    detection = metrics["detection"]
    gender = metrics["gender"]
    transcription = metrics["transcription"]
    lines = [
        f"Файлы: манифест {files['manifest_rows']}, результатов {files['results']}, "
        f"сопоставлено {files['matched']}, пропусков {files['missing_results']}, "
        f"ошибок {files['errors']}",
        f"Детектор (порог {metrics['threshold']:.2f}):",
        f"  EER: {_format_percent(detection['eer'])}"
        + (
            f" (порог {detection['eer_threshold']:.4f})"
            if detection["eer_threshold"] is not None
            else ""
        ),
        f"  Accuracy: {_format_percent(detection['accuracy'])} ({detection['evaluated']} файлов)",
        f"  False alarm rate: {_format_percent(detection['false_alarm_rate'])} "
        f"({detection['false_alarms']})",
        f"  Attack pass rate: {_format_percent(detection['attack_pass_rate'])} "
        f"({detection['missed_attacks']})",
        f"Пол: {_format_percent(gender['accuracy'])} "
        f"({gender['correct']}/{gender['evaluated']})",
        f"Транскрипция: WER {_format_percent(transcription['wer'])} "
        f"({transcription['word_errors']} ошибок / "
        f"{transcription['reference_words']} слов)",
    ]
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        nargs="+",
        required=True,
        help="JSONL-манифест(ы) с полями path, label и опционально gender/text/sha256",
    )
    parser.add_argument(
        "--results",
        required=True,
        help="JSONL с результатами analyzer (--jsonl)",
    )
    parser.add_argument(
        "--manifest-root",
        default=".",
        help="корень относительных путей в манифесте (по умолчанию текущая директория)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="порог spoof_score для accuracy/FPR/attack pass rate (default: 0.5)",
    )
    parser.add_argument(
        "--output",
        help="сохранить метрики в JSON-файл",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest_rows: list[dict] = []
        for name in args.manifest:
            manifest_rows.extend(load_jsonl(Path(name)))
        result_rows = load_jsonl(Path(args.results))
        metrics = compute_metrics(
            manifest_rows,
            result_rows,
            root=Path(args.manifest_root),
            threshold=args.threshold,
        )
    except (OSError, ValueError) as e:
        print(f"Metrics error: {e}", file=sys.stderr)
        return 2

    print(format_metrics(metrics))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[*] Metrics: {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
