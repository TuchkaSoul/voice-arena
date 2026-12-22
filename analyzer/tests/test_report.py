import re

import report


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def make_result(**overrides):
    values = {
        "file": "voice.wav",
        "verdict": "bonafide",
        "spoof_score": 0.2,
        "model_score": 0.2,
        "flatness": 0.45,
        "rolloff_hz": 3000.0,
        "upper_band_ratio": 0.1,
        "latency_ms": 12.0,
        "dsp_reason": "ML: базовая оценка",
        "predicted_gender": "female",
        "gender_confidence": 0.91,
    }
    values.update(overrides)
    return values


def test_ansi_helpers_respect_flag(monkeypatch):
    monkeypatch.setattr(report, "_COLOR_ENABLED", True)
    assert report._ansi("code") == "code"
    monkeypatch.setattr(report, "_COLOR_ENABLED", False)
    assert report._ansi("code") == ""


def test_format_row_bonafide_and_spoof():
    bonafide = strip_ansi(report.format_row(make_result()))
    spoof = strip_ansi(
        report.format_row(
            make_result(verdict="spoof", spoof_score=0.8, dsp_reason="DSP: flatness < 0.20 — шум ВЧ")
        )
    )

    assert "voice.wav" in bonafide
    assert "ЖИВОЙ" in bonafide
    assert "80.0%" in bonafide
    assert "ЖЕН 91%" in bonafide
    assert "0.20" in bonafide
    assert "3000 Hz" in bonafide
    assert "12 ms" in bonafide
    assert "ML: базовая оценка" in bonafide

    assert "СИНТЕЗ" in spoof
    assert "80.0%" in spoof
    assert "DSP: flatness < 0.20 — шум ВЧ" in spoof


def test_format_row_gender_variants():
    male = strip_ansi(
        report.format_row(make_result(predicted_gender="male", gender_confidence=0.88))
    )
    unknown = strip_ansi(report.format_row(make_result(predicted_gender="unknown", gender_confidence=0.0)))

    assert "МУЖ 88%" in male
    assert "ЖЕН" not in male
    assert "?" in unknown


def test_format_row_uses_distinct_colors(monkeypatch):
    monkeypatch.setattr(report.C, "RESET", "\033[0m")
    monkeypatch.setattr(report.C, "BOLD", "\033[1m")
    monkeypatch.setattr(report.C, "DIM", "\033[2m")
    monkeypatch.setattr(report.C, "RED", "\033[31m")
    monkeypatch.setattr(report.C, "GREEN", "\033[32m")
    monkeypatch.setattr(report.C, "YELLOW", "\033[33m")
    monkeypatch.setattr(report.C, "BLUE", "\033[34m")
    monkeypatch.setattr(report.C, "MAGENTA", "\033[35m")
    monkeypatch.setattr(report.C, "CYAN", "\033[36m")

    female_row = report.format_row(
        make_result(
            gender_confidence=0.96,
            verdict="spoof",
            spoof_score=0.8,
        )
    )
    male_row = report.format_row(
        make_result(predicted_gender="male", gender_confidence=0.96)
    )

    assert "\033[35m" in female_row and "ЖЕН 96%" in female_row
    assert "\033[34m" in male_row and "МУЖ 96%" in male_row
    assert "\033[33m" in male_row
    assert "\033[31m" in female_row
    assert "\033[35m" not in male_row


def test_format_row_truncates_long_fields():
    long_name = "a" * 50 + ".wav"
    long_rule = "x" * 50
    row = strip_ansi(
        report.format_row(make_result(file=long_name, dsp_reason=long_rule))
    )

    assert long_name not in row
    assert "..." in row
    assert long_rule not in row
    assert row.startswith("│ ")
    assert row.endswith(" │")


def test_print_header(capsys):
    report.print_header()
    output = strip_ansi(capsys.readouterr().out)

    assert "Voice Liveness Analyzer" in output
    assert "ФАЙЛ" in output
    assert "ВЕРДИКТ" in output
    assert "ПОЛ" in output
    assert "ПРАВИЛО КАСКАДА" in output
    assert "╭" in output and "╮" in output


def test_print_footer_without_records(capsys):
    report.print_footer(None)
    output = strip_ansi(capsys.readouterr().out)
    assert "╰" in output
    assert "ИТОГО" not in output

    report.print_footer([])
    output = strip_ansi(capsys.readouterr().out)
    assert "ИТОГО" not in output


def test_print_footer_ignores_error_rows(capsys):
    report.print_footer([{"file": "bad.wav", "error": "boom"}])
    output = strip_ansi(capsys.readouterr().out)
    assert "ИТОГО" not in output


def test_print_footer_summarizes_valid_records(capsys):
    records = [
        make_result(verdict="bonafide", latency_ms=10.0),
        make_result(verdict="spoof", latency_ms=20.0),
        {"file": "bad.wav", "error": "boom"},
    ]

    report.print_footer(records)
    output = strip_ansi(capsys.readouterr().out)

    assert "ИТОГО: 2 файл(ов)" in output
    assert "ЖИВОЙ: 1" in output
    assert "СИНТЕЗ: 1" in output
    assert "Среднее время: 15 ms" in output
    assert "╰" in output
