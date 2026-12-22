"""Console reporting formatter for Voice Liveness Analyzer."""
import os
import sys
from pathlib import Path

_COLOR_ENABLED = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _ansi(code: str) -> str:
    return code if _COLOR_ENABLED else ""


class C:
    RESET = _ansi("\033[0m")
    BOLD = _ansi("\033[1m")
    DIM = _ansi("\033[2m")
    RED = _ansi("\033[31m")
    GREEN = _ansi("\033[32m")
    YELLOW = _ansi("\033[33m")
    BLUE = _ansi("\033[34m")
    MAGENTA = _ansi("\033[35m")
    CYAN = _ansi("\033[36m")


# Ширина колонок таблицы
W_FILE = 34
W_VERD = 9
W_CONF = 8
W_GENDER = 9
W_ML = 6
W_FLAT = 6
W_ROLL = 9
W_UBR = 6
W_TIME = 8
W_RULE = 42

TOTAL_INNER = (
    W_FILE + W_VERD + W_CONF + W_GENDER + W_ML + W_FLAT + W_ROLL + W_UBR + W_TIME + W_RULE + 28
)


def _hline(left: str, mid: str, right: str) -> str:
    cols = [
        "─" * (W_FILE + 2),
        "─" * (W_VERD + 2),
        "─" * (W_CONF + 2),
        "─" * (W_GENDER + 2),
        "─" * (W_ML + 2),
        "─" * (W_FLAT + 2),
        "─" * (W_ROLL + 2),
        "─" * (W_UBR + 2),
        "─" * (W_TIME + 2),
        "─" * (W_RULE + 2),
    ]
    return f"{C.CYAN}{left}{mid.join(cols)}{right}{C.RESET}"


def print_header() -> None:
    title = " Voice Liveness Analyzer "
    top_bar = "─" * (TOTAL_INNER - len(title) - 1)
    print(f"\n{C.BOLD}{C.CYAN}╭─{title}{top_bar}╮{C.RESET}")
    print(
        f"{C.CYAN}│{C.RESET} "
        f"{C.BOLD}{'ФАЙЛ':<{W_FILE}}{C.RESET} {C.CYAN}│{C.RESET} "
        f"{C.BOLD}{'ВЕРДИКТ':<{W_VERD}}{C.RESET} {C.CYAN}│{C.RESET} "
        f"{C.BOLD}{'УВЕРЕН.':>{W_CONF}}{C.RESET} {C.CYAN}│{C.RESET} "
        f"{C.BOLD}{'ПОЛ':>{W_GENDER}}{C.RESET} {C.CYAN}│{C.RESET} "
        f"{C.BOLD}{'ML (W)':>{W_ML}}{C.RESET} {C.CYAN}│{C.RESET} "
        f"{C.BOLD}{'FLAT':>{W_FLAT}}{C.RESET} {C.CYAN}│{C.RESET} "
        f"{C.BOLD}{'ROLLOFF':>{W_ROLL}}{C.RESET} {C.CYAN}│{C.RESET} "
        f"{C.BOLD}{'UBR':>{W_UBR}}{C.RESET} {C.CYAN}│{C.RESET} "
        f"{C.BOLD}{'ВРЕМЯ':>{W_TIME}}{C.RESET} {C.CYAN}│{C.RESET} "
        f"{C.BOLD}{'ПРАВИЛО КАСКАДА':<{W_RULE}}{C.RESET} "
        f"{C.CYAN}│{C.RESET}"
    )
    print(_hline("├", "┼", "┤"))


def _format_gender(res: dict) -> str:
    label = res.get("predicted_gender", "unknown")
    confidence = float(res.get("gender_confidence", 0.0))
    if label == "female":
        return f"ЖЕН {confidence * 100:.0f}%"
    if label == "male":
        return f"МУЖ {confidence * 100:.0f}%"
    return "?"


def _confidence_color(confidence: float) -> str:
    if confidence >= 0.85:
        return C.GREEN
    if confidence >= 0.55:
        return C.YELLOW
    return C.RED


def _gender_color(label: str) -> str:
    if label == "female":
        return C.MAGENTA
    if label == "male":
        return C.BLUE
    return C.DIM


def _score_color(score: float) -> str:
    if score >= 0.5:
        return C.RED
    if score >= 0.25:
        return C.YELLOW
    return C.GREEN


def _flatness_color(flatness: float) -> str:
    if flatness < 0.20 or flatness > 0.55:
        return C.RED
    if 0.30 <= flatness <= 0.48:
        return C.YELLOW
    return C.GREEN


def _rolloff_color(rolloff: float) -> str:
    if rolloff < 1400:
        return C.RED
    if rolloff < 2200:
        return C.YELLOW
    return C.GREEN


def _ubr_color(ubr: float) -> str:
    if ubr < 0.04:
        return C.RED
    if ubr < 0.08:
        return C.YELLOW
    return C.GREEN


def _time_color(latency_ms: float) -> str:
    if latency_ms >= 2000:
        return C.RED
    if latency_ms >= 500:
        return C.YELLOW
    return C.DIM


def format_row(res: dict) -> str:
    file_name = Path(res["file"]).name
    if len(file_name) > W_FILE:
        file_name = file_name[: W_FILE - 3] + "..."

    is_spoof = res["verdict"] == "spoof"
    color = C.RED if is_spoof else C.GREEN
    verdict_str = "СИНТЕЗ" if is_spoof else "ЖИВОЙ"

    score = float(res.get("spoof_score", 0.0))
    conf = score if is_spoof else (1.0 - score)
    conf_str = f"{conf * 100:>6.1f}%"
    gender_label = res.get("predicted_gender", "unknown")
    gender_str = _format_gender(res)

    ml_score = float(res.get("model_score", 0.0))
    flatness = float(res.get("flatness", 0.0))
    rolloff = float(res.get("rolloff_hz", 0.0))
    ubr = float(res.get("upper_band_ratio", 0.0))
    latency_ms = float(res.get("latency_ms", 0.0))

    ml_str = f"{ml_score:>6.2f}"
    flat_str = f"{flatness:>6.2f}"
    roll_str = f"{rolloff:>6.0f} Hz"
    ubr_str = f"{ubr:>6.2f}"
    time_str = f"{latency_ms:>5.0f} ms"

    rule = str(res.get("dsp_reason", ""))
    if len(rule) > W_RULE:
        rule = rule[: W_RULE - 3] + "..."
    rule_color = C.DIM if rule.startswith("VAD:") else color

    return (
        f"{C.CYAN}│{C.RESET} "
        f"{C.BOLD}{file_name:<{W_FILE}}{C.RESET} {C.CYAN}│{C.RESET} "
        f"{color}{C.BOLD}{verdict_str:<{W_VERD}}{C.RESET} {C.CYAN}│{C.RESET} "
        f"{_confidence_color(conf)}{conf_str:>{W_CONF}}{C.RESET} {C.CYAN}│{C.RESET} "
        f"{_gender_color(gender_label)}{gender_str:>{W_GENDER}}{C.RESET} {C.CYAN}│{C.RESET} "
        f"{_score_color(ml_score)}{ml_str:>{W_ML}}{C.RESET} {C.CYAN}│{C.RESET} "
        f"{_flatness_color(flatness)}{flat_str:>{W_FLAT}}{C.RESET} {C.CYAN}│{C.RESET} "
        f"{_rolloff_color(rolloff)}{roll_str:>{W_ROLL}}{C.RESET} {C.CYAN}│{C.RESET} "
        f"{_ubr_color(ubr)}{ubr_str:>{W_UBR}}{C.RESET} {C.CYAN}│{C.RESET} "
        f"{_time_color(latency_ms)}{time_str:>{W_TIME}}{C.RESET} {C.CYAN}│{C.RESET} "
        f"{rule_color}{rule:<{W_RULE}}{C.RESET} "
        f"{C.CYAN}│{C.RESET}"
    )


def print_footer(records: list[dict] | None = None) -> None:
    if not records:
        print(_hline("╰", "┴", "╯") + "\n")
        return

    valid = [r for r in records if "verdict" in r]
    if not valid:
        print(_hline("╰", "┴", "╯") + "\n")
        return

    print(_hline("├", "┴", "┤"))
    total = len(valid)
    live_cnt = sum(1 for r in valid if r["verdict"] == "bonafide")
    spoof_cnt = total - live_cnt
    avg_ms = sum(float(r.get("latency_ms", 0.0)) for r in valid) / total

    summary_plain = (
        f" ИТОГО: {total} файл(ов)  │  ЖИВОЙ: {live_cnt}  │  "
        f"СИНТЕЗ: {spoof_cnt}  │  Среднее время: {avg_ms:.0f} ms"
    )
    pad = max(0, TOTAL_INNER - len(summary_plain))
    summary_colored = (
        f" {C.BOLD}ИТОГО:{C.RESET} {total} файл(ов)  {C.CYAN}│{C.RESET}  "
        f"{C.GREEN}{C.BOLD}ЖИВОЙ:{C.RESET} {live_cnt}  {C.CYAN}│{C.RESET}  "
        f"{C.RED}{C.BOLD}СИНТЕЗ:{C.RESET} {spoof_cnt}  {C.CYAN}│{C.RESET}  "
        f"{C.DIM}Среднее время: {avg_ms:.0f} ms{C.RESET}" + " " * pad
    )
    print(f"{C.CYAN}│{C.RESET}{summary_colored}{C.CYAN}│{C.RESET}")
    print(f"{C.CYAN}╰{'─' * TOTAL_INNER}╯{C.RESET}\n")