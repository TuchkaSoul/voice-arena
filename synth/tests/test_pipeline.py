"""Главный инвариант прогона: фраза синтезируется один раз и расходится
по всем каналам.

Ради этого теста движок подменяется заглушкой со счётчиком вызовов.
Настоящие модели здесь не нужны — проверяется порядок ступеней, а не
качество звука.
"""
import numpy as np
import pytest
import soundfile as sf
import subprocess

from synth import channel as channel_mod
from synth import manifest
from synth.corpus import Phrase
from synth.engines import registry
from synth.engines.base import SynthEngine, Utterance
from synth.pipeline import SynthRun, channel_only
from synth.presets import Preset

try:
    channel_mod.ffmpeg_path()
    HAVE_FFMPEG = True
except channel_mod.FfmpegMissing:
    HAVE_FFMPEG = False

needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg не найден в PATH")

CHANNELS = ["clean", "mp3_64", "opus_24k"]
PHRASES = [Phrase("p0001", "Скидка 25% на всё."), Phrase("p0002", "Нет.")]


class CountingEngine(SynthEngine):
    """Считает вызовы и каждый раз отдаёт другой сигнал.

    Разный сигнал нужен специально: если пайплайн синтезирует заново на
    каждый канал, записи одного utt_id разъедутся, и тест это увидит.
    """

    name = "counting"
    calls = 0

    def load(self) -> None:
        pass

    def say(self, text: str) -> Utterance:
        CountingEngine.calls += 1
        sr = 22050
        t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
        freq = 200 * CountingEngine.calls
        return Utterance(audio=(0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32), sr=sr)


@pytest.fixture
def run(tmp_path, monkeypatch):
    CountingEngine.calls = 0
    monkeypatch.setattr(registry, "create", lambda name, params: CountingEngine(params))
    preset = Preset(name="fake", engine="counting")
    return SynthRun(preset=preset, channels=CHANNELS, out_dir=tmp_path, run_id="rt")


@needs_ffmpeg
def test_synthesis_happens_once_per_phrase(run):
    run.run(PHRASES)
    assert CountingEngine.calls == len(PHRASES), (
        "движок вызван больше раза на фразу — значит каналы пересинтезируют, "
        "и записи в разных каналах разъедутся"
    )


@needs_ffmpeg
def test_every_channel_gets_every_phrase(run):
    rows = run.run(PHRASES)
    assert set(rows) == set(CHANNELS)
    for name in CHANNELS:
        assert [r.utt_id for r in rows[name]] == [p.utt_id for p in PHRASES]
        assert all(r.channel == name for r in rows[name])
        assert run.manifest_path(name).exists()


@needs_ffmpeg
def test_same_utterance_behind_every_channel(run):
    """Один utt_id во всех каналах — это один и тот же звук, только сжатый."""
    rows = run.run(PHRASES)

    for i in range(len(PHRASES)):
        tones = []
        for name in CHANNELS:
            audio, sr = sf.read(rows[name][i].path)
            frame = audio[:2 ** 14]
            spectrum = np.abs(np.fft.rfft(frame * np.hanning(len(frame))))
            tones.append(np.argmax(spectrum) * sr / len(frame))
        assert tones == pytest.approx([200 * (i + 1)] * len(CHANNELS), abs=5)


@needs_ffmpeg
def test_durations_match_across_channels(run):
    rows = run.run(PHRASES)
    per_utt = zip(*(rows[name] for name in CHANNELS))
    for group in per_utt:
        assert len({r.duration_sec for r in group}) == 1


@needs_ffmpeg
def test_rows_carry_label_and_run_id(run):
    rows = run.run(PHRASES)
    for name in CHANNELS:
        for row in rows[name]:
            assert row.label == manifest.LABEL_SPOOF
            assert row.run_id == "rt"
            assert row.sr == channel_mod.TARGET_SR


@needs_ffmpeg
def test_two_corpora_do_not_overwrite_each_other(tmp_path, monkeypatch):
    """Два набора фраз в одном раунде должны лежать врозь."""
    CountingEngine.calls = 0
    monkeypatch.setattr(registry, "create", lambda name, params: CountingEngine(params))
    preset = Preset(name="fake", engine="counting")

    paths = set()
    for corpus_name in ("short", "long"):
        run = SynthRun(
            preset=preset, channels=["clean"], out_dir=tmp_path,
            run_id="rt", corpus=corpus_name,
        )
        rows = run.run(PHRASES)
        paths.add(run.manifest_path("clean"))
        assert all(r.corpus == corpus_name for r in rows["clean"])

    assert len(paths) == 2, "манифесты двух корпусов совпали — один затрёт другой"
    assert all(p.exists() for p in paths)


def test_unknown_channel_rejected_before_synthesis(tmp_path):
    with pytest.raises(KeyError):
        SynthRun(
            preset=Preset(name="fake", engine="counting"),
            channels=["clean", "mp3_320"],
            out_dir=tmp_path,
            run_id="rt",
        )


def test_empty_channel_list_rejected(tmp_path):
    with pytest.raises(ValueError):
        SynthRun(
            preset=Preset(name="fake", engine="counting"),
            channels=[],
            out_dir=tmp_path,
            run_id="rt",
        )


@needs_ffmpeg
@pytest.mark.parametrize("preset_seed,expected", [(None, 1337), (17, 17)])
def test_f5_records_actual_inference_seed(tmp_path, monkeypatch, preset_seed, expected):
    captured = []

    def create(name, params):
        captured.append(params)
        return CountingEngine(params)

    monkeypatch.setattr(registry, "create", create)
    params = {"generate_params": {"seed": preset_seed, "cfg_strength": 1.5}}
    run = SynthRun(Preset(name="fake_f5", engine="f5", engine_params=params),
                   ["clean"], tmp_path, "rt", seed=1337)
    rows = run.run(PHRASES)
    assert captured[0]["generate_params"]["seed"] == expected
    assert all(row.seed == expected for row in rows["clean"])
    assert all(row.engine_params == captured[0] for row in rows["clean"])
    assert params["generate_params"]["seed"] == preset_seed


@needs_ffmpeg
def test_live_m4a_file_gets_bonafide_manifest(tmp_path):
    raw = tmp_path / "source.wav"
    sf.write(raw, np.zeros(22050, dtype=np.float32), 22050)
    m4a = tmp_path / "live.m4a"
    subprocess.run(
        [channel_mod.ffmpeg_path(), "-y", "-loglevel", "error", "-i", str(raw), str(m4a)],
        check=True,
    )
    rows = channel_only(m4a, tmp_path / "runs", "clean", "r1", preset_name="live_control")
    assert len(rows) == 1
    assert rows[0].label == manifest.LABEL_BONAFIDE
    assert rows[0].engine_sr == 22050
    assert rows[0].channel == "clean"
    assert rows[0].duration_sec == pytest.approx(1.0, abs=0.05)


@needs_ffmpeg
def test_processing_runs_once_before_channels_and_records_sources(run, monkeypatch):
    from dataclasses import replace

    from synth import pipeline
    from synth.processing import parse_effects

    run.preset = replace(run.preset, processing=parse_effects([{"type": "tempo"}]))
    run.keep_source = True
    calls = []

    def process(audio, sr, effects):
        calls.append(effects)
        return audio[: sr // 2] * 0.5

    monkeypatch.setattr(pipeline, "apply_effects", process)
    rows = run.run(PHRASES[:1])
    assert len(calls) == CountingEngine.calls == 1
    first = rows["clean"][0]
    assert first.duration_sec == 0.5
    assert first.generation_rtf >= 0
    assert first.processing == [{"type": "tempo", "enabled": True, "params": {"rate": 1.0}}]
    assert manifest.sha256_file(first.source_path) == first.source_sha256
    assert manifest.sha256_file(first.processed_path) == first.processed_sha256
    assert sf.info(first.source_path).subtype == sf.info(first.processed_path).subtype == "FLOAT"
    assert sf.info(first.source_path).frames == 22050
    assert sf.info(first.processed_path).frames == 11025
    for name in CHANNELS:
        assert rows[name][0].processed_sha256 == first.processed_sha256
    assert manifest.read(run.manifest_path("clean"))[0]["processing"] == first.processing
