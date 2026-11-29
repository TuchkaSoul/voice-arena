"""Prepare matched Round 5 samples. Run from synth/ with PYTHONPATH=."""

from argparse import ArgumentParser
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import soundfile as sf
import yaml

from synth import channel, corpus, manifest, presets, text
from synth.engines import registry
from synth.processing import apply_effects, parse_effects


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("piper", "f5", "live"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--transcript", type=Path)
    parser.add_argument("--live-dir", type=Path, help="отдельные записи p0001.wav и p0002.wav")
    args = parser.parse_args()
    spec = yaml.safe_load(Path(__file__).with_name("protocol.yaml").read_text())
    phrases = [p for p in corpus.load(Path(spec["corpus"])) if p.utt_id in spec["utterances"]]
    if [p.utt_id for p in phrases] != spec["utterances"]:
        raise ValueError("идентификаторы в корпусе не совпали с протоколом")
    root = args.out.resolve() / args.engine
    root.mkdir(parents=True, exist_ok=False)
    seed = spec["seed"]
    random.seed(seed)
    np.random.seed(seed)
    processing = parse_effects(spec["processing"])
    if args.engine == "live":
        if not args.live_dir:
            parser.error("для живого контроля нужен --live-dir")
        src_paths = {p.utt_id: (args.live_dir / f"{p.utt_id}.wav").resolve() for p in phrases}
        for path in src_paths.values():
            if manifest.sha256_file(path) == spec["f5"]["reference_sha256"]:
                raise ValueError("референс F5 нельзя использовать как живой контроль")
    else:
        preset = presets.load(spec["presets"][args.engine])
        params = dict(preset.engine_params)
        if args.engine == "f5":
            for value, label in ((args.reference, "reference"), (args.transcript, "transcript")):
                if not value or manifest.sha256_file(value) != spec["f5"][f"{label}_sha256"]:
                    parser.error(f"нужен зафиксированный файл --{label}")
            params.update(speaker_wav=str(args.reference.resolve()),
                          ref_text_file=str(args.transcript.resolve()), device="cpu",
                          generate_params={**spec["f5"]["generation"], "seed": seed})
        engine = registry.create(preset.engine, params)
        engine.ensure_loaded()

    rows, times = [], []
    for phrase in phrases:
        print(args.engine, phrase.utt_id, flush=True)
        if args.engine == "live":
            source = src_paths[phrase.utt_id]
            info = sf.info(source)
            variants = {"live": (source, info.duration)}
        else:
            normalized = text.normalize(phrase.text, **preset.text_params)
            start = perf_counter()
            utterance = engine.say(normalized)
            elapsed = perf_counter() - start
            source = root / f"{phrase.utt_id}.raw.wav"
            sf.write(source, utterance.audio, utterance.sr, subtype="FLOAT")
            start = perf_counter()
            changed = apply_effects(utterance.audio, utterance.sr, processing)
            processing_sec = perf_counter() - start
            processed = root / f"{phrase.utt_id}.processed.wav"
            sf.write(processed, changed, utterance.sr, subtype="FLOAT")
            info = sf.info(source)
            variants = {"raw": (source, info.duration),
                        "processed": (processed, len(changed) / utterance.sr)}
            times.append(dict(utt_id=phrase.utt_id, generation_sec=elapsed,
                              duration_sec=info.duration, generation_rtf=elapsed / info.duration,
                              processing_sec=processing_sec))
        src_hash = manifest.sha256_file(source)
        for variant, (feed, duration) in variants.items():
            for channel_name in spec["channels"]:
                out = channel.apply(feed, root / variant / channel_name, channel_name, phrase.utt_id)
                rows.append(manifest.ManifestRow(
                    utt_id=phrase.utt_id, text=phrase.text,
                    text_normalized=normalized if args.engine != "live" else phrase.text,
                    label=manifest.LABEL_BONAFIDE if args.engine == "live" else manifest.LABEL_SPOOF,
                    engine=args.engine, preset=f"{args.engine}_{variant}", channel=channel_name,
                    path=str(out), sr=channel.TARGET_SR, engine_sr=info.samplerate,
                    duration_sec=duration, sha256=manifest.sha256_file(out), run_id="round5",
                    seed=seed, corpus=Path(spec["corpus"]).stem,
                    engine_params=params if args.engine != "live" else {},
                    processing=[effect.describe() for effect in processing] if variant == "processed" else [],
                    source_path=str(source), source_sha256=src_hash,
                    processed_path=str(feed) if variant == "processed" else None,
                    processed_sha256=manifest.sha256_file(feed) if variant == "processed" else None,
                    generation_sec=elapsed if args.engine != "live" else None,
                    generation_rtf=elapsed / info.duration if args.engine != "live" else None,
                    created_at=manifest.now_iso(),
                ))
    manifest.write(root / "inputs.jsonl", rows)
    (root / "timing.json").write_text(json.dumps(times, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
