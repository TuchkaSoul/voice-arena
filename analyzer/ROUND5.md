# Что изменил спектральный каскад в пятом раунде

На [записях повторного прогона](../synth/experiments/round5/repeat/README.md)
каскад обнаружил 17 синтетических файлов, которые пропустила нейросеть.
Те же два правила дали 6 ложных тревог на живой речи. Результат одинаков
для обеих версий анализатора при запуске в одном окружении.

| Записи | Нейросеть дала `model_score > 0.5` | Каскад дал `spoof` | Решение изменилось |
| --- | ---: | ---: | ---: |
| Piper | 7/12 | 12/12 | 5 |
| F5 | 0/12 | 12/12 | 12 |
| Живая речь | 0/6 | 6/6 | 6 |

Из 17 дополнительных обнаружений 11 дало правило `flatness > 0.55`
(сглаживание), ещё 6 — `flatness < 0.20` (артефакты). На живом контроле
первое правило дало 4 ложные тревоги в WAV и Opus, второе — 2 в MP3.
Это две фразы одного диктора в трёх
кодировках. Для настройки порогов нужны записи других дикторов.

## Сравнение версий

Для `904e1e6` и `f4d064c` (анализатор из `05a11cb` с проверкой манифеста)
сверили 30 пар по SHA-256 аудио. Совпали все итоговые баллы, вердикты
и сработавшие правила. Максимальная разница `model_score` составила
менее 0,000002. Ни одна оценка не пересекла порог 0,5.

Оба запуска выполнены на CPU в Windows с Python 3.13.2, PyTorch 2.7.0+cu128,
Transformers 4.57.6 и ONNX Runtime 1.30.0. Веса Wav2Vec2 совпали с
[протоколом](../synth/experiments/round5/repeat/provenance.json).
Локальный Silero VAD отличался от архивного. Его SHA-256 в обоих запусках
`1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`.

В [архивном запуске команды](../synth/experiments/round5/repeat/analysis.jsonl)
нейросеть также отметила 7 из 24 синтетических файлов, но это были 6 Piper
и 1 F5. При попарной сверке у четырёх файлов оценки оказались по разные
стороны порога. Итоговые вердикты совпали во всех 30 случаях. В архиве
отличались и VAD, и версии библиотек, поэтому причина расхождения неизвестна.

## Как повторить

Из каталога `analyzer/` с локальными весами и зависимостями обеих частей
проекта выполните команды в Bash. Для каждой версии сверяйте `audio_sha256`
в JSONL и хэши моделей в соседнем файле `.metadata.json`.

```bash
set -eo pipefail
data=../synth/experiments/round5/repeat
for rev in 904e1e6 f4d064c; do
  run="results/$rev"
  mkdir -p "$run"
  git -C .. archive "$rev" analyzer/main.py analyzer/provenance.py \
    analyzer/report.py analyzer/analyzer | tar -x -C "$run"
  python "$run/analyzer/main.py" --device cpu --threshold 0.5 \
    --manifest "$data/inputs.jsonl" --manifest-root "$data" --jsonl "$run/out.jsonl"
  python ../synth/main.py evaluate --manifest "$data/inputs.jsonl" --root "$data" \
    --results "$run/out.jsonl" --by-dataset --model-threshold 0.5
done
```
