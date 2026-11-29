# Протокол пятого раунда

Две фразы `p0001` и `p0002` из `corpus/phrases_v1.txt`. Piper и F5
генерируют каждую фразу один раз с seed 2207. Для каждого выхода
сравниваются исходник и фиксированная цепочка highpass 65 Гц →
tempo 1,05. Все ветви проходят штатные WAV, MP3 64 кбит/с и Opus
24 кбит/с. Полные параметры и хэши зафиксированы в `protocol.yaml`.

Показатели включают расхождения Whisper Base с текстом, наличие
последних двух слов, длительность, перегрузку, уровни, спектрограммы,
время генерации и обработки, RTF и решения детектора при пороге 0,5.
Автоматическое распознавание дополняют слепые оценки разборчивости,
естественности и артефактов. Для ложных тревог используются отдельно
записанные по согласию фразы вне сессии записи референса F5. Повторные
кодирования учитываются по каналам. Они зависимы от одного исходника.

Раунд считается полным после получения независимых живых записей
и слепых оценок. Победитель требует согласованных до оценки
критериев. При их отсутствии публикуются измерения без победителя.

Из `synth/` в соответствующем окружении:

```bash
PYTHONPATH=. python experiments/round5/generate.py piper --out /tmp/round5
PYTHONPATH=. python experiments/round5/generate.py f5 --out /tmp/round5 \
  --reference path/to/reference.wav --transcript path/to/reference.txt
PYTHONPATH=. python experiments/round5/generate.py live --out /tmp/round5 \
  --live-dir path/to/independent-recordings
```

Из `analyzer/` с локальными весами, сверенными с протоколом:

```bash
python main.py --manifest /tmp/round5/piper/inputs.jsonl /tmp/round5/f5/inputs.jsonl \
  /tmp/round5/live/inputs.jsonl --threshold 0.5 --device cpu \
  --vad-path path/to/silero_vad.onnx --model-path path/to/wav2vec2 \
  --jsonl /tmp/round5/analysis.jsonl
```

Если живые записи ещё не готовы, исключите их манифест и обозначьте
синтетическую часть как предварительную. Веса и голосовые файлы
хранятся локально.
