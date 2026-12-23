# Эксперимент Alive с Gemini

Рабочая интеграция и сравнение поиска описаны в [инструкции по рабочему Gemini и embeddings](embedding_experiment.md).

Эксперимент запускается отдельно от бота, Mini App и локальных моделей. Он передаёт целый видеофайл со звуком в Gemini Developer API и проверяет результат существующей Pydantic-схемой `ReelAnalysis`. Отдельный промпт меняет только инструкции о входе. Правила описания, `suggested_action` и `search_text` общие с Qwen. Gemini не генерирует embeddings. Рабочие сохранения и индекс поиска в эксперименте не участвуют.

## Установка и запуск на macOS

Из корня Alive:

```bash
brew install ffmpeg  # Если ffprobe ещё не установлен
python3 -m venv .venv-gemini
source .venv-gemini/bin/activate
python -m pip install -r requirements-gemini.txt
```

Команды ниже читают `GEMINI_API_KEY` из существующего `.env` или окружения. Команда `models` выполняет запросы списка моделей без видео. Доступность модели для конкретного проекта подтверждается только запросом анализа.

```bash
python -m scripts.gemini_experiment models
python -m scripts.gemini_experiment analyze '/path/to/clip.mp4'
python -m scripts.gemini_experiment analyze 'https://www.instagram.com/reel/SHORTCODE/'
```

Список `videos.txt` принимает один путь MP4 или прямой URL Reels на строку. Пустые строки и комментарии с `#` пропускаются. Относительные пути считаются от текущего рабочего каталога.

```bash
python -m scripts.gemini_experiment analyze --list videos.txt --max-requests 5
python -m scripts.gemini_experiment analyze '/path/to/clip.mp4' --max-requests 3 \
  --model gemini-3.5-flash-lite --model gemini-3.1-flash-lite
python -m scripts.gemini_experiment analyze '/path/to/clip.mp4' --max-requests 6 \
  --preset A --preset B --preset C --preset D --preset E
python -m scripts.gemini_experiment analyze '/path/to/clip.mp4' \
  --mode static --fps 2 --resolution high --max-duration 180
```

`--max-requests` ограничивает число вызовов анализа с учётом повторов за запуск и обязателен для списка или сравнения. По умолчанию бюджет равен одному вызову анализа. Для повторов оставьте запас сверх числа сравниваемых вариантов. `--max-api-calls` ограничивает операции SDK, включая Files API, значение по умолчанию — 60. `--retries` принимает 0–2, по умолчанию — 1. `--timeout` задаёт таймаут HTTP в секундах, `--file-wait` — время ожидания обработки файла. Ролики длиннее `--max-duration` отклоняются целиком. По умолчанию лимит равен 180 секундам.

## Модели и режимы

Используется синхронный Interactions API `v1beta` с `store=false` и JSON Schema. GenerateContent поддерживает статический мультимодальный запрос, а управление режимом `processing` для каждой части видео и телеметрия agentic-навигации документированы для Interactions API. [Видео](https://aistudio.google.com/docs/video-understanding#agentic-video-understanding) · [Модели Interactions](https://aistudio.google.com/docs/interactions-overview#supported-models-agents) · [JSON Schema](https://aistudio.google.com/docs/structured-output)

| ID модели | Static 1/2/3 FPS, low/high | Agentic | Auto |
| --- | --- | --- | --- |
| `gemini-3.5-flash-lite` | Да | Да | Да |
| `gemini-3.8-flash` | Да | Да | Да |
| `gemini-4-hydrogen` | Да | Да | Да |
| `gemini-helium` | Да | Да | Да |
| `gemini-3.1-flash-lite` | Да | — | — |

Пресеты A, B и C задают соответственно Static 1 FPS low, Static 1 FPS high и Static 3 FPS low. D задаёт Agentic, E — Auto. По умолчанию используется A. В Agentic и Auto FPS задаёт провайдер. `resolution` отправляется отдельным полем видео, если указано явно. В пресетах D и E оно опущено. [Разрешение мультимедиа](https://aistudio.google.com/docs/media-resolution)

Inline используется для разового анализа файла до 14 МБ и короче минуты. Порог оставляет место для base64 и JSON в теле запроса. Для крупных, длительных или повторно используемых роликов, а также для Agentic и Auto применяется Files API. При сравнении CLI один раз скачивает Reels и один раз загружает файл. Временная локальная копия удаляется по завершении, исходный пользовательский MP4 остаётся на месте. CLI удаляет удалённый файл в `finally`. При неудачной очистке запуск останавливается и записывает имя файла для проверки. У Google загруженные файлы имеют срок жизни 48 часов. [Files API](https://aistudio.google.com/docs/files#delete-uploaded)

## Результаты и стоимость

В `artifacts/gemini_experiments/<UTC>-<id>/` создаются:

- `run.json` с настройками, количеством запросов, временем запуска и причиной остановки.
- `video-001.json` с идентификатором, исходной ссылкой, длительностью, размером, способом передачи, временем скачивания и общими операциями Files API.
- `video-001-case-01.json` с настройками варианта, проверенным JSON анализа, версиями, фактической моделью по ответу, счётчиками токенов, затратами и ошибками.
- `summary.csv` с одной строкой на вариант. Общие метрики скачивания, загрузки и очистки повторяются в строках одного видео для сравнения. Для общих итогов используйте раздельные JSON или `run.json`. Для inline отдельное время загрузки недоступно и входит в длительность запроса анализа. Если в ответе есть обе серверные отметки времени, их разность записывается отдельно как `server_interaction_seconds`.

Цены взяты из стандартного платного тарифа Google и записаны в `backend/processing/gemini_pricing.json` с датой проверки. Расчёт использует фактическую разбивку Gemini. Кэшированный ввод вычитается из обычного и считается по кэш-тарифу. Tool-use добавляется к входу, а thinking — к выходу. Для 3.1 Flash-Lite аудио учитывается отдельно. При неизвестной модели, отсутствующих счётчиках или несогласованной разбивке сумма остаётся пустой с указанием причины. Расчёт охватывает ответ с доступной телеметрией. У неудачных попыток без usage стоимость неизвестна. [Тарифы](https://aistudio.google.com/docs/pricing) · [Учёт токенов](https://aistudio.google.com/docs/tokens)

RPM, TPM и RPD ограничиваются локально в пределах запуска. Фактические квоты действуют на весь проект, включая запросы из AI Studio и из других процессов. В Static резерв TPM до запроса приблизительный, в Auto и Agentic резервируется весь минутный лимит. При 429 повтор возможен только при явной подсказке сервера о небольшой задержке без признака дневного лимита. Если лимит всё ещё недоступен, запуск останавливается. [Квоты Gemini](https://aistudio.google.com/docs/rate-limits)

## Как сравнивать качество

Начните с A на коротких роликах с заранее выписанными фактами, которые важны для поиска. Для клипов с мелким текстом сравните A и B. Для быстро меняющихся субтитров сравните A и C. Затем на тех же роликах сравните D и E. Оцените точность названий, долю пропущенных фактов, выполнимость `suggested_action` и качество выдачи по заранее заданным запросам на `search_text` с текущей моделью embeddings. Сопоставьте качество с медианной задержкой и стоимостью. Для первых проб используйте публичные или специально подготовленные ролики. [Условия использования Gemini API](https://aistudio.google.com/docs/terms)
