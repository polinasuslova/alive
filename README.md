# Alive

Alive помогает находить и реализовывать идеи из сохранённых публикаций. Mini App принимает ссылки на Instagram Reels, а бот принимает ссылки и видеофайлы в личном чате.

- **Обработка.** Gemini 3.5 Flash Lite анализирует видео. Gemini Embedding 2 строит вектор из обогащённого текста с 768 измерениями.
- **Хранение.** Публичный анализ хранится в `app:/content/<id>.json`, пользовательское сохранение и трекер — в `app:/users/<user_id>/saves/<id>.json`, анализ приватного видео — в `app:/users/<user_id>/private_content/<id>.json`. Без токена те же каталоги создаются внутри `results/`.
- **Поиск.** В ранжирование Flash Lite через Interactions попадают первые десять кандидатов по cosine similarity. Выдача R4 включает до пяти сохранений с оценкой от 1. При техническом сбое Mini App помечает упрощённую выдачу по cosine с порогом 0.60.
- **Пакетная обработка.** Читает ссылки из буфера обмена, убирает повторы и пропускает сохранения, уже известные по нормализованному URL.

## Структура

```text
backend/
├── processing/    # обработка ролика и адаптивный отбор кадров
├── search/        # эмбеддинги, поиск и ранжирование
└── storage/       # адаптер Яндекс Диска
frontend/
└── prototype/     # два локальных интерфейса Gradio
scripts/
└── run.py         # пакетная обработка на macOS
.env.example
.gitignore
requirements.txt
README.md
```

`_archive/` хранит локальные эксперименты. Git исключает архив, локальные данные, диагностику и секреты.

## Установка

Используйте Python 3.13 и запускайте команды из корня проекта.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-api.txt
```

Установите FFmpeg с командами `ffmpeg` и `ffprobe`. В `requirements-api.txt` уже указан yt-dlp. Для локальных моделей или Gradio отдельно установите `requirements-local.txt`. Qwen включается явно через `ALIVE_VIDEO_ANALYZER=qwen` для анализа или `ALIVE_SEARCH_RERANKER=qwen` для поиска. Для выбранного локального режима нужен запущенный Ollama с соответствующей моделью. Пакетному запуску из буфера обмена на macOS нужна команда `pbpaste`.

## Настройка окружения

Скопируйте `.env.example` в `.env`, если локального файла ещё нет. Укажите `GEMINI_API_KEY` для вызовов Gemini. Для облачного хранения укажите OAuth-токен `YANDEX_DISK_TOKEN` с доступом на чтение и запись в папке приложения. Переменная, заданная в окружении, имеет приоритет над `.env`.

## Локальный запуск

```sh
python -m frontend.prototype.demo          # добавить и обработать одну ссылку
python -m frontend.prototype.search_app    # поиск через Gradio
python -m backend.processing.process_reel  # обработка одной ссылки через CLI
python -m backend.search.search            # поиск через CLI
python -m scripts.run                      # ссылки из буфера обмена macOS
python -m frontend.telegram_bot             # Telegram-бот Alive
```

## Telegram-бот

Скопируйте `.env.example` в `.env` и укажите `TELEGRAM_BOT_TOKEN` от [@BotFather](https://t.me/BotFather). После установки зависимостей запустите:

```sh
python -m frontend.telegram_bot
```

Бот сохраняет ролики, а поиск по свободному запросу доступен в Mini App. Для видео из Telegram хранится `file_id`, по которому бот отправляет оригинал владельцу в личный чат.

Открывайте адрес, который Gradio напечатает в терминале. Интерфейсы доступны на `127.0.0.1`, публичная ссылка отключена. Для поиска сначала обработайте хотя бы одну ссылку с текущей моделью эмбеддингов. Gradio загружает библиотеку поиска при запуске. Для обновления библиотеки перезапустите интерфейс или введите `reload` в CLI поиска.

Оба интерфейса работают с одной библиотекой Яндекс Диска. Прототип рассчитан на локальное использование.

## Telegram Mini App

Основной интерфейс Alive — Mini App внутри Telegram. В `.env` укажите публичный
HTTPS-адрес приложения в `MINI_APP_URL`, затем запустите:

```sh
python -m frontend.mini_app
python -m frontend.telegram_bot
```

Mini App принимает ссылки на Instagram Reels, показывает краткое
описание и ищет сохранённые видео по обычному текстовому запросу. Пользователь
определяется по подписанным `initData` Telegram, поэтому у каждого пользователя
своя папка на Яндекс Диске. Для локальной проверки в браузере можно временно
поставить `MINI_APP_DEV_MODE=1`; перед публикацией это значение нужно вернуть в
`0`.

Для облачного запуска см. [инструкцию Railway](railway_deployment.md).
По умолчанию ссылки Instagram скачиваются через yt-dlp. Для Soclip задайте `ALIVE_REELS_DOWNLOADER=soclip` и `SOCLIP_API_KEY` в окружении.

## Офлайн-проверка

```sh
python -m unittest discover -s tests -p test_search_integration.py -v
python -m unittest discover -s tests -q
git diff --check
```

Сквозной тест использует временное хранилище и подменяет внешние вызовы. Он проверяет путь от сохранения через Mini App и бота до поиска и трекера, включая дедупликацию, раздельный кэш и упрощённый режим.
