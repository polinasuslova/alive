# Развёртывание Alive на Railway

Один сервис и одна реплика запускают Gunicorn и существующего Telegram-бота. Gunicorn использует один worker и четыре потока. Статусы задач Mini App хранятся в памяти этого worker и сбрасываются при перезапуске.

## Настройка в Railway

1. Создайте проект и выберите **Deploy from GitHub repo**. Подключите репозиторий Alive, ветку `main` и корень репозитория. Railway обнаружит `Dockerfile`. Оставьте **Start Command** пустым, количество реплик — **1**, **Serverless** выключенным, **Restart Policy** — **On Failure**. У polling-бота должен быть постоянно работающий процесс. [Dockerfile](https://docs.railway.com/builds/dockerfiles)
2. Прикрепите Volume к этому же сервису и задайте **Mount Path** `/data`. В **Settings → Networking → Public Networking** выберите **Generate Domain**. Используйте порт сервиса, указанный в `PORT`, или задайте `PORT=8080` и выберите целевой порт 8080. [Volumes](https://docs.railway.com/volumes) · [Домены](https://docs.railway.com/networking/domains/working-with-domains)
3. Задайте переменные сервиса по таблице. В **Settings → Deploy** задайте **HTTP Healthcheck Path** `/health`. Запрос должен возвращать HTTP 200 и JSON `{"status":"ok"}`. Проверка обращается только к Flask. [Переменные](https://docs.railway.com/variables) · [Healthchecks](https://docs.railway.com/deployments/healthchecks)
4. Остановите локальный экземпляр бота через `Ctrl+C` и убедитесь, что другого polling-процесса с тем же токеном нет. Примените настройки и запустите деплой. В **Deploy Logs** проверьте старт Gunicorn и бота, затем откройте `https://<ваш-домен>/health`. Отправьте существующему боту `/start` и нажмите **«Открыть Alive»** в новом сообщении. Адрес кнопки берётся из `MINI_APP_URL`. [Логи и конфигурация сервиса](https://docs.railway.com/platform/advanced-concepts)
5. Для проверки после запуска откройте Mini App из Telegram, сохраните новое тестовое видео, найдите его, измените статус трекера и запросите оригинал. Для проверки изоляции откройте приложение со второго аккаунта.

## Переменные сервиса

| Переменная | Значение и назначение |
| --- | --- |
| `TELEGRAM_BOT_TOKEN` | Секрет. Токен существующего бота для polling, проверки подписи Mini App и отправки оригиналов. |
| `GEMINI_API_KEY` | Секрет. Ключ Gemini для анализа, embeddings и реранкинга. |
| `ALIVE_REELS_DOWNLOADER` | `ytdlp` по умолчанию. Значение `soclip` переключает загрузку ссылок Instagram на Soclip. |
| `SOCLIP_API_KEY` | Секрет. Нужен при `ALIVE_REELS_DOWNLOADER=soclip`. |
| `YANDEX_DISK_TOKEN` | Секрет. OAuth-токен приложения с доступом на чтение и запись в папке приложения Яндекс Диска. Пустое значение включает локальное JSON-хранилище в `/data`. |
| `MINI_APP_URL` | Публичный HTTPS-адрес этого сервиса, который отправляет бот. |
| `MINI_APP_DEV_MODE` | `0`. Контейнер также принудительно отключает dev-вход при старте. |
| `ALIVE_DATA_DIR` | `/data`. Общий каталог для SQLite-квоты, блокировок и кэшей обоих процессов. |
| `RAILWAY_RUN_UID` | `0` при использовании Railway Volume. Launcher назначит владельца каталога и сбросит привилегии до UID/GID 10001 перед запуском обоих процессов. |
| `RAILWAY_DEPLOYMENT_DRAINING_SECONDS` | `40`. Даёт launcher время обработать SIGTERM и завершить процессы. Launcher ждёт до 30 секунд перед принудительной остановкой. |
| `RAILWAY_DEPLOYMENT_OVERLAP_SECONDS` | `0`. Достаточно значения по умолчанию. |
| `PORT` | Railway задаёт автоматически. Можно указать `8080` явно, если нужно заранее выбрать целевой порт публичного домена. |

Volume должен быть доступен UID/GID 10001 и поддерживать SQLite, файловые блокировки и атомарные операции записи. Bootstrap меняет владельца только корневого каталога данных. При восстановлении Volume из резервной копии сохраните права на вложенные файлы. Временные видео создаются вне Volume. Обработка удаляет их в конце, а launcher убирает оставшиеся временные файлы при штатной остановке. [Права Railway Volume](https://docs.railway.com/volumes#permissions) · [Переменные Railway](https://docs.railway.com/variables/reference)

Текущий формат Яндекс Диска использует `app:/content/` и `app:/users/<telegram_id>/`. Старые плоские записи в `app:/saves/` остаются на своих местах и не появляются в Mini App. Для уже перенесённых карточек поиск по смыслу требует совместимых enriched-векторов Gemini Embedding 2. Для этого развёртывания достаточно начать с новых сохранений.

## Soclip для Instagram Reels

В **Variables** установите `ALIVE_REELS_DOWNLOADER=soclip` и добавьте `SOCLIP_API_KEY` как секрет, затем примените настройки деплоя. Alive отправляет один запрос Soclip для нового анализа публичного Reels. Повторное сохранение ролика с готовым анализом использует существующую запись. Автоматических повторов Soclip и переключения провайдеров при сбое нет. Успешное получение ссылки может израсходовать кредиты, даже если следующий этап загрузки или проверки файла завершится ошибкой. [Контракт Soclip](https://soclip.dev/guides/download-instagram-reels-python)

В Deploy Logs найдите `reels_download` с `"provider": "soclip"`. Этапы `resolve` и `download_mp4` связаны по `download_id`. В записи есть HTTP-статус, время этапа, размер файла, счётчики кредитов из ответа и код ошибки. `credits_exhausted` соответствует HTTP 402. Для загрузки принимаются подписанный HTTPS-адрес Soclip и публичные CDN Instagram/Meta. Проверка MP4 выполняется локально через ffprobe. Лимит загрузки — 100 МиБ.

## Остановка и возобновление

Чтобы остановить вычисления, откройте **Deployments → ⋯ → Remove** у активного деплоя и убедитесь, что активный экземпляр исчез. Если новые push не должны запустить сервис снова, отключите GitHub autodeploy. Сохраните Volume для следующего запуска. За сохранённый Volume и подписку может продолжаться оплата. Для возобновления используйте **Redeploy**. [Остановка деплоя](https://docs.railway.com/deployments/deployment-actions) · [GitHub autodeploy](https://docs.railway.com/deployments/github-autodeploys) · [Тарификация](https://docs.railway.com/pricing/faqs)

## Локальная проверка

Из корня проекта в Python 3.13:

```bash
python -m pip install -r requirements-api.txt
python -m unittest discover -s tests -v
git diff --check
```

С запущенным Docker:

```bash
docker build -t alive-railway:local .
docker run --rm --network none \
  --mount "type=bind,source=$PWD/tests,target=/app/tests,readonly" \
  alive-railway:local python -m unittest discover -s /app/tests -p test_server_startup.py -v
```

Контейнерная проверка запускает Gunicorn, обращается к `/health` по внутреннему loopback и подменяет бот тестовым процессом. Для тестов используются фиктивные переменные и временное хранилище.
