# Alive — развёртывание Telegram Mini App на Windows

## 1. Что понадобится

- Windows 10/11 и PowerShell.
- Git: <https://git-scm.com/download/win>
- Python 3.13: <https://www.python.org/downloads/windows/>. При установке включите **Add Python to PATH**.
- Ollama: <https://ollama.com/download/windows>
- FFmpeg: <https://www.gyan.dev/ffmpeg/builds/>
- Tesseract OCR: <https://github.com/UB-Mannheim/tesseract/wiki>
- Аккаунт ngrok: <https://dashboard.ngrok.com/signup>

После установки проверьте команды:

```powershell
git --version
py --version
ffmpeg -version
ffprobe -version
tesseract --version
ollama --version
```

Если команда не найдена, перезапустите PowerShell после установки программы.

## 2. Скачать проект

Откройте PowerShell и выполните:

```powershell
git clone https://github.com/polinasuslova/alive.git
cd alive
```

## 3. Создать окружение и установить зависимости

```powershell
py -3.13 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

При каждом новом запуске проекта сначала выполняйте:

```powershell
cd путь\к\alive
.\.venv\Scripts\Activate.ps1
```

## 4. Установить и запустить модели Ollama

В отдельном окне PowerShell выполните:

```powershell
ollama pull qwen3-vl:4b-instruct
ollama pull qwen3:4b-instruct
ollama serve
```

Если Ollama уже запущена, сообщение о занятом порте можно проигнорировать. Проверьте модели:

```powershell
ollama list
```

При первом запуске дополнительно автоматически загрузится модель эмбеддингов `intfloat/multilingual-e5-small`. Это может занять несколько минут.

## 5. Заполнить `.env`

В корне проекта выполните:

```powershell
Copy-Item .env.example .env
notepad .env
```

Заполните файл так:

```dotenv
YANDEX_DISK_TOKEN=токен_Яндекс_Диска
TELEGRAM_BOT_TOKEN=токен_от_BotFather
MINI_APP_URL=
MINI_APP_DEV_MODE=0
```

Токены:

- `TELEGRAM_BOT_TOKEN` выдаёт [@BotFather](https://t.me/BotFather).
- `YANDEX_DISK_TOKEN` создаётся в [OAuth Яндекс](https://oauth.yandex.ru/).

Файл `.env` нельзя добавлять в Git и отправлять другим людям.

## 6. Запустить Mini App

Откройте **первое** окно PowerShell в папке проекта:

```powershell
cd путь\к\alive
.\.venv\Scripts\Activate.ps1
python -m frontend.mini_app
```

Окно не закрывайте. Локальный адрес приложения: `http://127.0.0.1:8080`.

## 7. Сделать приложение доступным Telegram через ngrok

Установите ngrok с <https://ngrok.com/download/windows> и добавьте токен из раздела [Your Authtoken](https://dashboard.ngrok.com/get-started/your-authtoken):

```powershell
ngrok config add-authtoken ВАШ_NGROK_ТОКЕН
```

Откройте **второе** окно PowerShell и запустите туннель:

```powershell
ngrok http 8080
```

В выводе ngrok найдите HTTPS-адрес, например:

```text
https://example-name.ngrok-free.dev
```

Скопируйте этот адрес в `.env`:

```dotenv
MINI_APP_URL=https://example-name.ngrok-free.dev
```

Окно ngrok не закрывайте. На бесплатном тарифе адрес может измениться после перезапуска — тогда его нужно снова записать в `.env`.

## 8. Запустить Telegram-бота

Откройте **третье** окно PowerShell:

```powershell
cd путь\к\alive
.\.venv\Scripts\Activate.ps1
python -m frontend.telegram_bot
```

Если бот уже запущен в другом окне, сначала остановите старый процесс сочетанием `Ctrl+C`. Одновременно должен работать только один экземпляр бота.

## 9. Проверить работу

1. Откройте в браузере HTTPS-адрес из ngrok — должна открыться страница Alive.
2. Откройте своего бота в Telegram.
3. Отправьте `/start`.
4. Нажмите кнопку открытия Mini App.
5. Вставьте ссылку на Instagram Reels в Mini App или отправьте видеофайл боту в личном чате.
6. В Mini App введите запрос для поиска. Карточка откроет исходную ссылку или предложит получить видео в чате с ботом.

## 10. Что должно быть запущено одновременно

Для работы пользователей нужны четыре процесса:

1. Ollama.
2. Mini App: `python -m frontend.mini_app`.
3. ngrok: `ngrok http 8080`.
4. Telegram-бот: `python -m frontend.telegram_bot`.

Все пользователи работают через один запущенный компьютер, но сохранённые видео разделяются по Telegram-пользователям.

## Частые проблемы

### «Не удалось подключиться к Ollama»

Запустите Ollama или выполните в отдельном окне:

```powershell
ollama serve
```

### Mini App не открывается в Telegram

Проверьте, что ngrok запущен, HTTPS-адрес в `.env` актуальный, а Telegram-бот был перезапущен после изменения `MINI_APP_URL`.

### Видео долго обрабатывается

Первый запуск медленнее из-за загрузки моделей. Также обработка выполняется последовательно: сообщение «Видео добавлено в очередь» означает, что ролик ждёт своей очереди.

### Нужно проверить страницу в обычном браузере

Временно установите в `.env`:

```dotenv
MINI_APP_DEV_MODE=1
```

Перезапустите Mini App. После проверки верните `MINI_APP_DEV_MODE=0` и снова перезапустите Mini App.

## Хранилище, дедупликация и миграция

Оба входа используют числовой Telegram ID. Одна запись публичного ролика хранится в `app:/content/{content_id}.json`. Пользовательские сохранения лежат в `app:/users/{user_id}/saves/{content_id}.json`. Анализ загруженного файла находится только в `app:/users/{user_id}/private_content/{content_id}.json`. Ролики, отправленные напрямую боту, можно повторно получить в личном чате, отправив тот же файл. Бот отправляет его по сохранённому `file_id`. Новые загрузки файлов через форму Mini App отключены. Анализ старых файлов остаётся в поиске, карточка сообщает, если оригинал недоступен.

Без токена каталоги `content` и `users` создаются внутри `results/`. На одном компьютере бот, Flask и скрипт миграции используют файлы блокировок в `results/.locks/` своего рабочего проекта. Запускайте оба сервиса из одной копии проекта с одинаковой конфигурацией хранилища. На macOS используется `flock`, на Windows — блокировка диапазона файла. Локальному каталогу нужна файловая система с поддержкой жёстких ссылок, например APFS или NTFS. Блокировки действуют между процессами на одном компьютере.

Старые JSON остаются на прежних путях. Для переноса составьте JSON-файл соответствий вручную. Ключ — путь относительно старого каталога `results` или `app:/saves`. В значении укажите проверенный Telegram ID владельца. Для старого вложения Telegram можно дополнительно указать подтверждённый `file_unique_id`, если он известен.

```json
{
  "old_reel.json": {"user_id": 123456789},
  "old_username/telegram_old.json": {
    "user_id": 123456789,
    "file_unique_id": "example_unique_id"
  }
}
```

Локальная проверка плана из корня проекта:

```sh
python -m scripts.migrate_saves --source-local results --target-local results --owners owners.json --dry-run
```

Для просмотра плана на Яндекс Диске используйте `--source-yandex --target-yandex` вместо двух локальных параметров. В этом режиме скрипт читает Яндекс Диск. Источник и назначение можно выбирать независимо.

Проверьте строки `planned`, `unmapped`, `conflicts` и `errors`. После проверки плана замените `--dry-run` на `--apply`. Скрипт создаёт только отсутствующие файлы, сохраняет готовый анализ и embedding и пропускает неназначенные записи. Если для одного Reels встречаются разные версии анализа, конфликтующая копия остаётся в исходном каталоге и выводится в отчёте. При отсутствии исходной даты `saved_at` будет `null`. Приватный ролик, у которого в старом JSON есть только `file_id`, можно перенести и искать, но без `file_unique_id` его нельзя сопоставить с новым вложением до анализа.


## Трекер и оригиналы

Даты плана и выполнения хранятся в JSON сохранения пользователя. Mini App читает их при открытии и при возвращении на вкладку. Ранее сохранённые в браузере отметки переносятся при открытии, если карточку можно однозначно сопоставить с сохранением по ID или исходной ссылке и на сервере ещё нет состояния трекера. Настройки интерфейса — запрос, фильтры и выбранный день календаря — остаются на устройстве.

В сохранении используются поля `status` (`saved`, `planned` или `done`), `planned_date` и `completed_date`. Формат даты — `YYYY-MM-DD`. У старого JSON без этих полей статус `saved`, обе даты пустые. Для нового анализа общий или приватный JSON содержит `analysis_metadata` с версиями структуры, пайплайна и промпта, провайдером, моделью и временем анализа в UTC.

- `GET /api/saves` загружает карточки и трекер текущего пользователя.
- `PATCH /api/saves/{content_id}` меняет статус и соответствующую дату. Для `planned` передайте `planned_date`, для `done` — `completed_date`, для `saved` достаточно статуса. Повторный `done` сохраняет первую дату.
- `POST /api/saves/{content_id}/original` возвращает исходную ссылку или отправляет файл в личный чат Telegram владельца по сохранённому `file_id`. Для этого владелец должен иметь открытый личный чат с тем же ботом.

API определяет владельца по подписанным данным запуска Telegram. Сессия действует до 24 часов с момента открытия Mini App. Локальный dev-режим работает для запросов к loopback, вход через публичный туннель требует Telegram. При обновлении трекера процесс блокирует JSON сохранения, перечитывает его и обновляет только поля трекера. При смене устройства записи видны после открытия или повторной активации Mini App.
