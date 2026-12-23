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
5. Загрузите видео или вставьте ссылку на Instagram Reels.
6. После сохранения введите запрос для поиска по своим видео.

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
