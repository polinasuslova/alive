FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ALIVE_DATA_DIR=/data \
    MINI_APP_DEV_MODE=0

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 alive \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /data alive \
    && install -d -m 0700 -o alive -g alive /data

COPY requirements-api.txt ./
RUN python -m pip install --no-cache-dir --no-compile -r requirements-api.txt

COPY backend/ ./backend/
COPY frontend/__init__.py frontend/mini_app.py frontend/mini_app.html frontend/telegram_bot.py ./frontend/
COPY frontend/static/ ./frontend/static/
COPY scripts/__init__.py scripts/run_service.py ./scripts/

USER 10001:10001
EXPOSE 8080
STOPSIGNAL SIGTERM
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('PORT', '8080') + '/health', timeout=2).close()"]
CMD ["python", "-m", "scripts.run_service"]
