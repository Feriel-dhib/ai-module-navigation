# Image pour Render (ou tout hôte Docker). PYTHONPATH=/app → paquet ai_module.
# v3 — sans torch/whisper local, STT via OpenAI API.
FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    espeak-ng \
    ffmpeg \
    libespeak-ng1 \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && pip cache purge 2>/dev/null; true

COPY . /app/ai_module/

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
ENV FLASK_DEBUG=false
ENV PORT=5001

EXPOSE 5001

# 1 worker / 1 thread — optimisé pour Render free tier (~512 Mo RAM).
# Pas de torch en mémoire : STT via OpenAI API, vision via MediaPipe (léger).
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 1 --timeout 120 --graceful-timeout 30 --max-requests 200 --max-requests-jitter 20 ai_module.api.app:app"]
