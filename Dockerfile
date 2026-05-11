# Image pour Render (ou tout hôte Docker). PYTHONPATH=/app → paquet ai_module.
FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY . /app/ai_module/

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
ENV FLASK_DEBUG=false
ENV PORT=5001

EXPOSE 5001

# Un seul worker : Whisper/MediaPipe chargés en mémoire (évite de doubler la RAM).
# --threads 1 : sur Render gratuit (~512 Mo), 2 threads peut faire pic mémoire + restart OOM.
# timeout élevé pour /stt et /eye-navigation.
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 1 --timeout 420 ai_module.api.app:app"]
