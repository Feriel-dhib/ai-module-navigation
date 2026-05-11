"""Application settings for the Ma3ak AI backend."""

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]

# Local folders used by pretrained/offline models.
MODELS_DIR = BASE_DIR / "models"
WHISPER_MODEL_DIR = MODELS_DIR / "whisper"
TTS_MODEL_DIR = MODELS_DIR / "tts"

# Uploaded audio files are stored temporarily before transcription.
UPLOAD_FOLDER = BASE_DIR / "uploads"
MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB — keeps RAM safe on 512 MB instances

# Whisper model size.  "tiny" keeps RAM under Render free-tier limits (~512 MB).
# Override with env var WHISPER_MODEL_NAME (tiny|base|small|medium|large).
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL_NAME", "tiny")

# STT backend: "openai" uses the remote Whisper API (needs OPENAI_API_KEY),
# "local" loads the model in-process, "auto" picks openai if the key exists.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
STT_BACKEND = os.getenv("STT_BACKEND", "auto").strip().lower()
if STT_BACKEND == "auto":
    STT_BACKEND = "openai" if OPENAI_API_KEY else "local"

if STT_BACKEND == "openai" and not OPENAI_API_KEY:
    import logging as _logging
    _logging.getLogger(__name__).warning(
        "STT_BACKEND='openai' but OPENAI_API_KEY is empty — /stt will fail. "
        "Set OPENAI_API_KEY in your Render Environment Variables."
    )

# Langues acceptées pour la transcription (codes ISO 639-1 utilisés par Whisper).
WHISPER_ALLOWED_LANGUAGES = frozenset({"en", "fr", "ar"})

# Air-click gesture thresholds.
# Distance pouce-index normalisée en dessous de laquelle on considère un pinch.
AIR_CLICK_THRESHOLD = 0.05
# Nombre de frames de pinch consécutifs pour passer du `click` au `hold`.
AIR_HOLD_FRAMES = 8
# Déplacement normalisé du poignet entre 2 frames pour considérer un `move`.
# En dessous, le geste est classé `idle` (aucune action requise).
AIR_MOVE_THRESHOLD = 0.025
# Nombre de positions du poignet conservées pour calculer le mouvement.
AIR_HISTORY_LEN = 5
# Au-delà de N requêtes silencieuses pour un client donné, son état est purgé.
AIR_CLIENT_TTL_REQUESTS = 600

# Profils de sensibilité pour les utilisateurs avec handicap moteur :
# `low` = mobilité réduite (gestes amples nécessaires, mouvements fins ignorés),
# `normal` = utilisateur standard,
# `high` = mobilité limitée (gestes minimes acceptés, plus de tolérance).
AIR_CLICK_SENSITIVITY_PROFILES = {
    "low": {
        "click_threshold": AIR_CLICK_THRESHOLD * 0.6,
        "move_threshold": AIR_MOVE_THRESHOLD * 1.8,
        "hold_frames": AIR_HOLD_FRAMES + 4,
    },
    "normal": {
        "click_threshold": AIR_CLICK_THRESHOLD,
        "move_threshold": AIR_MOVE_THRESHOLD,
        "hold_frames": AIR_HOLD_FRAMES,
    },
    "high": {
        "click_threshold": AIR_CLICK_THRESHOLD * 1.4,
        "move_threshold": AIR_MOVE_THRESHOLD * 0.6,
        "hold_frames": max(AIR_HOLD_FRAMES - 3, 3),
    },
}

# Dwell selection (sélection par maintien) — standard pour handicaps moteurs.
# Durée minimale (ms) de focus stable sur un élément pour le sélectionner.
DWELL_DEFAULT_MS = 1500
DWELL_MIN_MS = 600
DWELL_MAX_MS = 5000

# Authentification applicative (Flutter / clients HTTP).
# Si non vide : toutes les routes sauf GET /health exigent la même valeur dans
# l'en-tête ``X-API-Key`` ou ``Authorization: Bearer <clé>``.
# Définir par ex. ``export MA3AK_API_KEY="$(openssl rand -hex 32)"``.
API_KEY = (os.getenv("MA3AK_API_KEY") or os.getenv("API_KEY") or "").strip()

# Flask defaults.
HOST = "0.0.0.0"
PORT = int(os.getenv("PORT", "5001"))
# Production (Render, etc.) : définir FLASK_DEBUG=false ou DEBUG=false.
DEBUG = os.getenv("FLASK_DEBUG", os.getenv("DEBUG", "true")).strip().lower() in (
    "1",
    "true",
    "yes",
)
