"""Speech-to-text utilities — OpenAI API (preferred) or local Whisper."""

import hashlib
import logging
from pathlib import Path
from threading import Lock

import requests as http_requests

from ai_module.config.settings import (
    OPENAI_API_KEY,
    STT_BACKEND,
    WHISPER_ALLOWED_LANGUAGES,
    WHISPER_MODEL_DIR,
    WHISPER_MODEL_NAME,
)

logger = logging.getLogger(__name__)

WHISPER_MODEL_NAME = WHISPER_MODEL_NAME  # re-export for app.py

_EXPECTED_SHA256: dict[str, str] = {
    "tiny": "65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a0366126c1ef",
    "base": "ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e",
}

MODEL_FILENAME_MAP: dict[str, str] = {
    "tiny": "tiny.pt",
    "base": "base.pt",
}
MODEL_FILENAME = MODEL_FILENAME_MAP.get(WHISPER_MODEL_NAME, f"{WHISPER_MODEL_NAME}.pt")
EXPECTED_MODEL_SHA256 = _EXPECTED_SHA256.get(WHISPER_MODEL_NAME, "")

DOWNLOAD_RETRIES = 3
DOWNLOAD_CHUNK_SIZE = 1024 * 1024

_model = None
_model_lock = Lock()

_WHISPER_AVAILABLE: bool = True
try:
    import whisper as _whisper_probe  # noqa: F401
except ImportError:
    _WHISPER_AVAILABLE = False
    if STT_BACKEND == "local":
        logger.warning(
            "STT_BACKEND is 'local' but torch/whisper are not installed. "
            "Install with: pip install -r requirements-local.txt"
        )


class WhisperModelUnavailableError(RuntimeError):
    """Raised when Whisper model cannot be validated/downloaded."""


class UnsupportedSpokenLanguageError(ValueError):
    """Raised when Whisper detects a language outside the allowed set."""


# ---------------------------------------------------------------------------
# Local model helpers
# ---------------------------------------------------------------------------

def _model_path() -> Path:
    return WHISPER_MODEL_DIR / MODEL_FILENAME


def _sha256_for_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(DOWNLOAD_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _is_model_file_valid(path: Path) -> bool:
    if not path.exists() or not path.is_file():
        return False
    if not EXPECTED_MODEL_SHA256:
        return True
    return _sha256_for_file(path) == EXPECTED_MODEL_SHA256


def _download_model_file(path: Path) -> None:
    if not _WHISPER_AVAILABLE:
        raise WhisperModelUnavailableError(
            "torch/whisper are not installed. "
            "Install with: pip install -r requirements-local.txt"
        )
    import whisper as _whisper  # lazy — avoids loading torch when using OpenAI API

    model_url = _whisper._MODELS[WHISPER_MODEL_NAME]  # noqa: SLF001
    temp_path = path.with_suffix(".pt.part")
    if temp_path.exists():
        temp_path.unlink()

    with http_requests.get(model_url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with temp_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
                if chunk:
                    fh.write(chunk)
    temp_path.replace(path)


def ensure_whisper_model_file() -> Path:
    """Validate local model file and repair by re-downloading if needed."""
    if STT_BACKEND == "openai":
        return Path("/dev/null")

    WHISPER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = _model_path()

    if _is_model_file_valid(model_path):
        return model_path

    if model_path.exists():
        model_path.unlink()

    last_error: Exception | None = None
    for _ in range(DOWNLOAD_RETRIES):
        try:
            _download_model_file(model_path)
            if _is_model_file_valid(model_path):
                return model_path
            if model_path.exists():
                model_path.unlink()
            last_error = WhisperModelUnavailableError(
                "Downloaded Whisper model checksum mismatch."
            )
        except Exception as exc:
            last_error = exc
            if model_path.exists():
                model_path.unlink()

    raise WhisperModelUnavailableError(
        "Unable to prepare Whisper model after 3 retries. "
        "Please check network stability and try again."
    ) from last_error


def is_whisper_loaded() -> bool:
    """Return True when local Whisper model is loaded in memory."""
    return _model is not None


def _get_model():
    """Load the local Whisper model once (lazy import to save RAM)."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                if not _WHISPER_AVAILABLE:
                    raise WhisperModelUnavailableError(
                        "torch/whisper are not installed. "
                        "Install with: pip install -r requirements-local.txt"
                    )
                import whisper as _whisper

                ensure_whisper_model_file()
                _model = _whisper.load_model(
                    WHISPER_MODEL_NAME,
                    download_root=str(WHISPER_MODEL_DIR),
                )
    return _model


# ---------------------------------------------------------------------------
# OpenAI API backend
# ---------------------------------------------------------------------------

def _transcribe_openai(audio_path: str) -> dict:
    """Transcribe via the remote OpenAI Whisper API (whisper-1)."""
    if not OPENAI_API_KEY:
        raise WhisperModelUnavailableError(
            "STT_BACKEND is 'openai' but OPENAI_API_KEY is not set. "
            "Add it in the Render dashboard under Environment Variables."
        )

    from openai import OpenAI

    client = OpenAI(api_key=OPENAI_API_KEY, timeout=120.0)
    with open(audio_path, "rb") as audio_file:
        response = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            response_format="verbose_json",
        )

    detected = getattr(response, "language", None)
    text = getattr(response, "text", "") or ""

    if detected and detected not in WHISPER_ALLOWED_LANGUAGES:
        raise UnsupportedSpokenLanguageError(
            "Audio language not supported. Only French, Arabic, and English are allowed. "
            f"Detected: {detected!r}."
        )

    return {"text": text.strip(), "language": detected}


# ---------------------------------------------------------------------------
# Local Whisper backend
# ---------------------------------------------------------------------------

def _transcribe_local(audio_path: str) -> dict:
    """Transcribe with the in-process Whisper model."""
    model = _get_model()
    result = model.transcribe(str(audio_path), language=None, verbose=False)
    detected = result.get("language")

    if detected not in WHISPER_ALLOWED_LANGUAGES:
        raise UnsupportedSpokenLanguageError(
            "Audio language not supported. Only French, Arabic, and English are allowed. "
            f"Detected: {detected!r}."
        )

    return {"text": result.get("text", "").strip(), "language": detected}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def speech_to_text(audio_path: str) -> str:
    """Transcribe an audio file and return the text."""
    return speech_to_text_detailed(audio_path)["text"]


def speech_to_text_detailed(audio_path: str) -> dict:
    """Transcribe an audio file and return ``{"text": str, "language": str|None}``."""
    path = Path(audio_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if STT_BACKEND == "openai":
        logger.info("STT via OpenAI API (whisper-1)")
        return _transcribe_openai(audio_path)

    logger.info("STT via local Whisper model (%s)", WHISPER_MODEL_NAME)
    return _transcribe_local(audio_path)
