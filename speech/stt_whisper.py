"""Speech-to-text utilities using local OpenAI Whisper."""

import hashlib
from pathlib import Path
from threading import Lock

import requests
import whisper

from ai_module.config.settings import (
    WHISPER_ALLOWED_LANGUAGES,
    WHISPER_MODEL_DIR,
    WHISPER_MODEL_NAME,
)


EXPECTED_MODEL_SHA256 = "ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e"
MODEL_FILENAME = "base.pt"
DOWNLOAD_RETRIES = 3
DOWNLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MB


_model = None
_model_lock = Lock()


class WhisperModelUnavailableError(RuntimeError):
    """Raised when Whisper model cannot be validated/downloaded."""


class UnsupportedSpokenLanguageError(ValueError):
    """Raised when Whisper detects a language outside the allowed set."""


def _model_path() -> Path:
    return WHISPER_MODEL_DIR / MODEL_FILENAME


def _sha256_for_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        while True:
            chunk = file_handle.read(DOWNLOAD_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _is_model_file_valid(path: Path) -> bool:
    if not path.exists() or not path.is_file():
        return False
    return _sha256_for_file(path) == EXPECTED_MODEL_SHA256


def _download_model_file(path: Path) -> None:
    model_url = whisper._MODELS[WHISPER_MODEL_NAME]  # pylint: disable=protected-access
    temp_path = path.with_suffix(".pt.part")

    if temp_path.exists():
        temp_path.unlink()

    with requests.get(model_url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with temp_path.open("wb") as file_handle:
            for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
                if chunk:
                    file_handle.write(chunk)

    temp_path.replace(path)


def ensure_whisper_model_file() -> Path:
    """Validate local model file and repair by re-downloading if needed."""
    WHISPER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = _model_path()

    if _is_model_file_valid(model_path):
        return model_path

    if model_path.exists():
        model_path.unlink()

    last_error = None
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
    """Return True when Whisper model is loaded in memory."""
    return _model is not None


def _get_model():
    """Load the Whisper model once and reuse it for all requests."""
    global _model

    if _model is None:
        with _model_lock:
            if _model is None:
                ensure_whisper_model_file()
                _model = whisper.load_model(
                    WHISPER_MODEL_NAME,
                    download_root=str(WHISPER_MODEL_DIR),
                )

    return _model


def speech_to_text(audio_path: str) -> str:
    """
    Transcribe an audio file with Whisper.

    Seules les langues listées dans WHISPER_ALLOWED_LANGUAGES sont acceptées
    (détection automatique sur les ~30 premières secondes, puis rejet si hors liste).

    Args:
        audio_path: Local path to an audio file.

    Returns:
        The transcribed text.
    """
    path = Path(audio_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    details = speech_to_text_detailed(audio_path)
    return details["text"]


def speech_to_text_detailed(audio_path: str) -> dict:
    """Transcribe an audio file and return text + detected language metadata.

    Returns:
        {"text": str, "language": str|None}
    """
    path = Path(audio_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    model = _get_model()
    # language=None : détection automatique (voir whisper.transcribe).
    result = model.transcribe(str(path), language=None, verbose=False)
    detected = result.get("language")
    if detected not in WHISPER_ALLOWED_LANGUAGES:
        raise UnsupportedSpokenLanguageError(
            "Audio language not supported. Only French, Arabic, and English are allowed. "
            f"Detected: {detected!r}."
        )

    return {
        "text": result.get("text", "").strip(),
        "language": detected,
    }
