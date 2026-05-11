"""Offline text-to-speech utilities using pyttsx3."""

import logging
from threading import RLock

logger = logging.getLogger(__name__)

try:
    import pyttsx3
except Exception:
    pyttsx3 = None  # type: ignore[assignment]
    logger.warning("pyttsx3 unavailable — /tts endpoint will return 503.")


_engine = None
_engine_lock = RLock()


def _get_engine():
    """Initialize the TTS engine once and reuse it."""
    global _engine

    if pyttsx3 is None:
        raise RuntimeError(
            "TTS engine is not available on this server (pyttsx3 missing or espeak not installed)."
        )

    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = pyttsx3.init()

    return _engine


def speak(text: str) -> None:
    """Speak text using the local offline TTS engine."""
    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    with _engine_lock:
        engine = _get_engine()
        engine.say(text)
        engine.runAndWait()
