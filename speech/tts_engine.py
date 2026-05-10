"""Offline text-to-speech utilities using pyttsx3."""

from threading import RLock

import pyttsx3


_engine = None
_engine_lock = RLock()


def _get_engine():
    """Initialize the TTS engine once and reuse it."""
    global _engine

    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = pyttsx3.init()

    return _engine


def speak(text: str) -> None:
    """
    Speak text using the local offline TTS engine.

    Args:
        text: Text that should be spoken aloud.
    """
    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    # pyttsx3 is not fully thread-safe, so protect engine usage.
    with _engine_lock:
        engine = _get_engine()
        engine.say(text)
        engine.runAndWait()
