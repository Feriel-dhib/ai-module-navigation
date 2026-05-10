"""Download and validate the local Whisper base model file."""

import sys
from pathlib import Path


if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from ai_module.speech.stt_whisper import ensure_whisper_model_file


def main() -> int:
    """Download and validate Whisper model file with retry."""
    try:
        model_path = ensure_whisper_model_file()
        print(f"Whisper model is ready: {model_path}")
        return 0
    except Exception as exc:
        print(f"Failed to prepare Whisper model: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
