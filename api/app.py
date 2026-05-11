"""Flask entry point for the Ma3ak AI backend."""

import logging
import os
import sys
import uuid
from pathlib import Path
from secrets import compare_digest
from time import perf_counter
from collections import defaultdict, deque
from datetime import datetime, timezone
from threading import Lock

from flask import Flask, jsonify, request
from werkzeug.utils import secure_filename

_DEPLOY_VERSION = "3.0.0-openai-stt"


# Allow running this file directly with: python ai_module/api/app.py
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from ai_module.config.settings import (
    API_KEY,
    DEBUG,
    HOST,
    MAX_CONTENT_LENGTH,
    PORT,
    STT_BACKEND,
    UPLOAD_FOLDER,
    WHISPER_ALLOWED_LANGUAGES,
)
from ai_module.core.adaptive_controller import adapt_interface
from ai_module.core.voice_intent import (
    default_blind_commands,
    match_intent,
    screen_summary,
)
from ai_module.speech.stt_whisper import (
    WHISPER_MODEL_NAME,
    UnsupportedSpokenLanguageError,
    WhisperModelUnavailableError,
    ensure_whisper_model_file,
    is_whisper_loaded,
    speech_to_text_detailed,
)
from ai_module.speech.tts_engine import speak
from ai_module.vision.air_click.air_click import (
    detect_air_click,
    dwell_select,
    reset_dwell,
)
from ai_module.vision.eye_navigation.eye_controller import process_eye_navigation
from ai_module.vision.sign_language.predictor import predict_sign

logger = logging.getLogger(__name__)


def _extract_client_api_key() -> str:
    """Read API key from ``X-API-Key`` or ``Authorization: Bearer``."""
    raw = request.headers.get("X-API-Key")
    if raw:
        return raw.strip()
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def _api_keys_match(provided: str, expected: str) -> bool:
    if not provided or not expected:
        return False
    pa = provided.encode("utf-8")
    eb = expected.encode("utf-8")
    if len(pa) != len(eb):
        return False
    return compare_digest(pa, eb)


# ---------------------------------------------------------------------------
# Lightweight in-memory voice monitoring (STT / Intent).
# ---------------------------------------------------------------------------
_VOICE_METRICS_WINDOW_MINUTES = 60
_voice_metrics_lock = Lock()
_voice_metrics: dict[str, deque[dict]] = {
    "stt": deque(maxlen=_VOICE_METRICS_WINDOW_MINUTES),
    "intent": deque(maxlen=_VOICE_METRICS_WINDOW_MINUTES),
}


def _minute_bucket_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M")


def _record_voice_metric(
    stream: str,
    *,
    outcome: str,
    elapsed_ms: int,
    status_code: int,
) -> None:
    """Record one STT/Intent event in a per-minute bucket."""
    bucket = _minute_bucket_now()
    with _voice_metrics_lock:
        q = _voice_metrics.setdefault(stream, deque(maxlen=_VOICE_METRICS_WINDOW_MINUTES))
        if not q or q[-1]["bucket"] != bucket:
            q.append(
                {
                    "bucket": bucket,
                    "requests": 0,
                    "success": 0,
                    "client_error": 0,
                    "server_error": 0,
                    "avg_latency_ms": 0.0,
                }
            )
        item = q[-1]
        item["requests"] += 1
        if outcome == "success":
            item["success"] += 1
        elif outcome == "client_error":
            item["client_error"] += 1
        else:
            item["server_error"] += 1
        # Running average latency.
        n = item["requests"]
        item["avg_latency_ms"] = round(
            ((item["avg_latency_ms"] * (n - 1)) + max(0, int(elapsed_ms))) / n,
            2,
        )


def _metrics_summary(stream: str) -> dict:
    with _voice_metrics_lock:
        rows = list(_voice_metrics.get(stream, []))
    if not rows:
        return {
            "stream": stream,
            "window_minutes": _VOICE_METRICS_WINDOW_MINUTES,
            "totals": {
                "requests": 0,
                "success": 0,
                "client_error": 0,
                "server_error": 0,
                "success_rate": 0.0,
                "avg_latency_ms": 0.0,
            },
            "by_minute": [],
        }

    totals = defaultdict(float)
    for row in rows:
        totals["requests"] += row["requests"]
        totals["success"] += row["success"]
        totals["client_error"] += row["client_error"]
        totals["server_error"] += row["server_error"]
        totals["latency_weighted_sum"] += row["avg_latency_ms"] * row["requests"]

    req = int(totals["requests"])
    success = int(totals["success"])
    avg_latency = (totals["latency_weighted_sum"] / req) if req > 0 else 0.0
    success_rate = (success / req) if req > 0 else 0.0
    return {
        "stream": stream,
        "window_minutes": _VOICE_METRICS_WINDOW_MINUTES,
        "totals": {
            "requests": req,
            "success": success,
            "client_error": int(totals["client_error"]),
            "server_error": int(totals["server_error"]),
            "success_rate": round(success_rate, 4),
            "avg_latency_ms": round(avg_latency, 2),
        },
        "by_minute": rows,
    }


def create_app() -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
    app.config["WHISPER_READY"] = False

    try:
        ensure_whisper_model_file()
        app.config["WHISPER_READY"] = True
    except WhisperModelUnavailableError:
        logger.exception("Whisper model failed integrity check at startup.")

    @app.before_request
    def require_api_key_when_configured():
        if not API_KEY:
            return None
        if request.method == "OPTIONS":
            return None
        if request.method == "GET" and request.path == "/health":
            return None
        if _api_keys_match(_extract_client_api_key(), API_KEY):
            return None
        return jsonify({"error": "Invalid or missing API key."}), 401

    @app.errorhandler(413)
    def file_too_large(_error):
        return jsonify({"error": "Uploaded file is too large."}), 413

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify(
            {
                "status": "ok",
                "version": _DEPLOY_VERSION,
                "api_key_required": bool(API_KEY),
                "stt_backend": STT_BACKEND,
                "openai_key_set": bool(os.getenv("OPENAI_API_KEY", "").strip()),
                "whisper_loaded": is_whisper_loaded(),
                "whisper_model": WHISPER_MODEL_NAME,
                "whisper_languages": sorted(WHISPER_ALLOWED_LANGUAGES),
                "tts_engine": "pyttsx3",
                "air_click_loaded": True,
                "sign_language_loaded": True,
                "intent_router_loaded": True,
            }
        )

    @app.route("/voice-metrics", methods=["GET"])
    def voice_metrics():
        """Expose lightweight STT/Intent metrics over the last 60 minutes."""
        stt = _metrics_summary("stt")
        intent = _metrics_summary("intent")
        return jsonify(
            {
                "status": "ok",
                "timezone": "UTC",
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "streams": {
                    "stt": stt,
                    "intent": intent,
                },
            }
        )

    @app.route("/stt", methods=["POST"])
    def stt():
        """Transcribe an uploaded audio file."""
        req_id = uuid.uuid4().hex[:8]
        started_at = perf_counter()
        if "audio" not in request.files:
            elapsed_ms = int((perf_counter() - started_at) * 1000)
            _record_voice_metric(
                "stt",
                outcome="client_error",
                elapsed_ms=elapsed_ms,
                status_code=400,
            )
            return jsonify({"error": "Missing audio file field named 'audio'."}), 400

        audio_file = request.files["audio"]
        if not audio_file.filename:
            elapsed_ms = int((perf_counter() - started_at) * 1000)
            _record_voice_metric(
                "stt",
                outcome="client_error",
                elapsed_ms=elapsed_ms,
                status_code=400,
            )
            return jsonify({"error": "Audio filename cannot be empty."}), 400

        safe_name = secure_filename(audio_file.filename)
        if not safe_name:
            elapsed_ms = int((perf_counter() - started_at) * 1000)
            _record_voice_metric(
                "stt",
                outcome="client_error",
                elapsed_ms=elapsed_ms,
                status_code=400,
            )
            return jsonify({"error": "Audio filename cannot be empty."}), 400

        unique_name = f"{uuid.uuid4().hex}_{safe_name}"
        audio_path = UPLOAD_FOLDER / unique_name

        try:
            audio_file.save(audio_path)
            if not audio_path.exists() or audio_path.stat().st_size == 0:
                elapsed_ms = int((perf_counter() - started_at) * 1000)
                _record_voice_metric(
                    "stt",
                    outcome="client_error",
                    elapsed_ms=elapsed_ms,
                    status_code=400,
                )
                return jsonify({"error": "Audio file cannot be empty."}), 400
            details = speech_to_text_detailed(str(audio_path))
            elapsed_ms = int((perf_counter() - started_at) * 1000)
            _record_voice_metric(
                "stt",
                outcome="success",
                elapsed_ms=elapsed_ms,
                status_code=200,
            )
            logger.info(
                "[stt][%s] ok in %sms remote=%s lang=%s chars=%s",
                req_id,
                elapsed_ms,
                request.remote_addr,
                details.get("language"),
                len(details.get("text", "")),
            )
            return jsonify({"text": details["text"], "language": details.get("language")})
        except WhisperModelUnavailableError as exc:
            logger.exception("Whisper model is unavailable during /stt request.")
            elapsed_ms = int((perf_counter() - started_at) * 1000)
            _record_voice_metric(
                "stt",
                outcome="server_error",
                elapsed_ms=elapsed_ms,
                status_code=503,
            )
            return jsonify({"error": str(exc)}), 503
        except UnsupportedSpokenLanguageError as exc:
            # Langue détectée hors FR/EN/AR : ce n'est pas une erreur serveur.
            elapsed_ms = int((perf_counter() - started_at) * 1000)
            _record_voice_metric(
                "stt",
                outcome="client_error",
                elapsed_ms=elapsed_ms,
                status_code=400,
            )
            logger.warning(
                "[stt][%s] unsupported language in %sms remote=%s error=%s",
                req_id,
                elapsed_ms,
                request.remote_addr,
                str(exc),
            )
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            elapsed_ms = int((perf_counter() - started_at) * 1000)
            _record_voice_metric(
                "stt",
                outcome="server_error",
                elapsed_ms=elapsed_ms,
                status_code=500,
            )
            logger.exception(
                "[stt][%s] unexpected error in %sms remote=%s",
                req_id,
                elapsed_ms,
                request.remote_addr,
            )
            return jsonify({"error": str(exc)}), 500
        finally:
            if audio_path.exists():
                audio_path.unlink()

    @app.route("/tts", methods=["POST"])
    def tts():
        """Speak text with the offline TTS engine."""
        data = request.get_json(silent=True) or {}
        text = data.get("text", "")

        if not text or not text.strip():
            return jsonify({"error": "Field 'text' is required."}), 400

        try:
            speak(text)
            return jsonify({"message": "Text spoken successfully."})
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.route("/air-click", methods=["POST"])
    def air_click():
        """Detect an air gesture from hand landmarks.

        Accepted JSON body:
            ``landmarks``   (required) MediaPipe-style dict.
            ``client_id``   (optional) stable identifier per device. If absent,
                            the request's remote address is used so two devices
                            keep independent gesture states.
            ``sensitivity`` (optional) ``"low"|"normal"|"high"`` — adapte les
                            seuils au degré de mobilité de l'utilisateur.

        Response:
            ``{"action": "idle|move|click|hold",
               "confidence": float,
               "sensitivity": str}``.
        """
        data = request.get_json(silent=True) or {}
        landmarks = data.get("landmarks")

        if landmarks is None:
            return jsonify({"error": "Field 'landmarks' is required."}), 400

        client_id = (
            (data.get("client_id") or request.remote_addr or "default").strip()
            or "default"
        )
        sensitivity = data.get("sensitivity")

        try:
            result = detect_air_click(
                landmarks,
                client_id=client_id,
                sensitivity=sensitivity,
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            logger.exception("Unexpected error while processing /air-click.")
            return jsonify({"error": str(exc)}), 500

        return jsonify(
            {
                "action": result["action"],
                "confidence": result.get("confidence", 0.0),
                "sensitivity": result.get("sensitivity", "normal"),
            }
        )

    @app.route("/dwell-select", methods=["POST"])
    def dwell_select_endpoint():
        """Sélection par maintien (dwell) — pour utilisateurs handicap moteur.

        Le client envoie en continu l'index focalisé (par balayage automatique
        ou pointage). Le service mesure le temps de maintien et renvoie
        ``selected=true`` quand la durée dépasse ``dwell_ms``.

        Body:
            ``focus_index`` (required, int) -1 = aucun focus.
            ``client_id``   (optional) identifiant stable du device.
            ``dwell_ms``    (optional, int) durée de maintien (ms).

        Returns:
            ``{
                "selected": bool,
                "selected_index": int|null,
                "elapsed_ms": int,
                "remaining_ms": int,
                "progress": float
            }``
        """
        data = request.get_json(silent=True) or {}
        focus_index = data.get("focus_index")

        if focus_index is None:
            return jsonify({"error": "Field 'focus_index' is required."}), 400

        try:
            focus_index = int(focus_index)
        except (TypeError, ValueError):
            return jsonify({"error": "Field 'focus_index' must be an int."}), 400

        client_id = (
            (data.get("client_id") or request.remote_addr or "default").strip()
            or "default"
        )

        try:
            dwell_ms = int(data.get("dwell_ms") or 0) or None
        except (TypeError, ValueError):
            dwell_ms = None

        try:
            result = dwell_select(
                focus_index,
                client_id=client_id,
                dwell_ms=dwell_ms or 1500,
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            logger.exception("Unexpected error while processing /dwell-select.")
            return jsonify({"error": str(exc)}), 500

        return jsonify(result)

    @app.route("/dwell-reset", methods=["POST"])
    def dwell_reset_endpoint():
        """Réinitialise l'état dwell d'un client (après l'exécution d'une action)."""
        data = request.get_json(silent=True) or {}
        client_id = (
            (data.get("client_id") or request.remote_addr or "default").strip()
            or "default"
        )
        reset_dwell(client_id)
        return jsonify({"reset": True})

    @app.route("/adapt", methods=["POST"])
    def adapt():
        """Return the interface mode for a user disability type."""
        data = request.get_json(silent=True) or {}
        user_type = data.get("user_type", "")

        try:
            mode = adapt_interface(user_type)
            return jsonify({"mode": mode})
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/eye-navigation", methods=["POST"])
    def eye_navigation():
        """Process one frame and return eye-based navigation action.

        Request:
            multipart/form-data with:
              - frame: image file (jpeg/png/webp)
              - client_id (optional): stable client identifier
        Response:
            {"action": "move_left|move_right|move_up|move_down|click|idle"}
        """
        if "frame" not in request.files:
            return jsonify({"error": "Missing image file field named 'frame'."}), 400

        frame_file = request.files["frame"]
        if not frame_file.filename:
            return jsonify({"error": "Frame filename cannot be empty."}), 400

        client_id = (
            (request.form.get("client_id") or request.remote_addr or "default").strip()
            or "default"
        )

        try:
            image_bytes = frame_file.read()
            action = process_eye_navigation(image_bytes, client_id=client_id)
            return jsonify({"action": action})
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            logger.exception("Unexpected error while processing /eye-navigation.")
            return jsonify({"error": str(exc)}), 500

    @app.route("/intent", methods=["POST"])
    def intent():
        """Map a transcribed text to one of the client commands.

        Body:
            ``text``     (required) free-form text from STT.
            ``commands`` (optional) list of ``{"id", "keywords": [...]}``.
                         When absent, the default blind catalog is used.
            ``min_score`` (optional) float in [0, 1], default 0.4.

        Returns:
            ``{"match": str|null, "score": float, "normalized": str,
               "matched_keyword": str}``.
        """
        req_id = uuid.uuid4().hex[:8]
        started_at = perf_counter()
        data = request.get_json(silent=True) or {}
        text = data.get("text", "")

        if not isinstance(text, str) or not text.strip():
            elapsed_ms = int((perf_counter() - started_at) * 1000)
            _record_voice_metric(
                "intent",
                outcome="client_error",
                elapsed_ms=elapsed_ms,
                status_code=400,
            )
            return jsonify({"error": "Field 'text' is required."}), 400

        commands = data.get("commands")
        if commands is None:
            commands = default_blind_commands()
        elif not isinstance(commands, list):
            elapsed_ms = int((perf_counter() - started_at) * 1000)
            _record_voice_metric(
                "intent",
                outcome="client_error",
                elapsed_ms=elapsed_ms,
                status_code=400,
            )
            return jsonify(
                {"error": "Field 'commands' must be a list when provided."}
            ), 400

        try:
            min_score = float(data.get("min_score", 0.4))
        except (TypeError, ValueError):
            min_score = 0.4
        min_score = max(0.0, min(min_score, 1.0))

        result = match_intent(text, commands, min_score=min_score)
        elapsed_ms = int((perf_counter() - started_at) * 1000)
        _record_voice_metric(
            "intent",
            outcome="success",
            elapsed_ms=elapsed_ms,
            status_code=200,
        )
        logger.info(
            "[intent][%s] ok in %sms remote=%s score=%.3f match=%s",
            req_id,
            elapsed_ms,
            request.remote_addr,
            float(result.get("score", 0.0)),
            result.get("match"),
        )
        return jsonify(result)

    @app.route("/sign_text/predict", methods=["POST"])
    def sign_text_predict():
        """Predict a sign-language gesture from a camera frame.

        Request:
            multipart/form-data with:
              - image: image file (jpeg/png/webp)
        Response:
            {"gesture": str|null, "confidence": float, "landmarks_detected": bool}
        """
        if "image" not in request.files:
            return jsonify({"error": "Missing image file field named 'image'."}), 400

        image_file = request.files["image"]
        if not image_file.filename:
            return jsonify({"error": "Image filename cannot be empty."}), 400

        try:
            image_bytes = image_file.read()
            result = predict_sign(image_bytes)
            return jsonify(result)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            logger.exception("Unexpected error while processing /sign_text/predict.")
            return jsonify({"error": str(exc)}), 500

    @app.route("/screen-summary", methods=["POST"])
    def screen_summary_endpoint():
        """Build a short readable summary of an actionable screen.

        Body:
            ``title`` (optional) str.
            ``items`` (optional) list of ``{"label": str, "hint": str?}``.

        Returns:
            ``{"summary": str}``.
        """
        data = request.get_json(silent=True) or {}
        title = data.get("title", "")
        items = data.get("items", [])

        if items is not None and not isinstance(items, list):
            return jsonify(
                {"error": "Field 'items' must be a list when provided."}
            ), 400

        summary = screen_summary(title, items or [])
        return jsonify({"summary": summary})

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host=HOST, port=PORT, debug=DEBUG)
