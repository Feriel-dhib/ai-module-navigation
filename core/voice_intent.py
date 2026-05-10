"""Voice intent matching used by the blind voice mode.

Normalizes free-form transcribed text and scores it against a list of
declarative commands sent by the client. Designed to be language-agnostic
across the languages we already accept on STT (FR / EN / AR).

The matcher is deliberately simple (string contains + keyword overlap) so
it stays predictable on a CPU-only device. The client can ship its own
catalog of commands at every request, which keeps the routing source of
truth on the Flutter side.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional


# Arabic harakat (diacritics) and tatweel.
_ARABIC_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u0640]")
_WHITESPACE = re.compile(r"\s+")


def normalize_text(text: Optional[str]) -> str:
    """Return a canonical form of ``text`` suitable for keyword matching.

    - Strip Arabic harakat.
    - NFD-decompose then drop combining marks (removes Latin diacritics).
    - Lowercase and collapse whitespace.
    """
    if not text:
        return ""
    cleaned = _ARABIC_DIACRITICS.sub("", text)
    nfd = unicodedata.normalize("NFD", cleaned)
    no_marks = "".join(ch for ch in nfd if not unicodedata.combining(ch))
    return _WHITESPACE.sub(" ", no_marks.lower()).strip()


def _word_overlap_ratio(a: str, b: str) -> float:
    sa = set(a.split())
    sb = set(b.split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(len(sa | sb), 1)


def _score_candidate(spoken_norm: str, keyword_norm: str) -> float:
    """Score [0, 1] of ``keyword_norm`` against ``spoken_norm``.

    Strategy:
      * exact phrase            → 1.0
      * keyword fully contained → 0.55..0.95 (longer keyword = higher score)
      * word overlap >= 0.5     → 0.55
      * else                    → 0.0
    """
    if not spoken_norm or not keyword_norm:
        return 0.0
    if spoken_norm == keyword_norm:
        return 1.0
    if keyword_norm in spoken_norm:
        ratio = len(keyword_norm) / max(len(spoken_norm), 1)
        return min(0.55 + 0.4 * ratio, 0.95)
    if _word_overlap_ratio(spoken_norm, keyword_norm) >= 0.5:
        return 0.55
    return 0.0


def match_intent(
    spoken_text: str,
    commands: Iterable[Dict[str, Any]],
    *,
    min_score: float = 0.4,
) -> Dict[str, Any]:
    """Pick the best command matching ``spoken_text``.

    Args:
        spoken_text: Free-form text transcribed by Whisper (any language
            in our allowed set).
        commands: Iterable of ``{"id": str, "keywords": [str, ...]}``.
        min_score: Below this score, the result is considered ``"none"``.

    Returns:
        Dict with keys:
            ``match``      : best command id, or ``None``.
            ``score``      : best score in ``[0, 1]``.
            ``normalized`` : canonical form of ``spoken_text``.
            ``matched_keyword`` : the keyword that produced the best score.
    """
    spoken_norm = normalize_text(spoken_text)
    best_id: Optional[str] = None
    best_score = 0.0
    best_keyword = ""

    for command in commands or []:
        if not isinstance(command, dict):
            continue
        cmd_id = str(command.get("id", "")).strip()
        keywords = command.get("keywords") or []
        if not cmd_id or not keywords:
            continue
        for keyword in keywords:
            keyword_norm = normalize_text(str(keyword))
            score = _score_candidate(spoken_norm, keyword_norm)
            if score > best_score:
                best_score = score
                best_id = cmd_id
                best_keyword = keyword_norm

    if best_id is None or best_score < min_score:
        return {
            "match": None,
            "score": round(best_score, 3),
            "normalized": spoken_norm,
            "matched_keyword": "",
        }
    return {
        "match": best_id,
        "score": round(best_score, 3),
        "normalized": spoken_norm,
        "matched_keyword": best_keyword,
    }


def default_blind_commands() -> List[Dict[str, Any]]:
    """Default catalog used by ``/intent`` when the client doesn't send one.

    Kept minimal; the Flutter blind voice screen is the source of truth and
    sends a richer catalog with route metadata.
    """
    return [
        {
            "id": "home",
            "keywords": ["accueil", "home", "الرئيسية"],
        },
        {
            "id": "health",
            "keywords": ["sante", "santé", "health", "الصحة"],
        },
        {
            "id": "transport",
            "keywords": ["transport", "bus", "taxi", "trajet", "نقل"],
        },
        {
            "id": "notifications",
            "keywords": ["notification", "notifications", "alerte", "إشعار"],
        },
        {
            "id": "profile",
            "keywords": ["profil", "compte", "profile", "الملف الشخصي"],
        },
        {
            "id": "sos",
            "keywords": ["sos", "urgence", "emergency", "نجدة"],
        },
        {
            "id": "read_screen",
            "keywords": [
                "lire ecran",
                "lire l ecran",
                "lire les boutons",
                "aide",
                "commandes",
                "read screen",
                "اقرأ الشاشة",
            ],
        },
    ]


def screen_summary(title: str, items: Iterable[Dict[str, Any]]) -> str:
    """Render a screen description as a short sentence for TTS.

    Args:
        title: Screen title, e.g. ``"Mode vocal"``.
        items: Iterable of ``{"label": str, "hint": str?}`` describing each
               actionable element.

    Returns:
        Plain-text summary, ready to be passed to ``flutter_tts`` or
        ``pyttsx3``.
    """
    parts = []
    cleaned_title = (title or "").strip()
    if cleaned_title:
        parts.append(f"{cleaned_title}.")

    descriptions: List[str] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "").strip()
        if not label:
            continue
        hint = str(item.get("hint") or "").strip()
        descriptions.append(f"{label}. {hint}" if hint else label)

    if descriptions:
        joined = ". ".join(descriptions)
        parts.append(f"Boutons disponibles: {joined}.")
    else:
        parts.append("Aucun bouton à annoncer.")

    return " ".join(parts).strip()
