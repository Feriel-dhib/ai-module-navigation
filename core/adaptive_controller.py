"""Adaptive interface selection based on the user's disability type."""


def adapt_interface(user_type: str) -> str:
    """
    Choose the best interaction mode for a user type.

    Args:
        user_type: One of "blind", "deaf", or "motor".

    Returns:
        Matching mode: "voice_mode", "text_mode", or "gesture_mode".
    """
    modes = {
        "blind": "voice_mode",
        "deaf": "text_mode",
        "motor": "gesture_mode",
    }

    normalized_user_type = user_type.strip().lower() if user_type else ""

    if normalized_user_type not in modes:
        raise ValueError("user_type must be one of: blind, deaf, motor.")

    return modes[normalized_user_type]
