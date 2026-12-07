"""Application configuration for JARVIS Mini.

All values are safe defaults. No secrets, no network calls, no paid APIs.
"""

from pathlib import Path

APP_NAME = "JARVIS Mini"
APP_VERSION = "1.0.0"

# Storage
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CONVERSATIONS_DIR = DATA_DIR / "conversations"
SETTINGS_FILE = DATA_DIR / "settings.json"

# Token limits
DEFAULT_MAX_COMPLETION_TOKENS = 4096
MIN_COMPLETION_TOKENS = 1
MAX_COMPLETION_TOKENS = 32768

# Context modes
MODE_ISOLATED = "Isolated"
MODE_CONTEXT = "Context"
DEFAULT_CONTEXT_MODE = MODE_ISOLATED

# Category / model catalog (simulated only; not real API calls)
BRAIN_CATALOG = {
    "Local Brain": ["Gemma-4B (sim)", "Qwen-14B (sim)"],
    "Online Brain": ["GPT-4o (sim)", "Claude (sim)"],
    "Integrated Brain": ["JARVIS-Hybrid (sim)"],
}
DEFAULT_CATEGORY = "Local Brain"
DEFAULT_MODEL = BRAIN_CATALOG[DEFAULT_CATEGORY][0]

# Storage limits
MAX_CONVERSATION_MESSAGES = 5000
MAX_MESSAGE_CHARS = 20000

# UI
WINDOW_TITLE = f"{APP_NAME} {APP_VERSION}"
WINDOW_MIN_WIDTH = 900
WINDOW_MIN_HEIGHT = 600

# Theme colors (dark)
COLOR_BG = "#1e1f24"
COLOR_BG_PANEL = "#262830"
COLOR_BG_INPUT = "#2f313b"
COLOR_FG = "#e8eaf0"
COLOR_FG_DIM = "#9aa0ae"
COLOR_ACCENT = "#6ba7ff"
COLOR_USER = "#7cc4ff"
COLOR_ASSISTANT = "#b8e0a0"
COLOR_ERROR = "#ff8a8a"
COLOR_WARN = "#ffd479"

# Ensure directories exist at import time
def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CONVERSATIONS_DIR.mkdir(parents=True, exist_ok=True)


def validate_tokens(value) -> int:
    """Return a valid integer token limit or raise ValueError."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise ValueError("Token limit must be a whole number.")
    if n < MIN_COMPLETION_TOKENS or n > MAX_COMPLETION_TOKENS:
        raise ValueError(
            f"Token limit must be between {MIN_COMPLETION_TOKENS} and {MAX_COMPLETION_TOKENS}."
        )
    return n