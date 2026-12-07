"""Security utilities: input validation and API-key detection.

Rules:
- Never store secret-looking strings in conversation history.
- Never execute model-generated commands.
- Reject empty or oversized messages.
"""

import re

# Conservative patterns for common secret shapes. These are heuristics, not a
# guarantee. Any match means "do not persist".
_SECRET_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b"),                 # OpenAI-style
    re.compile(r"\bsk-test-[A-Za-z0-9_\-]{4,}\b"),            # test keys
    re.compile(r"\btvly-[A-Za-z0-9_\-]{8,}\b"),               # Tavily
    re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b"),                  # Groq
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),                      # AWS access key
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{12,}\b"),         # Bearer tokens
    re.compile(r"\bpassword\s*[:=]\s*\S{6,}", re.I),          # password=
    re.compile(r"\bapi[_\-]?key\s*[:=]\s*[A-Za-z0-9._\-]{8,}", re.I),
]


def looks_like_secret(text: str) -> bool:
    """Return True if any known secret pattern appears in text."""
    if not isinstance(text, str) or not text:
        return False
    return any(p.search(text) for p in _SECRET_PATTERNS)


def redact_secrets(text: str) -> str:
    """Replace any secret-looking spans with [REDACTED]."""
    if not isinstance(text, str) or not text:
        return ""
    out = text
    for p in _SECRET_PATTERNS:
        out = p.sub("[REDACTED]", out)
    return out


def validate_message(text: str, max_chars: int) -> str:
    """Strip and validate a user message.

    Raises ValueError for empty, oversized, or non-string input.
    Never raises for a message that merely looks like a secret; callers must
    redact before saving. This function only enforces shape.
    """
    if not isinstance(text, str):
        raise ValueError("Message must be text.")
    stripped = text.strip()
    if not stripped:
        raise ValueError("Message cannot be empty.")
    if len(stripped) > max_chars:
        raise ValueError(f"Message exceeds {max_chars} characters.")
    return stripped


def safe_for_storage(text: str) -> str:
    """Return text with secrets redacted, safe to persist or display."""
    return redact_secrets(text)