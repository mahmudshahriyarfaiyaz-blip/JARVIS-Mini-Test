"""Simulated brain backends.

No real API is contacted. Each "model" produces a deterministic placeholder
response that echoes the input safely and records the token limit that was
actually used. This makes token-limit consistency testable.
"""

import time
from typing import Callable

import config


class BrainError(ValueError):
    """Raised for invalid brain requests."""


class StopFlag:
    """Simple cooperative stop flag, safe across threads."""
    def __init__(self):
        self._stopped = False

    def stop(self):
        self._stopped = True

    def is_stopped(self) -> bool:
        return self._stopped


def simulate_response(
    category: str,
    model: str,
    messages: list[dict],
    max_completion_tokens: int,
    stop_flag: StopFlag | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> dict:
    """Produce a fake assistant reply.

    Returns:
        {"content": str, "tokens_limit_used": int, "stopped": bool}

    Rules:
    - Never raises for well-formed input; raises BrainError otherwise.
    - If stop_flag is set mid-generation, returns stopped=True and does NOT
      claim success.
    - The token limit is echoed back so tests can verify consistency.
    """
    if category not in config.BRAIN_CATALOG:
        raise BrainError(f"Unknown category: {category}")
    if model not in config.BRAIN_CATALOG[category]:
        raise BrainError(f"Model {model!r} not in category {category!r}")
    if not isinstance(messages, list) or not messages:
        raise BrainError("At least one message is required.")
    if max_completion_tokens != config.validate_tokens(max_completion_tokens):
        raise BrainError("Token limit is invalid.")

    last_user = None
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            last_user = str(m.get("content", ""))
            break
    if not last_user:
        raise BrainError("No user message found.")

    # Multi-chunk fake generation so Stop has something to interrupt.
    chunks = [
        f"[{category} / {model}] Received: {last_user[:200]}",
        f"(simulated, {len(messages)} message(s) in context)",
        f"Token limit enforced: {max_completion_tokens}.",
        "This is a placeholder response; no real AI model was contacted.",
    ]

    out_parts: list[str] = []
    for chunk in chunks:
        if stop_flag is not None and stop_flag.is_stopped():
            return {"content": " ".join(out_parts), "tokens_limit_used": max_completion_tokens, "stopped": True}
        out_parts.append(chunk)
        if on_progress is not None:
            on_progress(" ".join(out_parts))
        time.sleep(0.15)
    if stop_flag is not None and stop_flag.is_stopped():
        return {"content": " ".join(out_parts), "tokens_limit_used": max_completion_tokens, "stopped": True}
    return {"content": " ".join(out_parts), "tokens_limit_used": max_completion_tokens, "stopped": False}


def build_request_messages(
    current_user_message: str,
    history: list[dict],
    context_mode: str,
) -> list[dict]:
    """Return the exact message list to send to the simulated brain.

    Isolated: [current_user_message]
    Context: history + current_user_message (history already includes past turns)
    """
    if context_mode not in (config.MODE_ISOLATED, config.MODE_CONTEXT):
        raise BrainError("Unknown context mode.")
    clean = [{"role": "user", "content": current_user_message}]
    if context_mode == config.MODE_ISOLATED:
        return clean
    return [{"role": m.get("role", "user"), "content": str(m.get("content", ""))} for m in history] + clean