"""JSON-based conversation and settings storage.

All filesystem operations are defensive: missing or corrupted files never
crash the app. Conversation IDs are UUID4 hex strings.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import config


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def new_conversation_id() -> str:
    return uuid4().hex


def conversation_path(conversation_id: str) -> Path:
    if not isinstance(conversation_id, str) or not conversation_id or not conversation_id.isalnum():
        raise ValueError("Invalid conversation ID.")
    return config.CONVERSATIONS_DIR / f"{conversation_id}.json"


def create_conversation(conversation_id: str | None = None) -> dict:
    cid = conversation_id or new_conversation_id()
    data = {
        "id": cid,
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "messages": [],
    }
    save_conversation(cid, data)
    return data


def save_conversation(conversation_id: str, data: dict) -> None:
    if not isinstance(data, dict) or "messages" not in data:
        raise ValueError("Conversation data is invalid.")
    if len(data["messages"]) > config.MAX_CONVERSATION_MESSAGES:
        raise ValueError("Conversation is too large to save.")
    data = dict(data)
    data["updated_at"] = _now_iso()
    _atomic_write(conversation_path(conversation_id), data)


def load_conversation(conversation_id: str) -> dict | None:
    path = conversation_path(conversation_id)
    if not path.exists():
        return None
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, ValueError, UnicodeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
        return None
    return data


def list_conversations() -> list[dict]:
    """Return [{id, created_at, updated_at, message_count}] sorted by updated_at desc."""
    items = []
    if not config.CONVERSATIONS_DIR.exists():
        return items
    for path in config.CONVERSATIONS_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeError):
            continue
        if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
            continue
        items.append({
            "id": data.get("id") or path.stem,
            "created_at": data.get("created_at", ""),
            "updated_at": data.get("updated_at", ""),
            "message_count": len(data["messages"]),
        })
    items.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    return items


def delete_conversation(conversation_id: str) -> bool:
    """Delete a conversation file. Caller must have asked the user to confirm."""
    path = conversation_path(conversation_id)
    if not path.exists():
        return False
    try:
        path.unlink()
        return True
    except OSError:
        return False


def append_message(data: dict, role: str, content: str) -> dict:
    if role not in ("user", "assistant", "system"):
        raise ValueError("Invalid message role.")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Message content cannot be empty.")
    msg = {
        "role": role,
        "content": content,
        "timestamp": _now_iso(),
    }
    data.setdefault("messages", []).append(msg)
    return data


def load_settings() -> dict:
    defaults = {
        "max_completion_tokens": config.DEFAULT_MAX_COMPLETION_TOKENS,
        "context_mode": config.DEFAULT_CONTEXT_MODE,
        "category": config.DEFAULT_CATEGORY,
        "model": config.DEFAULT_MODEL,
    }
    path = config.SETTINGS_FILE
    if not path.exists():
        return defaults
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return defaults
    if not isinstance(raw, dict):
        return defaults
    out = dict(defaults)
    try:
        out["max_completion_tokens"] = config.validate_tokens(
            raw.get("max_completion_tokens", defaults["max_completion_tokens"])
        )
    except ValueError:
        pass
    if raw.get("context_mode") in (config.MODE_ISOLATED, config.MODE_CONTEXT):
        out["context_mode"] = raw["context_mode"]
    if raw.get("category") in config.BRAIN_CATALOG:
        out["category"] = raw["category"]
        if raw.get("model") in config.BRAIN_CATALOG[out["category"]]:
            out["model"] = raw["model"]
    return out


def save_settings(settings: dict) -> None:
    _atomic_write(config.SETTINGS_FILE, settings)