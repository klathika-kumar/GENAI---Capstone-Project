"""Local, file-based conversation history (one JSON file per conversation)."""
import json
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone

import config

HISTORY_DIR = config.BASE_DIR / "chat_history"
_ID_RE = re.compile(r"^[0-9a-f]{32}$")  # blocks path traversal via crafted ids
MAX_TITLE = 50


def new_id():
    return uuid.uuid4().hex


def _path(conv_id):
    if not isinstance(conv_id, str) or not _ID_RE.match(conv_id):
        raise ValueError("Invalid conversation id")
    return HISTORY_DIR / f"{conv_id}.json"


def _title(messages):
    for m in messages:
        if m["role"] == "user":
            t = " ".join(m["content"].split())
            return t if len(t) <= MAX_TITLE else t[:MAX_TITLE - 1] + "…"
    return "New chat"


def save(conv_id, messages):
    """Atomically write the conversation; empty conversations are not stored."""
    if not messages:
        return
    HISTORY_DIR.mkdir(exist_ok=True)
    data = {
        "id": conv_id,
        "title": _title(messages),
        "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "messages": messages,
    }
    fd, tmp = tempfile.mkstemp(dir=HISTORY_DIR, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, _path(conv_id))


def load(conv_id):
    """Return the saved messages, or [] if missing/corrupt."""
    try:
        data = json.loads(_path(conv_id).read_text(encoding="utf-8"))
        return [
            {
                "role": m["role"],
                "content": m["content"],
                "sources": m.get("sources", []),
                "query": m.get("query", ""),
                "chunks": [
                    {
                        "text": str(c.get("text", "")),
                        "source": str(c.get("source", "")),
                        "score": float(c.get("score", 0.0)),
                    }
                    for c in m.get("chunks", [])
                ],
            }
            for m in data["messages"]
            if m.get("role") in ("user", "assistant")
        ]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def list_conversations():
    """Newest first: [{'id', 'title', 'updated'}]."""
    items = []
    if HISTORY_DIR.exists():
        for p in HISTORY_DIR.glob("*.json"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if _ID_RE.match(d["id"]):
                    items.append({"id": d["id"], "title": d["title"], "updated": d["updated"]})
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return sorted(items, key=lambda x: x["updated"], reverse=True)


def delete(conv_id):
    try:
        _path(conv_id).unlink()
    except (OSError, ValueError):
        pass
