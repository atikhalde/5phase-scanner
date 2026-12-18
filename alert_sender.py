#!/usr/bin/env python3
"""Deliver scanner outboxes through the shared once-per-event registry.

Scan jobs write ``ALERT_OUTBOX`` files and upload them as artifacts.  This
script runs in a separate, serialized notification job with ``ALERT_INBOX``
pointing at the downloaded file.  It is intentionally the only component that
marks registry keys as sent.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from alert_state import (
    digest_key,
    is_new,
    load_state,
    mark_sent,
    save_state,
)
from telegram_helper import send_telegram_message


def read_outbox(path: str) -> list[dict]:
    """Read an outbox, treating a missing/empty artifact as no work.

    upload-artifact normally places a single file at the artifact root.  The
    recursive fallback also handles runners that preserve ``.alert-state/`` in
    the downloaded directory layout.
    """
    if path and not os.path.isfile(path):
        candidate = Path(path)
        if candidate.parent.exists():
            matches = sorted(candidate.parent.rglob(candidate.name))
            if matches:
                path = str(matches[0])
    if not path or not os.path.isfile(path):
        print(f"alert_sender: no outbox at {path or '<unset>'}; nothing to deliver")
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            value = json.load(f)
    except (OSError, ValueError) as e:
        print(f"alert_sender: could not read outbox {path}: {e}")
        return []
    if not isinstance(value, list):
        print(f"alert_sender: invalid outbox {path}; expected a list")
        return []
    return [item for item in value if isinstance(item, dict)]


def deliver_outbox(path: str, bot_token: str | None, chat_id: str | None,
                   sender=None) -> tuple[int, int]:
    """Deliver each key at most once; return (sent, suppressed) counts.

    A failed Telegram request is not marked sent, so a later notification run
    can retry it.  Duplicate keys within one outbox are suppressed immediately.
    """
    if sender is None:
        sender = send_telegram_message
    registry = load_state()
    sent = 0
    suppressed = 0
    for item in read_outbox(path):
        message = str(item.get("message", ""))
        # New outboxes always carry the scanner's stable event key.  The digest
        # fallback keeps older/manual outboxes safe without weakening new ones.
        key = str(item.get("key") or digest_key("outbox", message))
        if not is_new(registry, key):
            suppressed += 1
            print(f"DEDUP: already sent {key}")
            continue
        parse_mode = str(item.get("parse_mode") or "Markdown")
        ok = sender(bot_token, chat_id, message, parse_mode)
        if ok:
            mark_sent(registry, key)
            sent += 1
            print(f"SENT: {key}")
        else:
            print(f"NOT SENT (will retry): {key}")
    save_state(registry)
    return sent, suppressed


def main() -> int:
    sent, suppressed = deliver_outbox(
        os.getenv("ALERT_INBOX", ""),
        os.getenv("TELEGRAM_BOT_TOKEN"),
        os.getenv("TELEGRAM_CHAT_ID"),
    )
    print(f"Alert delivery done: sent={sent}, suppressed={suppressed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
