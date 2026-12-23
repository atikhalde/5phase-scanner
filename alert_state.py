"""Persistent, once-per-event Telegram alert deduplication.

The scanners can run in parallel, so they do not share a mutable registry while
scanning.  In workflow mode they write an outbox (``ALERT_OUTBOX``) and a small
notification job delivers it under a common concurrency group.  The notification
job restores/saves the registry and is the only writer of that registry.

For local use the original direct-send behaviour is unchanged.  Set
``ALERT_DEDUP=0`` to disable deduplication for local debugging, or set
``ALERT_OUTBOX`` to queue messages instead of sending them immediately.

State is stored in a small JSON file that GitHub Actions restores from the
Actions cache at the start of a notification run and saves afterwards.  The file
is keyed by IST date, so it resets itself every trading session.
"""

import hashlib
import json
import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

DEFAULT_STATE_FILE = ".alert-state/sent_alerts.json"
DEFAULT_OUTBOX_FILE = ".alert-state/outbox.json"


def dedup_enabled():
    return os.getenv("ALERT_DEDUP", "1").strip().lower() not in ("0", "false", "no", "off")


def state_path():
    return os.getenv("ALERT_STATE_FILE", DEFAULT_STATE_FILE)


def outbox_enabled():
    """True when a scan should enqueue alerts for the notification job."""
    return bool(os.getenv("ALERT_OUTBOX", "").strip())


def outbox_path():
    return os.getenv("ALERT_OUTBOX", DEFAULT_OUTBOX_FILE)


def ist_today():
    return datetime.now(ZoneInfo("Asia/Kolkata")).date().isoformat()


def empty_state():
    return {"version": 1, "date": ist_today(), "sent": {}}


def _write_json_atomic(path, value):
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, sort_keys=True, ensure_ascii=False)
    os.replace(tmp, path)


def init_outbox():
    """Create an empty outbox once, including for scans with no alerts."""
    path = outbox_path()
    if not os.path.exists(path):
        _write_json_atomic(path, [])
    return path


def enqueue_alert(key, message, parse_mode="Markdown"):
    """Append one delivery to the scan outbox without marking it as sent.

    The notification job, rather than the scanner, owns the sent registry.  A
    failed enqueue is returned as False so callers do not count it as delivered.
    """
    if not outbox_enabled():
        return False
    path = init_outbox()
    try:
        with open(path, "r", encoding="utf-8") as f:
            items = json.load(f)
        if not isinstance(items, list):
            items = []
    except (OSError, ValueError):
        items = []
    items.append({"key": str(key), "message": str(message), "parse_mode": parse_mode})
    try:
        _write_json_atomic(path, items)
        return True
    except OSError as e:
        print(f"alert_state: could not write outbox {path}: {e}")
        return False


def _migrate_legacy_summary(state):
    """Treat an old content-hash summary entry as the new daily summary key."""
    sent = state.setdefault("sent", {})
    has_legacy_summary = any(
        key.startswith("summary|") and key.count("|") == 1 for key in sent
    )
    if has_legacy_summary:
        sent.setdefault(
            report_key("daily"),
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
    return state


def load_state():
    """Load today's sent-alert registry, discarding stale/old sessions.

    Scan-phase outbox mode deliberately starts with an empty registry: the
    dedicated notification job performs the actual cross-workflow deduplication.
    """
    if outbox_enabled():
        init_outbox()
        return empty_state()
    if not dedup_enabled():
        return empty_state()
    path = state_path()
    raw = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            raw = loaded
    except (OSError, ValueError):
        pass
    today = ist_today()
    if raw.get("date") != today or not isinstance(raw.get("sent"), dict):
        return {"version": 1, "date": today, "sent": {}}
    state = {"version": 1, "date": today, "sent": dict(raw["sent"])}
    return _migrate_legacy_summary(state)


def save_state(state):
    """Atomically persist the registry. Safe to call even when dedup is off."""
    if outbox_enabled() or not dedup_enabled():
        # Scan-phase outboxes must never overwrite the shared registry.
        return False
    path = state_path()
    try:
        _write_json_atomic(path, state)
        return True
    except OSError as e:
        print(f"alert_state: could not save {path}: {e}")
        return False


def _date_str(value):
    """Normalise pandas Timestamp / datetime / string to YYYY-MM-DD."""
    if value is None:
        return "none"
    try:
        if hasattr(value, "date"):
            value = value.date()
    except Exception:
        pass
    return str(value)[:10]


def event_key(kind, trade, ticker=None):
    """Stable key for one real-world event, independent of scanner/workflow.

    Using the event's own date (not the scan time) means a rerun or a second
    scanner cannot re-announce the same bar.  The keys intentionally do NOT
    contain the scanner name so daily and full scans share dedup state.
    """
    t = str(ticker or trade.get("ticker") or "?")
    if kind == "breakout":
        return f"breakout|{t}|{_date_str(trade.get('breakout_date'))}"
    if kind == "shakeout":
        return (f"shakeout|{t}|{_date_str(trade.get('breakout_date'))}|"
                f"{_date_str(trade.get('shake_low_date'))}")
    if kind == "reversal":
        return f"reversal|{t}|{_date_str(trade.get('reversal_date'))}"
    if kind == "shake_green":
        return (f"shake_green|{t}|{_date_str(trade.get('shake_low_date'))}|"
                f"{_date_str(trade.get('green_date'))}")
    if kind in ("touchpdc_forming", "touchpdc_confirm"):
        return (f"{kind}|{t}|{_date_str(trade.get('breakout_date'))}|"
                f"{_date_str(trade.get('entry_date'))}")
    if kind == "touchpdc_exit":
        return (f"touchpdc_exit|{t}|{_date_str(trade.get('entry_date'))}|"
                f"{trade.get('exit_reason', '')}|{_date_str(trade.get('exit_date'))}")
    if kind in ("pullback_forming", "pullback_confirm"):
        return (f"{kind}|{t}|{_date_str(trade.get('breakout_session'))}|"
                f"{_date_str(trade.get('entry_session'))}")
    if kind == "pullback_exit":
        return (f"pullback_exit|{t}|{_date_str(trade.get('entry_session'))}|"
                f"{trade.get('exit_reason', '')}|{_date_str(trade.get('exit_session'))}")
    return f"{kind}|{t}"


def digest_key(kind, text):
    """Key for a message whose content should be sent only when it changes."""
    h = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]
    return f"{kind}|{h}"


def report_key(scope):
    """Stable once-per-IST-day key for a scanner's summary report.

    Live counts and prices can change between scans.  A content hash would treat
    those harmless changes as a new alert; a scoped date key prevents that.
    """
    return f"summary|{scope}|{ist_today()}"


def summary_key(watchlist_msg, recent_msg, stale_note=""):
    """Legacy content key, retained for callers that need change detection."""
    return digest_key("summary", f"{watchlist_msg}\n{recent_msg}\n{stale_note}")


def failure_key(scope="data"):
    return f"{scope}_failure|{ist_today()}"


def is_new(state, key):
    if outbox_enabled() or not dedup_enabled():
        return True
    return key not in state.get("sent", {})


def mark_sent(state, key):
    # In outbox mode the notification job marks the key only after Telegram
    # accepts the message.  Marking it here would incorrectly suppress delivery.
    if outbox_enabled():
        return
    state.setdefault("sent", {})[key] = datetime.now(timezone.utc).isoformat(timespec="seconds")
