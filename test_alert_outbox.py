"""Regression tests for queued, cross-workflow Telegram deduplication.

Run directly: python3 test_alert_outbox.py
Or through pytest with the other scanner tests.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import alert_sender
import alert_state
import daily_scanner
from test_alert_dedup import run_scanner_twice
from test_shake_green_alert import make_shake_green_df


ENV_NAMES = (
    "ALERT_OUTBOX",
    "ALERT_INBOX",
    "ALERT_STATE_FILE",
    "ALERT_DEDUP",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
)


def _restore_env(old):
    for name, value in old.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def test_outbox_delivery_is_idempotent():
    old = {name: os.environ.get(name) for name in ENV_NAMES}
    try:
        with tempfile.TemporaryDirectory() as td:
            outbox = os.path.join(td, "outbox.json")
            registry = os.path.join(td, "registry.json")
            os.environ["ALERT_OUTBOX"] = outbox
            os.environ["ALERT_STATE_FILE"] = registry
            os.environ["ALERT_DEDUP"] = "1"

            state = alert_state.load_state()
            key = alert_state.event_key("reversal", {
                "ticker": "ABC.NS", "reversal_date": "2026-12-18",
            })
            assert alert_state.is_new(state, key)
            alert_state.mark_sent(state, key)  # scan phase must not mark it sent
            assert alert_state.enqueue_alert(key, "first copy")
            assert alert_state.enqueue_alert(key, "second copy")
            assert not os.path.exists(registry), "scan phase wrote the sent registry"
            with open(outbox, encoding="utf-8") as f:
                assert len(json.load(f)) == 2

            # The notification phase has no ALERT_OUTBOX set; it reads the
            # artifact and owns the registry.
            os.environ.pop("ALERT_OUTBOX")
            sent = []

            def sender(bot_token, chat_id, message, parse_mode="Markdown"):
                sent.append(message)
                return True

            assert alert_sender.deliver_outbox(outbox, "token", "chat", sender) == (1, 1)
            assert sent == ["first copy"]
            assert alert_sender.deliver_outbox(outbox, "token", "chat", sender) == (0, 2)
            assert sent == ["first copy"], "a retry delivered the same event twice"
    finally:
        _restore_env(old)


def test_failed_delivery_is_retryable_without_duplicate_success():
    old = {name: os.environ.get(name) for name in ENV_NAMES}
    try:
        with tempfile.TemporaryDirectory() as td:
            outbox = os.path.join(td, "outbox.json")
            registry = os.path.join(td, "registry.json")
            with open(outbox, "w", encoding="utf-8") as f:
                json.dump([{"key": "reversal|ABC.NS|2026-12-18", "message": "entry"}], f)
            os.environ.pop("ALERT_OUTBOX", None)
            os.environ["ALERT_STATE_FILE"] = registry
            os.environ["ALERT_DEDUP"] = "1"
            attempts = []

            def flaky_sender(bot_token, chat_id, message, parse_mode="Markdown"):
                attempts.append(message)
                return len(attempts) > 1

            assert alert_sender.deliver_outbox(outbox, "token", "chat", flaky_sender) == (0, 0)
            assert alert_sender.deliver_outbox(outbox, "token", "chat", flaky_sender) == (1, 0)
            assert attempts == ["entry", "entry"]
            assert alert_sender.deliver_outbox(outbox, "token", "chat", flaky_sender) == (0, 1)
            assert attempts == ["entry", "entry"]
    finally:
        _restore_env(old)


def test_repeated_scanner_outboxes_deliver_only_unique_events():
    old = {name: os.environ.get(name) for name in ENV_NAMES}
    cwd = os.getcwd()
    try:
        with tempfile.TemporaryDirectory() as td:
            os.chdir(td)
            outbox = os.path.join(td, "outbox.json")
            registry = os.path.join(td, "registry.json")
            os.environ["ALERT_OUTBOX"] = outbox
            os.environ["ALERT_STATE_FILE"] = registry
            os.environ["ALERT_DEDUP"] = "1"
            os.environ["TELEGRAM_BOT_TOKEN"] = "test-token"
            os.environ["TELEGRAM_CHAT_ID"] = "test-chat"
            # Fixture must end on the IST session date: daily_scanner compares
            # event bars against ist_today(), so a UTC date breaks the test
            # whenever IST is already on the next calendar day.
            today = str(daily_scanner.ist_today())
            df = make_shake_green_df(i_off=17, last="green", end_date=today)

            # No Telegram sender is called in scan phase. The same event and
            # summary are queued by both runs, just as they are on every 15-min
            # production scan.
            first, second = run_scanner_twice(daily_scanner, "ALEMBICLTD", df)
            assert first == [] and second == []
            with open(outbox, encoding="utf-8") as f:
                queued = json.load(f)
            assert len(queued) == 4, queued

            os.environ.pop("ALERT_OUTBOX")
            delivered = []

            def sender(bot_token, chat_id, message, parse_mode="Markdown"):
                delivered.append(message)
                return True

            sent, suppressed = alert_sender.deliver_outbox(outbox, "token", "chat", sender)
            assert sent == 2, (sent, suppressed, queued)
            assert suppressed == 2, (sent, suppressed)
            assert len(delivered) == 2
            assert sum("SHAKE-LOW" in message for message in delivered) == 1
            assert sum("Daily Report" in message for message in delivered) == 1
            assert alert_sender.deliver_outbox(outbox, "token", "chat", sender) == (0, 4)
            assert len(delivered) == 2
    finally:
        os.chdir(cwd)
        _restore_env(old)


def test_legacy_summary_key_is_migrated():
    old = {name: os.environ.get(name) for name in ENV_NAMES}
    try:
        with tempfile.TemporaryDirectory() as td:
            os.environ.pop("ALERT_OUTBOX", None)
            os.environ["ALERT_STATE_FILE"] = os.path.join(td, "registry.json")
            os.environ["ALERT_DEDUP"] = "1"
            state = alert_state.empty_state()
            state["sent"]["summary|legacyhash"] = "2026-12-18T00:00:00+00:00"
            assert alert_state.save_state(state)
            loaded = alert_state.load_state()
            assert alert_state.report_key("daily") in loaded["sent"]
    finally:
        _restore_env(old)


def test_workflows_have_one_serialized_delivery_path():
    root = Path(__file__).resolve().parent
    paths = [
        root / ".github/workflows/daily_scanner.yml",
        root / ".github/workflows/full_scanner.yml",
        root / ".github/workflows/pullback_5phase_alert.yml",
    ]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "ALERT_OUTBOX:" in text, path
        assert "include-hidden-files: true" in text, path
        assert "python alert_sender.py" in text, path
        assert "group: telegram-alert-delivery" in text, path
        assert "steps.inbox.outcome == 'success'" in text, path
        assert "cache-primary-key" not in text, path


def main():
    test_outbox_delivery_is_idempotent()
    test_failed_delivery_is_retryable_without_duplicate_success()
    test_repeated_scanner_outboxes_deliver_only_unique_events()
    test_legacy_summary_key_is_migrated()
    test_workflows_have_one_serialized_delivery_path()
    print("5 queued-delivery regression tests passed")


if __name__ == "__main__":
    main()
