"""Tests for the 5-Phase Touch+PDC live scanner (offline, synthetic fixtures).

Discovery is engine-parity (backtest_symbol_5phase_touch_pdc), so these tests
drive the real engine over the touch+PDC fixture from
test_5phase_touch_pdc.py (late-touch variant: entry at wait 9, entry 115,
SL 103.45) through the live postclose/intraday passes with injected frames.
The fixture's Dry90 (~45) exceeds the edge preset's Dry90<=30 cap, so most
tests lift only that cap (max_dry90=None); the cap itself is tested too.
"""

from dataclasses import replace
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from alert_state import event_key
from backtest_5phase_touch_pdc import params_from_preset
from telegram_helper import format_touchpdc_confirm, format_touchpdc_exit
from test_5phase_touch_pdc import _make_daily
from touch_pdc_5phase_alert import (
    discover_symbol,
    load_own_state,
    main,
    run_intraday,
    run_postclose,
)

IST = ZoneInfo("Asia/Kolkata")

# Late-touch fixture (same shape as test_edge_preset_late_touch_trade):
# waits1-6 flat ~112 (no touch), wait7 rally spike, wait8 touch, wait9 PDC 115.
_LATE_AFTER = ([(112.0, 113.0, 111.0, 112.0, 50_000.0)] * 6
               + [(121.0, 138.0, 118.0, 124.0, 50_000.0),
                  (112.0, 114.0, 104.0, 111.0, 50_000.0),
                  (112.0, 116.0, 111.5, 115.0, 50_000.0)])
_EDGE_LATE = replace(params_from_preset("edge"), max_dry90=None)


@pytest.fixture(autouse=True)
def _alert_env(tmp_path, monkeypatch):
    monkeypatch.setenv("ALERT_STATE_FILE", str(tmp_path / "sent.json"))
    monkeypatch.setenv("ALERT_DEDUP", "1")
    monkeypatch.delenv("ALERT_OUTBOX", raising=False)


def _last_date(df) -> str:
    return str(pd.Timestamp(df["Date"].iloc[-1]).date())


def _window(df):
    last = _last_date(df)
    return (pd.Timestamp(last) - pd.Timedelta(days=75)).strftime("%Y-%m-%d"), last


def test_discover_entry_on_last_bar():
    df = _make_daily(after=_LATE_AFTER, tail=[])
    start, end = _window(df)
    trades = discover_symbol("LATE", df, _EDGE_LATE, start, end)
    assert len(trades) == 1
    tr = trades[0]
    assert tr.entry_date == end and tr.entry_price == 115.0
    assert tr.sl_price == 103.45 and tr.wait_days == 9


def test_pure_edge_preset_rejects_fixture_dry90():
    # Fixture Dry90 (~45) > edge preset cap of 30 -> no discovery trade.
    df = _make_daily(after=_LATE_AFTER, tail=[])
    start, end = _window(df)
    assert discover_symbol("LATE", df, params_from_preset("edge"), start, end) == []


def test_postclose_confirm_and_dedupe(tmp_path, capsys):
    df = _make_daily(after=_LATE_AFTER, tail=[])
    as_of = pd.Timestamp(_last_date(df)).date()
    state = tmp_path / "state.json"
    frames = {"LATE": df}

    assert run_postclose(_EDGE_LATE, ["LATE"], True, None, None,
                         frames=frames, as_of=as_of, state_path=state) == 0
    out = capsys.readouterr().out
    assert out.count("TOUCH+PDC ENTRY CONFIRMED") == 1
    st = load_own_state(state)
    assert len(st["open"]) == 1
    rec = st["open"][0]
    assert rec["symbol"] == "LATE" and rec["entry_price"] == 115.0
    assert rec["sl_price"] == 103.45 and rec["risk_pct"] == 10.04

    # Rerun: book cycle key dedups the re-confirmed entry.
    assert run_postclose(_EDGE_LATE, ["LATE"], True, None, None,
                         frames=frames, as_of=as_of, state_path=state) == 0
    out2 = capsys.readouterr().out
    assert out2.count("TOUCH+PDC ENTRY CONFIRMED") == 0
    assert len(load_own_state(state)["open"]) == 1


def test_postclose_step_sl_exit(tmp_path, capsys):
    state = tmp_path / "state.json"
    df0 = _make_daily(after=_LATE_AFTER, tail=[])
    d0 = pd.Timestamp(_last_date(df0)).date()
    run_postclose(_EDGE_LATE, ["LATE"], True, None, None,
                  frames={"LATE": df0}, as_of=d0, state_path=state)
    capsys.readouterr()

    # Next session: low 103.0 pierces SL 103.45 -> SL exit at postclose step.
    df1 = _make_daily(after=_LATE_AFTER,
                      tail=[(116.0, 117.0, 103.0, 116.0, 50_000.0)])
    d1 = pd.Timestamp(_last_date(df1)).date()
    assert d1 == d0 + timedelta(days=1) or d1.weekday() < 5
    assert run_postclose(_EDGE_LATE, ["LATE"], True, None, None,
                         frames={"LATE": df1}, as_of=d1, state_path=state) == 0
    out = capsys.readouterr().out
    assert "SL EXIT" in out
    st = load_own_state(state)
    assert st["open"] == [] and len(st["closed"]) == 1
    closed = st["closed"][0]
    assert closed["exit_reason"] == "SL_HIT"
    assert closed["exit_price"] == 103.45
    assert closed["net_pct"] == round((103.45 - 115.0) / 115.0 * 100.0 - 0.25, 2)
    assert closed["hold_days"] == 1


def test_intraday_forming_alert_and_dedupe(tmp_path, capsys):
    df = _make_daily(after=_LATE_AFTER, tail=[])
    as_of = pd.Timestamp(_last_date(df)).date()
    now = datetime.combine(as_of, time(15, 0), IST)
    state = tmp_path / "state.json"
    frames = {"LATE": df}

    assert run_intraday(_EDGE_LATE, ["LATE"], True, None, None,
                        now=now, frames=frames, as_of=as_of, state_path=state) == 0
    out = capsys.readouterr().out
    assert out.count("TOUCH+PDC ENTRY FORMING") == 1
    # Intraday never mutates the book.
    assert not state.exists()

    assert run_intraday(_EDGE_LATE, ["LATE"], True, None, None,
                        now=now, frames=frames, as_of=as_of, state_path=state) == 0
    out2 = capsys.readouterr().out
    assert out2.count("TOUCH+PDC ENTRY FORMING") == 0  # dedup registry persisted


def test_cli_postclose_smoke(tmp_path, capsys):
    data_dir = tmp_path / "daily"
    data_dir.mkdir()
    df = _make_daily(tail=[])  # default fixture; PDC entry is the last bar
    df.to_csv(data_dir / "TESTLTD.csv", index=False)
    state = tmp_path / "state.json"
    last = _last_date(df)
    rc = main(["--mode", "postclose", "--data-dir", str(data_dir),
               "--symbols", "TESTLTD", "--preset", "default",
               "--as-of", last, "--dry-run", "--state", str(state)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "TOUCH+PDC ENTRY CONFIRMED" in out
    st = load_own_state(state)
    assert len(st["open"]) == 1
    assert st["open"][0]["symbol"] == "TESTLTD"
    assert st["open"][0]["entry_price"] == 109.0


def test_event_keys_and_formatters():
    rec = {"symbol": "LATE", "breakout_date": "2023-11-01",
           "entry_date": "2023-11-14", "entry_price": 115.0,
           "sl_price": 103.45, "risk_pct": 10.04, "wait_days": 9}
    assert event_key("touchpdc_confirm", rec, "LATE") == \
        "touchpdc_confirm|LATE|2023-11-01|2023-11-14"
    assert event_key("touchpdc_exit", {**rec, "exit_reason": "SL_HIT",
                                       "exit_date": "2023-11-15"}, "LATE") == \
        "touchpdc_exit|LATE|2023-11-14|SL_HIT|2023-11-15"
    msg = format_touchpdc_confirm({**rec, "breakout_close": 135.0,
                                   "anchor_high": 130.0, "anchor_date": "2023-06-01",
                                   "days_since": 100, "dry90": 12,
                                   "touch_date": "2023-11-13", "touch_ema": "EMA9"}, "LATE")
    assert "TOUCH+PDC ENTRY CONFIRMED" in msg and "103.45" in msg
    live = format_touchpdc_exit({**rec, "exit_reason": "sl_live"}, "LATE")
    assert "SL FORMING" in live


def test_default_universe_is_full_eq(tmp_path, monkeypatch, capsys):
    # No --symbols: same universe as the Full NSE EQ 5-Phase Scanner
    # (full_scanner.load_full_eq_symbols), not the Nifty500 list.
    import touch_pdc_5phase_alert as tp

    monkeypatch.setattr(tp, "load_full_eq_symbols", lambda: ["AAAONE", "BBBTWO"])
    monkeypatch.setattr(tp, "_fetch_frame", lambda *a, **k: None)
    empty = tmp_path / "daily"
    empty.mkdir()
    rc = tp.main(["--mode", "postclose", "--data-dir", str(empty),
                  "--dry-run", "--state", str(tmp_path / "s.json")])
    assert rc == 0
    assert "Universe=2" in capsys.readouterr().out
