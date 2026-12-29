"""Confirmation is limited to the Phase 4b touch alert and fails closed."""
import sys
from datetime import datetime, date
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

import daily_scanner
from scanner import check_today_events
from test_scanner_fix import make_synthetic


def candidate():
    df = make_synthetic(seed=6, with_shakeout_pending=True, shake_low_override=130.5)
    sh = len(df) - 20 + 3 + 5
    df = df.iloc[:sh + 1].copy().reset_index(drop=True)
    df.loc[sh, ['Close', 'High']] = [136.5, 137.5]
    return df


def snapshot(df, price=136.5, vwap=135):
    row = dict(df.iloc[-1])
    row.update(Close=price, vwap=vwap)
    return row


def test_touch_needs_both_confirmations():
    df = candidate()
    ema = df.Close.ewm(span=9, adjust=False).mean().iloc[-1]
    assert df.Close.iloc[-1] > ema
    assert check_today_events(df, lambda: snapshot(df))['shakeout_today'] is not None
    for vwap in (136.5, 137, None, float('nan')):
        assert check_today_events(df, lambda: snapshot(df, vwap=vwap))['shakeout_today'] is None
    assert check_today_events(df)['shakeout_today'] is None
    previous_ema = df.Close.iloc[:-1].ewm(span=9, adjust=False).mean().iloc[-1]
    low_snapshot = snapshot(df, price=previous_ema, vwap=120)
    low_snapshot['Low'] = 129.0
    assert check_today_events(df, lambda: low_snapshot)['shakeout_today'] is None
    low_snapshot['Close'] = 129.2
    assert check_today_events(df, lambda: low_snapshot)['shakeout_today'] is None


def test_live_snapshot_can_trigger_without_daily_close_or_today_bar():
    df = candidate()
    live = snapshot(df)
    # The daily feed can be stale or still below confirmation levels.
    df.loc[len(df)-1, 'Close'] = 131.5
    event = check_today_events(df, lambda: live)['shakeout_today']
    assert event is not None and event['live_price'] == 136.5
    assert check_today_events(df.iloc[:-1], lambda: live)['shakeout_today'] is not None
    live['Close'] = 135.0
    live['vwap'] = 135.0
    assert check_today_events(df, lambda: live)['shakeout_today'] is None


def test_vwap_failure_does_not_affect_other_events():
    df = candidate()
    def broken():
        raise RuntimeError('feed down')
    good = check_today_events(df, lambda: snapshot(df))
    bad = check_today_events(df, broken)
    assert bad['shakeout_today'] is None
    for key in ('breakout_today', 'reversal_today', 'watchlist', 'pending_breakouts', 'shake_green_today'):
        assert good[key] == bad[key]


def test_session_vwap_uses_only_same_session_minutes(monkeypatch):
    tz = ZoneInfo('Asia/Kolkata')
    now = datetime(2026, 12, 28, 9, 17, tzinfo=tz)
    idx = pd.to_datetime(['2026-12-27 15:29', '2026-12-28 09:15', '2026-12-28 09:16']).tz_localize(tz)
    bars = pd.DataFrame({'Open': [200, 10, 13], 'High': [200, 12, 15], 'Low': [200, 9, 12],
                         'Close': [200, 9, 12], 'Volume': [500, 1, 3]}, index=idx)
    monkeypatch.setattr(daily_scanner, 'ist_now', lambda: now)
    monkeypatch.setattr(daily_scanner, '_get_yf_session', lambda: None)
    monkeypatch.setitem(sys.modules, 'yfinance', SimpleNamespace(Ticker=lambda *a, **kw: SimpleNamespace(history=lambda **kw: bars)))
    result = daily_scanner.fetch_session_snapshot('TEST', date(2026, 12, 28))
    assert result['vwap'] == pytest.approx(12.25)
    assert result['Close'] == 12 and result['Open'] == 10 and result['Volume'] == 4
    bars = bars.iloc[2:]
    assert daily_scanner.fetch_session_snapshot('TEST', date(2026, 12, 28)) is None
    assert daily_scanner.fetch_session_snapshot('TEST', date(2026, 12, 27)) is None
