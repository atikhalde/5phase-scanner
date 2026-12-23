"""Tests for the weekly-V2-parity live scanner upgrade (no network).

Covers: v2_live preset diff vs v2_exact, true-52W pillar, causal breadth
pillar + universe map, causal step_open_trade book walker (TP1 / Chandelier
lock / exits), intraday forming-window gate, Telegram pillar lines, and a
stubbed end-to-end postclose pass (confirm into the book, no duplicates).
"""

import json
from dataclasses import asdict, replace
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from pullback_5phase import (
    PullbackParams,
    causal_daily_features,
    compute_universe_breadth_from_feats,
    enumerate_5phase_breakouts,
    evaluate_pullback_event,
)
from test_pullback_5phase import _make_daily, _turn_fixture

IST = ZoneInfo("Asia/Kolkata")


def _loose(p):
    return replace(p, min_atr_pct=0.0, max_atr_pct=100.0, min_turn_vol_ratio=0.0)


def _entry_trade():
    """(ev, feats, loose trade) for the engineered +2 turn fixture."""
    df = _turn_fixture()
    evs = enumerate_5phase_breakouts("TEST", df, None, 8, 1.5)
    assert len(evs) == 1
    feats = causal_daily_features(df.sort_values("Date").reset_index(drop=True))
    tr = evaluate_pullback_event(evs[0], feats, _loose(PullbackParams.from_preset("v2_exact")))
    assert tr is not None and tr.candle_num == 2
    return evs[0], feats, tr


# --------------------------------------------------------------------------- #
# Preset contract
# --------------------------------------------------------------------------- #
def test_v2_live_differs_from_v2_exact_only_by_52w_and_breadth():
    exact = PullbackParams.from_preset("v2_exact")
    live = PullbackParams.from_preset("v2_live")
    a, b = asdict(live), asdict(exact)
    diff = {k for k in b if a[k] != b[k]}
    assert diff == {"preset_name", "require_52w", "min_market_breadth_pct"}, sorted(diff)
    assert live.require_52w is True and live.min_market_breadth_pct == 42.0
    assert live.require_rally is False  # weekly V2 has no Phase-4a rally rule
    # Weekly V2 exit ladder untouched.
    assert (live.stop_mode, live.scale_out_weight, live.scale_out_r,
            live.post_scale_stop_r, live.chandelier_atr_mult) == ("tight_struct", 0.35, 1.40, -0.50, 3.8)


# --------------------------------------------------------------------------- #
# 52W pillar
# --------------------------------------------------------------------------- #
def test_enumerate_carries_level_52w_and_is_52w():
    ev, _feats, _tr = _entry_trade()
    assert ev.level_52w > 0
    # Fixture breakout close (137) exceeds every prior-252-session high.
    assert ev.is_52w is True
    assert ev.level_52w < ev.brk_close


def test_52w_gate_rejects_far_below_52w_breakout():
    df = _turn_fixture()
    evs = enumerate_5phase_breakouts("TEST", df, None, 8, 1.5)
    feats = causal_daily_features(df.sort_values("Date").reset_index(drop=True))
    params = _loose(PullbackParams.from_preset("v2_live"))
    far = replace(evs[0], level_52w=250.0, is_52w=False)
    notes: list[str] = []
    assert evaluate_pullback_event(far, feats, params, explain_log=notes) is None
    assert any("52W" in n for n in notes)
    near = replace(evs[0], level_52w=100.0, is_52w=False)  # brk_close 135 > 100
    tr = evaluate_pullback_event(near, feats, params)
    assert tr is not None and tr.is_52w is True and tr.level_52w == 100.0


# --------------------------------------------------------------------------- #
# Breadth pillar
# --------------------------------------------------------------------------- #
def test_breadth_gate_rejects_below_42_and_records_value():
    ev, feats, base_tr = _entry_trade()
    params = _loose(replace(PullbackParams.from_preset("v2_live"), require_52w=False))
    entry_s = base_tr.entry_session
    notes: list[str] = []
    assert evaluate_pullback_event(ev, feats, params, explain_log=notes,
                                   market_breadth_map={entry_s: 30.0}) is None
    assert any("breadth" in n.lower() for n in notes)
    tr = evaluate_pullback_event(ev, feats, params, market_breadth_map={entry_s: 55.5})
    assert tr is not None and tr.market_breadth_pct == 55.5
    # Fail-open when no map is available (small --symbols universes).
    tr2 = evaluate_pullback_event(ev, feats, params, market_breadth_map=None)
    assert tr2 is not None and tr2.market_breadth_pct is None


def test_compute_universe_breadth_from_feats():
    dates = ["2024-01-02", "2024-01-03"]
    feats_by_sym = {}
    for s in range(30):
        above = s < 15  # exactly half above EMA50
        feats_by_sym[f"S{s}"] = {
            "dates": dates,
            "c": np.array([110.0 if above else 90.0] * 2),
            "ema50": np.array([100.0, 100.0]),
        }
    m = compute_universe_breadth_from_feats(feats_by_sym, min_symbols=30)
    assert m == {"2024-01-02": 50.0, "2024-01-03": 50.0}
    assert compute_universe_breadth_from_feats(feats_by_sym, min_symbols=31) == {}


# --------------------------------------------------------------------------- #
# Causal book walker (step_open_trade)
# --------------------------------------------------------------------------- #
def _flat_feats(n=20):
    dates = [f"2024-01-{i + 1:02d}" for i in range(n)]
    return {
        "o": np.full(n, 100.0), "h": np.full(n, 101.0), "l": np.full(n, 99.0),
        "c": np.full(n, 100.0), "v": np.full(n, 1000.0),
        "atr14": np.full(n, 2.0), "ema10": np.full(n, 100.0),
        "ema20": np.full(n, 100.0), "ema30": np.full(n, 100.0),
        "ema50": np.full(n, 100.0), "dates": dates,
    }


def _book_rec():
    return {
        "symbol": "TEST", "entry_session": "2024-01-03", "entry": 100.0,
        "stop": 95.0, "initial_stop": 95.0, "risk_pct": 5.0,
        "min_pb_low": 90.0, "qty": 1000, "cur_stop": 95.0,
        "tp1_price": 107.0, "leg1_hit": False, "leg1_notified": False,
        "risk_free_notified": False, "last_checked": "2024-01-03",
    }


def test_step_open_trade_tp1_then_chandelier_lock_then_trail_exit():
    import pullback_5phase_alert as alert

    feats = _flat_feats()
    feats["h"][3], feats["l"][3], feats["c"][3], feats["o"][3] = 108.0, 99.0, 107.0, 100.0   # TP1 (+1.4R=107)
    feats["h"][4], feats["l"][4], feats["c"][4], feats["o"][4] = 130.0, 105.0, 129.0, 106.0  # MFE 6R -> chandelier
    feats["h"][5], feats["l"][5], feats["c"][5], feats["o"][5] = 101.0, 100.0, 100.5, 100.0  # gap below chandelier
    params = PullbackParams.from_preset("v2_exact")

    open_res = alert.step_open_trade(_book_rec(), feats, params, through_session="2024-01-05")
    assert open_res["status"] == "open"
    assert [e["kind"] for e in open_res["events"]] == ["tp1_hit", "chandelier_lock"]
    assert open_res["events"][0]["session"] == "2024-01-04"
    assert open_res["updated"]["cur_stop"] == 122.4  # 130 - 3.8*2.0, causal ATR of bar 4
    assert open_res["updated"]["leg1_hit"] is True
    assert open_res["updated"]["last_checked"] == "2024-01-05"

    closed_res = alert.step_open_trade(_book_rec(), feats, params)
    assert closed_res["status"] == "closed"
    out = closed_res["updated"]["exit"]
    assert out["exit_reason"] == "trail_stop" and out["leg1_hit"] is True
    assert out["exit_session"] == "2024-01-06"
    # 35% @ +7% (TP1 107) + 65% @ 0% (gap open 100) = +2.45 gross, -0.22 cost.
    assert abs(out["net_pct"] - 2.23) < 1e-9


def test_step_open_trade_plain_stop_before_tp1():
    import pullback_5phase_alert as alert

    feats = _flat_feats()
    feats["l"][3] = 90.0
    res = alert.step_open_trade(_book_rec(), feats, PullbackParams.from_preset("v2_exact"))
    assert res["status"] == "closed"
    out = res["updated"]["exit"]
    assert out["exit_reason"] == "stop" and out["exit_price"] == 95.0 and out["leg1_hit"] is False
    assert abs(out["net_pct"] - (-5.22)) < 1e-9


# --------------------------------------------------------------------------- #
# Forming-window gate + formatters
# --------------------------------------------------------------------------- #
def test_forming_after_parse_and_env(monkeypatch):
    import pullback_5phase_alert as alert

    assert alert._parse_hhmm_min("14:45") == 885
    assert alert._parse_hhmm_min("garbage") == 885
    monkeypatch.setenv("FORMING_AFTER_IST", "15:00")
    assert alert._forming_after_min() == 900


def test_intraday_forming_gate_blocks_before_window(tmp_path, monkeypatch, capsys):
    import pullback_5phase_alert as alert
    from types import SimpleNamespace

    monkeypatch.setattr(alert, "STATE_OWN", tmp_path / "state.json")
    monkeypatch.setenv("ALERT_STATE_FILE", str(tmp_path / "sent.json"))
    monkeypatch.delenv("ALERT_OUTBOX", raising=False)
    today = alert.ist_today().isoformat()
    tr = SimpleNamespace(
        symbol="TEST", breakout_session="2024-01-02", entry_session=today, candle_num=2,
        anchor_high=100.0, anchor_date="2023-06-01", days_since=120, dry90=12,
        brk_close=105.0, level_52w=104.0, is_52w=True, market_breadth_pct=55.0,
        rally_confirmed="n/a", entry=104.0, stop=100.0, risk_pct=3.85,
        turn_clv=0.8, pb_vol_ratio=0.5, turn_vol_ratio=1.2, atr_pct=3.0)
    cand = {"trade": tr, "min_pb_low": 99.0, "feats": {}, "event": None}
    monkeypatch.setattr(alert, "discover_trades",
                        lambda symbols, params: ([cand], {}, {}))
    params = PullbackParams.from_preset("v2_live")
    morning = datetime(2026, 1, 5, 10, 0, tzinfo=IST)

    rc = alert.run_intraday(params, ["TEST"], True, None, None, force=False, now=morning)
    assert rc == 0
    out = capsys.readouterr().out
    assert "before forming window" in out and "[DRY-RUN]" not in out

    rc = alert.run_intraday(params, ["TEST"], True, None, None, force=True, now=morning)
    assert rc == 0
    out = capsys.readouterr().out
    assert "PULLBACK TURN FORMING" in out and "Breadth 55.0%" in out


def test_telegram_pillars_and_live_exit_formatters():
    from telegram_helper import format_pullback_confirm, format_pullback_exit

    tr = {
        "breakout_session": "2024-01-02", "entry_session": "2024-01-04", "candle_num": 2,
        "anchor_high": 100.0, "anchor_date": "2023-06-01", "days_since": 120, "dry90": 12,
        "brk_close": 105.0, "entry": 104.0, "stop": 100.0, "tp1_price": 109.6,
        "risk_pct": 3.85, "turn_clv": 0.8, "pb_vol_ratio": 0.5, "turn_vol_ratio": 1.2,
        "atr_pct": 3.0, "qty": 961, "risk_rs": 3844.0,
        "level_52w": 103.0, "is_52w": True, "market_breadth_pct": 55.0,
        "rally_confirmed": "n/a", "cur_stop": 100.0,
    }
    msg = format_pullback_confirm(tr, "TEST")
    assert "52W 103.0" in msg and "Breadth 55.0%" in msg
    assert "No Phase-4a rally rule" in msg
    assert "TP1 FORMING" in format_pullback_exit({**tr, "exit_reason": "tp1_live"}, "TEST")
    assert "SL FORMING" in format_pullback_exit({**tr, "exit_reason": "sl_live"}, "TEST")


# --------------------------------------------------------------------------- #
# Stubbed end-to-end postclose pass
# --------------------------------------------------------------------------- #
def _daily_ending(end_date, n=300, seed=0):
    """_make_daily geometry, but with the calendar ending at `end_date`."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=end_date, periods=n)
    close = 100.0 + np.cumsum(rng.normal(0, 0.5, n))
    close[n - 130] = 130.0
    vol = np.full(n, 1_000_000.0)
    vol[n - 90:n - 10] = 300_000.0
    close[n - 10] = 135.0
    vol[n - 10] = 3_000_000.0
    close[n - 9] = 132.0
    close[n - 8] = 137.0
    open_ = close + rng.normal(0, 0.3, n)
    open_[n - 10], open_[n - 9], open_[n - 8] = 128.0, 134.0, 132.5
    high = np.maximum(open_, close) + 1.0
    low = np.minimum(open_, close) - 1.0
    high[n - 10], high[n - 8] = 136.0, 138.0
    low[n - 10], low[n - 9], low[n - 8] = 127.0, 131.0, 131.5
    # Bars after the entry stay flat above the stop so the trade remains open
    # (the raw random-walk tail would stop it out immediately).
    for j in range(n - 7, n):
        open_[j], high[j], low[j], close[j] = 136.0, 137.0, 135.0, 136.0
    return pd.DataFrame({"Date": dates, "Open": open_, "High": high,
                         "Low": low, "Close": close, "Volume": vol})


def test_postclose_stubbed_confirm_and_no_duplicate(tmp_path, monkeypatch):
    import pullback_5phase_alert as alert

    last_sess = alert._session_date()
    df = _daily_ending(last_sess)
    monkeypatch.setattr(alert, "get_history_dual_api", lambda s, a, b: df)
    monkeypatch.setattr(alert, "is_fresh", lambda d, *a, **k: True)
    monkeypatch.setattr(alert, "STATE_OWN", tmp_path / "state.json")
    monkeypatch.setenv("ALERT_STATE_FILE", str(tmp_path / "sent.json"))
    monkeypatch.delenv("ALERT_OUTBOX", raising=False)
    monkeypatch.setenv("ALERT_DEDUP", "1")

    params = _loose(PullbackParams.from_preset("v2_exact"))  # breadth/52w off: 1-symbol universe fails open anyway
    # Entry sits 7 sessions before the data end -> needs a 10-session catch-up.
    assert alert.run_postclose(params, ["TEST"], True, None, None, catchup_sessions=10) == 0
    st = json.loads((tmp_path / "state.json").read_text())
    assert len(st["open"]) == 1 and len(st["closed"]) == 0
    rec = st["open"][0]
    assert rec["symbol"] == "TEST" and rec["candle_num"] == 2
    assert rec["initial_stop"] == rec["stop"] < rec["entry"]
    assert rec["level_52w"] > 0 and rec["market_breadth_pct"] is None  # <30 symbols -> fail-open
    assert rec["last_checked"] == df["Date"].iloc[-1].strftime("%Y-%m-%d")

    # Rerun: same cycle must not duplicate the book entry.
    assert alert.run_postclose(params, ["TEST"], True, None, None, catchup_sessions=10) == 0
    st2 = json.loads((tmp_path / "state.json").read_text())
    assert len(st2["open"]) == 1 and len(st2["closed"]) == 0


def test_make_daily_import_sanity():
    # Guards the shared fixture import used above.
    assert len(_make_daily(300)) == 300


def test_backtest_cli_breadth_uses_full_universe_not_just_breakouts(tmp_path, capsys):
    """Regression: the CLI second pass must build breadth over every scanned
    symbol. With 34 declining symbols (Close<EMA50) + 1 qualifying breakout,
    breadth on the entry session is ~3% < 42% gate -> 0 trades. If the map
    were built from breakout symbols only (<30 -> empty -> fail-open), the
    engineered trade would (wrongly) appear."""
    import pullback_5phase

    end = pd.Timestamp("2026-06-30")
    good = _daily_ending(end, n=300)
    good.to_csv(tmp_path / "GOOD.csv", index=False)
    dates = good["Date"]
    n = len(dates)
    close = 200.0 - np.arange(n) * 0.2  # steady decline -> below EMA50 later on
    open_ = close + 0.3
    decline = pd.DataFrame({
        "Date": dates, "Open": open_, "High": np.maximum(open_, close) + 1.0,
        "Low": np.minimum(open_, close) - 1.0, "Close": close,
        "Volume": np.full(n, 1_000_000.0),
    })
    for i in range(34):
        decline.to_csv(tmp_path / f"DOWN{i}.csv", index=False)

    rc = pullback_5phase.main([
        "--data-dir", str(tmp_path), "--preset", "v2_live",
        "--no-pdf", "--show-trades", "0",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Market breadth map:" in out
    assert "pullbacks : 0" in out


def test_postclose_stubbed_book_trade_closes_after_tp1(tmp_path, monkeypatch, capsys):
    """End-to-end postclose walk: a pre-loaded open trade that banks TP1,
    locks the chandelier and trails out must land in `closed` with the
    blended net%, and print both the TP1 and exit alerts (dry-run)."""
    import pullback_5phase_alert as alert

    dates = pd.bdate_range("2024-01-01", periods=8)
    o = [100.0] * 8; h = [101.0] * 8; l = [99.0] * 8; c = [100.0] * 8
    h[3], l[3], c[3], o[3] = 108.0, 99.0, 107.0, 100.0    # TP1 bar (entry idx2, +1.4R=107)
    h[4], l[4], c[4], o[4] = 130.0, 105.0, 129.0, 106.0   # chandelier lock 122.4
    h[5], l[5], c[5], o[5] = 101.0, 100.0, 100.5, 100.0   # gap below -> trail exit @100
    df = pd.DataFrame({"Date": dates[:6], "Open": o[:6], "High": h[:6],
                       "Low": l[:6], "Close": c[:6], "Volume": [1000.0] * 6})
    rec = _book_rec()
    rec["entry_session"] = dates[2].strftime("%Y-%m-%d")
    state = {"version": 1, "open": [rec], "closed": [], "last_run": None, "last_run_at": None}
    (tmp_path / "state.json").write_text(json.dumps(state))

    monkeypatch.setattr(alert, "get_history_dual_api", lambda s, a, b: df)
    monkeypatch.setattr(alert, "is_fresh", lambda d, *a, **k: True)
    monkeypatch.setattr(alert, "STATE_OWN", tmp_path / "state.json")
    monkeypatch.setenv("ALERT_STATE_FILE", str(tmp_path / "sent.json"))
    monkeypatch.delenv("ALERT_OUTBOX", raising=False)
    monkeypatch.setenv("ALERT_DEDUP", "1")

    params = PullbackParams.from_preset("v2_exact")
    assert alert.run_postclose(params, [], True, None, None) == 0
    st = json.loads((tmp_path / "state.json").read_text())
    assert st["open"] == [] and len(st["closed"]) == 1
    closed = st["closed"][0]
    assert closed["exit_reason"] == "trail_stop" and closed["leg1_hit"] is True
    assert abs(closed["net_pct"] - 2.23) < 1e-9
    assert closed["leg1_notified"] is True
    out = capsys.readouterr().out
    assert "TRANCHE 1 BANKED" in out and "PULLBACK" in out and "WINNER CLOSED" in out
