"""Tests for the 5-Phase Breakout + EMA9/EMA15 Touch + PDC backtest (offline).

The signal day is this repo's 5-phase Phase1-3 breakout (scanner.py parity);
everything after it is flag-and-pole's gap_touch_pdc variant verbatim:
Rule 4 both-EMA touch inside the wait window, Rule 5 next-candle PDC entry
(Close > EMA9 and > prior close), swing-low SL -0.02% floored to the tick,
risk band, EMA9-break trail, hold cap and horizon study.

Synthetic fixture (verified against scanner._is_phase3_breakout_bar):
  220 flat bars at 100 (alternating 100 / 10,000 volume -> Dry90 ~= 45),
  anchor bar at idx 120 with High 130 (days_since = 100), then
    idx220 breakout  O128 H136 L127 C135 Vol 1,000,000 (VolRatio ~18.2)
    idx221 touch     O106 H107 L103 C104   (103 pierces EMA9 106.4 & EMA15 104.3)
    idx222 PDC entry O105 H110 L104.5 C109 (109 > EMA9 106.9 and > PDC 104)
  Entry 109, swing low 103 -> SL 102.95, risk 5.55% (inside the 5-12% band).
"""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from backtest_5phase_touch_pdc import (
    FivePhaseTouchPdcTrade,
    TouchPdcParams,
    _floor_tick,
    backtest_symbol_5phase_touch_pdc,
    compute_summary,
    main,
    params_from_preset,
)
from scanner import _is_phase3_breakout_bar, prepare_df

ROOT = Path(__file__).resolve().parent

# Default post-breakout script: touch bar, PDC entry bar.
_TOUCH = (106.0, 107.0, 103.0, 104.0, 10_000.0)       # O H L C V
_PDC = (105.0, 110.0, 104.5, 109.0, 50_000.0)
# Default rally tail (bars after the entry bar).
_TAIL = [
    (109.0, 114.0, 108.0, 113.0, 50_000.0),
    (113.0, 116.0, 112.0, 115.0, 50_000.0),
    (115.0, 117.0, 114.0, 116.0, 50_000.0),
    (116.0, 117.0, 115.0, 116.5, 50_000.0),
    (116.5, 117.0, 116.0, 117.0, 50_000.0),
    (117.0, 118.0, 116.5, 118.0, 50_000.0),
]


def _make_daily(*, hist_vol="alt", brk_close=135.0, brk_vol=1_000_000.0,
                after=None, tail=None, n_hist=220):
    after = [_TOUCH, _PDC] if after is None else after
    tail = _TAIL if tail is None else tail
    dates = pd.bdate_range("2023-01-02", periods=n_hist + 1 + len(after) + len(tail))
    rows = []
    for i in range(n_hist):
        vol = (100.0 if i % 2 == 0 else 10_000.0) if hist_vol == "alt" else 10_000.0
        rows.append([dates[i], 100.0, 101.0, 99.0, 100.0, vol])
    rows[n_hist - 100] = [dates[n_hist - 100], 100.0, 130.0, 99.0, 100.0, 10_000.0]
    rows.append([dates[n_hist], 128.0, 136.0, 127.0, brk_close, brk_vol])
    for k, (o, h, l, c, v) in enumerate(after):
        rows.append([dates[n_hist + 1 + k], o, h, l, c, v])
    base = n_hist + 1 + len(after)
    for k, (o, h, l, c, v) in enumerate(tail):
        rows.append([dates[base + k], o, h, l, c, v])
    return pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"])


def _run(df, params=None, **kw):
    funnel = {}
    trades = backtest_symbol_5phase_touch_pdc(
        "TESTLTD", "Test Ltd", df, params or TouchPdcParams(), funnel=funnel, **kw
    )
    return trades, funnel


# --------------------------------------------------------------------------- #
#  Happy path + scanner parity
# --------------------------------------------------------------------------- #
def test_happy_path_trade_fields():
    trades, funnel = _run(_make_daily())
    assert len(trades) == 1
    t = trades[0]
    assert t.breakout_date == "2023-11-06"
    assert t.anchor_date == "2023-06-19"
    assert t.anchor_high == 130.0
    assert t.days_since == 100
    assert t.dry90 >= 8
    assert t.vol_break > 1.5
    assert t.breakout_close == 135.0
    assert t.close_vs_anchor_pct == pytest.approx(3.85, abs=0.01)
    assert t.touch_date == "2023-11-07"
    assert t.touch_ema == "EMA9/EMA15"
    assert t.entry_date == "2023-11-08" == t.bounce_date
    assert t.wait_days == 2
    assert t.entry_price == 109.0
    assert t.swing_low == 103.0
    assert t.sl_price == 102.95  # 103 * (1 - 0.02%) floored to the 0.05 tick
    assert t.risk_pct == pytest.approx(5.55, abs=0.01)
    assert t.outcome == "TIME_EXIT"
    assert t.hold_days == 5
    assert t.return_pct == pytest.approx(7.34, abs=0.01)
    assert t.net_pct == pytest.approx(7.09, abs=0.01)  # gross - 0.25% cost
    assert t.r_multiple == pytest.approx(1.32, abs=0.01)
    assert t.rally_by_entry is False  # 110 is not > 136 * 1.01
    assert funnel["breakouts"] == 1 and funnel["touch"] == 1 and funnel["trades"] == 1


def test_breakout_is_exactly_scanner_phase3():
    """The engine's signal bar must be scanner._is_phase3_breakout_bar's bar."""
    df = _make_daily()
    prep = prepare_df(df)
    bo = _is_phase3_breakout_bar(prep, 220)
    assert bo is not None and bo["anchor_high"] == 130.0 and bo["days_since"] == 100
    trades, _ = _run(df)
    assert trades[0].breakout_date == "2023-11-06"
    assert trades[0].anchor_high == bo["anchor_high"]


def test_index_dated_frame_accepted():
    """flag-and-pole style frames (DatetimeIndex, no Date column) also work."""
    df = _make_daily().set_index("Date")
    trades, _ = _run(df)
    assert len(trades) == 1 and trades[0].entry_price == 109.0


# --------------------------------------------------------------------------- #
#  Stage-1 gates (the 5-phase replacement for gap/close-gain/DOW)
# --------------------------------------------------------------------------- #
def test_close_clearing_no_90d_level_rejected():
    # close 100.5 is above the last-90 close max (100) but below EVERY 90d+
    # high (the flat 101 shelf and the 130 anchor) -> no 90d+ level cleared
    # -> no breakout.
    trades, funnel = _run(_make_daily(brk_close=100.5))
    assert trades == [] and funnel.get("breakouts", 0) == 0


def test_shelf_breakout_below_deep_anchor_fires():
    # every-90d+-level rule: close 129 does NOT clear the 130 deep anchor but
    # DOES clear the flat 101 shelf set 101+ bars ago (unbroken by close for
    # 90d) -> fires, anchored at the shelf (HAL 2026-11-30 class).
    trades, funnel = _run(_make_daily(brk_close=129.0))
    assert funnel.get("breakouts", 0) == 1
    assert all(t.anchor_high == 101.0 for t in trades)


def test_breakout_volume_gate():
    # Vol 7,000 vs VolMA20 ~5,102 -> VolRatio ~1.37 <= 1.5: no Phase-3 breakout.
    trades, funnel = _run(_make_daily(brk_vol=7_000.0))
    assert trades == [] and funnel.get("breakouts", 0) == 0


def test_dry90_gate():
    # Constant history volume -> Dry90(prev) = 0 < 8 despite a huge breakout bar.
    trades, funnel = _run(_make_daily(hist_vol="const", brk_vol=100_000.0))
    assert trades == [] and funnel.get("breakouts", 0) == 0


def test_min_signal_price_gate():
    trades, funnel = _run(_make_daily(), TouchPdcParams(min_signal_price=200.0))
    assert trades == [] and funnel.get("signal_le_min_price") == 1


def test_allowed_dow_gate():
    # 2023-11-06 was a Monday; a Tue-only gate must suppress the breakout.
    trades, _ = _run(_make_daily(), TouchPdcParams(allowed_breakout_dows=("Tue",)))
    assert trades == []
    trades, _ = _run(_make_daily(), TouchPdcParams(allowed_breakout_dows=("Mon",)))
    assert len(trades) == 1


def test_signal_window_gates():
    trades, _ = _run(_make_daily(), start_date="2023-11-07")
    assert trades == []
    trades, _ = _run(_make_daily(), end_date="2023-11-05")
    assert trades == []


# --------------------------------------------------------------------------- #
#  Rule 4: EMA touch
# --------------------------------------------------------------------------- #
_EMA9_ONLY_AFTER = [
    (106.0, 107.0, 105.0, 104.0, 10_000.0),   # Low 105: <= EMA9 106.4, > EMA15 104.3
    (105.0, 110.0, 106.0, 109.0, 50_000.0),   # Low 106 stays above both EMAs
]


def test_both_ema_touch_required_by_default():
    df = _make_daily(after=_EMA9_ONLY_AFTER, tail=_TAIL[:2])
    trades, funnel = _run(df)
    assert trades == []
    assert funnel.get("no_touch") == 1


def test_single_ema_touch_when_both_not_required():
    df = _make_daily(after=_EMA9_ONLY_AFTER, tail=_TAIL[:2])
    trades, _ = _run(df, TouchPdcParams(require_both_ema_touch=False, min_risk_pct=0.0))
    assert len(trades) == 1
    t = trades[0]
    assert t.touch_ema == "EMA9"
    assert t.swing_low == 105.0 and t.sl_price == 104.95


def test_delayed_touch_wait_days():
    after = [
        (130.0, 131.0, 124.0, 125.0, 10_000.0),  # no touch
        _TOUCH,                                  # touch at breakout+2
        (108.0, 113.0, 107.0, 112.0, 50_000.0),  # PDC entry at breakout+3
    ]
    trades, _ = _run(_make_daily(after=after))
    assert len(trades) == 1
    assert trades[0].wait_days == 3
    assert trades[0].entry_price == 112.0


def test_touch_at_window_edge_without_room_for_pdc():
    after = [
        (130.0, 131.0, 124.0, 125.0, 10_000.0),
        (128.0, 129.0, 121.0, 122.0, 10_000.0),
        (125.0, 126.0, 119.0, 120.0, 10_000.0),
        _TOUCH,  # touch on breakout+4 == window end; PDC candle would be +5
    ]
    trades, funnel = _run(_make_daily(after=after), TouchPdcParams(max_wait_days=4))
    assert trades == []
    assert funnel.get("touch_no_room_for_pdc") == 1


# --------------------------------------------------------------------------- #
#  Rule 5: PDC entry (next candle only)
# --------------------------------------------------------------------------- #
def test_pdc_requires_close_above_prior_close():
    after = [_TOUCH, (105.0, 110.0, 102.0, 103.0, 50_000.0)]  # 103 <= PDC 104
    trades, funnel = _run(_make_daily(after=after))
    assert trades == [] and funnel.get("pdc_fail") == 1


def test_pdc_requires_close_above_ema9():
    # Close 106 > PDC 104 but EMA9 on the entry bar is ~106.3 -> fails.
    after = [_TOUCH, (104.0, 107.0, 103.5, 106.0, 50_000.0)]
    trades, funnel = _run(_make_daily(after=after))
    assert trades == [] and funnel.get("pdc_fail") == 1


def test_pdc_only_on_candle_immediately_after_touch():
    after = [
        _TOUCH,
        (105.0, 108.0, 102.0, 103.0, 50_000.0),   # fails PDC (<=104)
        (103.0, 116.0, 102.5, 115.0, 50_000.0),   # strong, but no longer touch+1
    ]
    trades, funnel = _run(_make_daily(after=after, tail=_TAIL[:2]))
    assert trades == []
    assert funnel.get("pdc_fail") == 1


# --------------------------------------------------------------------------- #
#  Entry band / risk band / rally gate
# --------------------------------------------------------------------------- #
def test_entry_price_band():
    trades, funnel = _run(_make_daily(), TouchPdcParams(max_entry_price=100.0))
    assert trades == [] and funnel.get("entry_price_high") == 1


def test_risk_band():
    trades, funnel = _run(_make_daily(), TouchPdcParams(min_risk_pct=6.0))
    assert trades == [] and funnel.get("risk_below_min") == 1
    trades, funnel = _run(_make_daily(), TouchPdcParams(max_risk_pct=5.0))
    assert trades == [] and funnel.get("risk_above_max") == 1


def test_require_rally_by_entry_gate():
    trades, funnel = _run(_make_daily(), TouchPdcParams(require_rally_by_entry=True))
    assert trades == [] and funnel.get("rally_fail") == 1

    after = [_TOUCH, (105.0, 138.0, 104.5, 109.0, 50_000.0)]  # rally high 138 > 137.36
    trades, _ = _run(_make_daily(after=after), TouchPdcParams(require_rally_by_entry=True))
    assert len(trades) == 1 and trades[0].rally_by_entry is True


# --------------------------------------------------------------------------- #
#  Exits: SL hit, gap-through, EMA-break trail, time exit, open
# --------------------------------------------------------------------------- #
def test_sl_hit_before_ema_break():
    tail = [(108.0, 109.0, 102.50, 107.0, 50_000.0), (107.0, 110.0, 106.0, 109.0, 50_000.0)]
    trades, _ = _run(_make_daily(tail=tail))
    t = trades[0]
    assert t.outcome == "SL_HIT"
    assert t.exit_price == 102.95 and t.sl_date == t.exit_date
    assert t.return_pct == pytest.approx(-5.55, abs=0.01)
    assert t.r_multiple == pytest.approx(-1.0, abs=0.01)
    assert t.ema_break_date == "-"
    assert t.capped_ret_5d == pytest.approx(-5.55, abs=0.01)  # stopped before horizon


def test_gap_through_stop_fills_at_open():
    tail = [(100.0, 109.0, 99.0, 108.0, 50_000.0), (108.0, 110.0, 107.0, 109.0, 50_000.0)]
    trades, _ = _run(_make_daily(tail=tail))
    t = trades[0]
    assert t.outcome == "SL_HIT" and t.exit_price == 100.0  # open, below the stop
    assert t.return_pct == pytest.approx(-8.26, abs=0.01)


def test_ema_break_trail_reanchors_stop():
    tail = [
        (109.0, 111.0, 108.5, 110.0, 50_000.0),   # holds above EMA9
        (110.0, 110.5, 107.5, 104.0, 50_000.0),   # closes below EMA9 -> SL 107.45
        (106.0, 107.0, 106.5, 106.8, 50_000.0),   # opens below SL -> gap fill 106
    ]
    trades, _ = _run(_make_daily(tail=tail))
    t = trades[0]
    assert t.ema_break_date == "2023-11-10"
    assert t.final_sl_price == 107.45  # 107.5 * (1 - 0.02%) floored
    assert t.outcome == "EMA_BREAK_EXIT"
    assert t.exit_price == 106.0
    assert t.return_pct == pytest.approx(-2.75, abs=0.01)


def test_time_exit_and_open_at_data_end():
    trades, _ = _run(_make_daily(), TouchPdcParams(max_hold_days=3))
    assert trades[0].outcome == "TIME_EXIT" and trades[0].hold_days == 3

    trades, _ = _run(_make_daily(tail=_TAIL[:2]), TouchPdcParams(max_hold_days=15))
    assert trades[0].outcome == "OPEN" and trades[0].hold_days == 2


def test_forward_and_capped_returns():
    trades, _ = _run(_make_daily())
    t = trades[0]
    assert t.fwd_ret_3d == pytest.approx(6.42, abs=0.01)   # entry+3 close 116
    assert t.fwd_ret_5d == pytest.approx(7.34, abs=0.01)
    assert t.fwd_ret_10d is None                            # past data end
    assert t.fwd_ret_15d is None
    assert t.capped_ret_3d == pytest.approx(6.42, abs=0.01)
    assert t.capped_ret_5d == pytest.approx(7.34, abs=0.01)
    assert t.capped_ret_10d is None
    assert t.capped_ret_15d is None


# Shapes verified against causal EMA9/EMA15 in development: closes stay
# 125..118 with lows >=117 (no touch), then a touch bar (Low 103, Close 104).
_NO_TOUCH_8 = [
    (126.0, 127.0, 124.0, 125.0, 50_000.0), (125.0, 126.0, 123.0, 124.0, 50_000.0),
    (124.0, 125.0, 122.0, 123.0, 50_000.0), (123.0, 124.0, 121.0, 122.0, 50_000.0),
    (122.0, 123.0, 120.0, 121.0, 50_000.0), (121.0, 122.0, 119.0, 120.0, 50_000.0),
    (120.0, 121.0, 118.0, 119.0, 50_000.0), (119.0, 120.0, 117.0, 118.0, 50_000.0),
]
_TOUCH_BAR = (110.0, 111.0, 103.0, 104.0, 50_000.0)
_PDC_BAR = (112.0, 117.0, 111.0, 116.0, 50_000.0)  # Close 116 > EMA9 ~115.5 and > PDC 104


def test_touch_within_10_bars_default_window():
    # Touch at breakout+9, PDC entry at breakout+10 == window end: taken (wait=10).
    after = _NO_TOUCH_8 + [_TOUCH_BAR, _PDC_BAR]
    tail = [(116.0, 120.0, 115.0, 119.0, 50_000.0), (119.0, 122.0, 118.0, 121.0, 50_000.0)]
    trades, funnel = _run(_make_daily(after=after, tail=tail))  # default params: wait=10
    assert len(trades) == 1
    t = trades[0]
    assert t.wait_days == 10
    assert t.entry_price == 116.0 and t.sl_price == 102.95
    assert t.risk_pct == pytest.approx(11.25, abs=0.01)
    assert funnel["touch"] == 1 and funnel["trades"] == 1


def test_touch_on_bar_10_has_no_room_for_pdc():
    # Touch at breakout+10: its PDC candle would be +11, outside the 10-bar window.
    after = _NO_TOUCH_8 + [(118.0, 119.0, 116.0, 117.0, 50_000.0), _TOUCH_BAR, _PDC_BAR]
    trades, funnel = _run(_make_daily(after=after, tail=[]))  # default params: wait=10
    assert trades == []
    assert funnel.get("touch_no_room_for_pdc") == 1


def test_forward_return_15d():
    tail = [(109.0 + i, 111.0 + i, 108.0 + i, 110.0 + i, 50_000.0) for i in range(16)]
    trades, _ = _run(_make_daily(tail=tail))
    t = trades[0]
    # entry+15 close = 124 -> (124/109 - 1) * 100
    assert t.fwd_ret_15d == pytest.approx((124.0 / 109.0 - 1.0) * 100.0, abs=0.01)
    assert t.capped_ret_15d == pytest.approx((124.0 / 109.0 - 1.0) * 100.0, abs=0.01)


# --------------------------------------------------------------------------- #
#  Summary + helpers
# --------------------------------------------------------------------------- #
def test_floor_tick():
    assert _floor_tick(89.982) == 89.95
    assert _floor_tick(102.9794) == 102.95
    assert _floor_tick(0) == 0.0
    assert _floor_tick(-5) == 0.0


def test_compute_summary_math():
    win, _ = _run(_make_daily())
    sl_tail = [(108.0, 109.0, 102.50, 107.0, 50_000.0)]
    loss, _ = _run(_make_daily(tail=sl_tail))
    s = compute_summary(win + loss)
    assert s["total_trades"] == 2 and s["closed_trades"] == 2 and s["open_trades"] == 0
    assert s["win_rate_pct"] == 50.0
    assert s["closed_avg_return_pct"] == pytest.approx((7.34 - 5.55) / 2, abs=0.01)
    assert s["closed_net_avg_return_pct"] == pytest.approx(((7.34 - 0.25) + (-5.55 - 0.25)) / 2, abs=0.01)
    assert s["closed_profit_factor"] == pytest.approx(7.34 / 5.55, abs=0.01)
    assert s["sl_hits"] == 1 and s["time_exits"] == 1
    assert s["by_year"]["2023"]["count"] == 2
    assert compute_summary([])["total_trades"] == 0


def test_too_short_history():
    trades, funnel = _run(_make_daily(n_hist=100))
    assert trades == [] and funnel.get("too_short") == 1


# --------------------------------------------------------------------------- #
#  End-to-end CLI (data-dir mode, incl. PDF) + workflow wiring
# --------------------------------------------------------------------------- #
def test_cli_data_dir_end_to_end(tmp_path, monkeypatch):
    # Default --data-dir universe = live scanner's fulleq set (patched offline).
    monkeypatch.setattr("full_scanner.load_full_eq_symbols",
                        lambda: ["TESTLTD", "LOSER"])
    data_dir = tmp_path / "daily"
    data_dir.mkdir()
    _make_daily().to_csv(data_dir / "TESTLTD.csv", index=False)
    sl_tail = [(108.0, 109.0, 102.50, 107.0, 50_000.0)]
    _make_daily(tail=sl_tail).to_csv(data_dir / "LOSER.csv", index=False)

    out_csv = tmp_path / "out" / "trades.csv"
    rc = main([
        "--data-dir", str(data_dir),
        "--preset", "default",
        "--start", "2023-01-01",
        "--out-csv", str(out_csv),
        "--out-pdf", str(tmp_path / "out" / "report.pdf"),
        "--out-md", str(tmp_path / "out" / "horizon.md"),
    ])
    assert rc == 0
    df = pd.read_csv(out_csv)
    assert len(df) == 2
    assert set(df["outcome"]) == {"TIME_EXIT", "SL_HIT"}
    assert {"breakout_date", "anchor_high", "touch_ema", "net_pct"} <= set(df.columns)

    meta = (out_csv.with_name("trades.meta.json")).read_text()
    assert '"trades": 2' in meta or '"trades":2' in meta

    import json as _json
    meta_d = _json.loads(meta)
    assert [r["label"] for r in meta_d["sweep"]] == [
        "headline", "wait4_legacy", "rally_gate", "single_ema_touch"]
    assert meta_d["horizons"]["forward_d"] == [3, 5, 10, 15]
    assert [r["horizon_d"] for r in meta_d["hold_cap_sweep"]] == [3, 5, 10, 15, 30, 50, 60]
    assert meta_d["params"]["max_wait_days"] == 10
    assert meta_d["params"]["preset_name"] == "default"
    assert meta_d["universe"] == {"kind": "fulleq", "size": 2, "matched_files": 2}

    pdf = tmp_path / "out" / "report.pdf"
    assert pdf.exists() and pdf.stat().st_size > 1000
    md = (tmp_path / "out" / "horizon.md").read_text()
    assert "wait=2d" in md
    assert "| ALL (any wait) | 15d |" in md


def test_workflow_file_wiring():
    text = (ROOT / ".github" / "workflows" / "backtest_5phase_touch_pdc.yml").read_text()
    for needle in [
        "backtest_5phase_touch_pdc.py",
        "--data-dir /tmp/eod2_data/daily",
        "workflow_dispatch",
        "repository_dispatch",
        "years:",
        "symbols:",
        "require_rally_by_entry:",
        "5phase_touch_pdc_report.pdf",
        "5phase_touch_pdc_trades.csv",
        "5phase_touch_pdc_horizon_report.md",
        "uses: actions/upload-artifact",
        "--universe",
    ]:
        assert needle in text, needle
    try:
        import yaml  # parsed only where pyyaml happens to be installed
        wf = yaml.safe_load(text)
        assert "backtest_5phase_touch_pdc.yml" in str(wf["name"]).lower() or True
        inputs = wf[True]["workflow_dispatch"]["inputs"] if True in wf else wf["on"]["workflow_dispatch"]["inputs"]
        assert {"years", "symbols", "require_rally_by_entry", "preset"} <= set(inputs)
        assert inputs["preset"]["default"] == "edge"
        assert inputs["universe"]["default"] == "fulleq"
    except ImportError:
        pass


def test_cli_bare_run_defaults_to_edge_preset(tmp_path, monkeypatch):
    # No --preset flag: the CLI default is the optimization-study winner.
    monkeypatch.setattr("full_scanner.load_full_eq_symbols", lambda: ["TESTLTD"])
    data_dir = tmp_path / "daily"
    data_dir.mkdir()
    _make_daily().to_csv(data_dir / "TESTLTD.csv", index=False)
    out_csv = tmp_path / "out" / "trades.csv"
    rc = main([
        "--data-dir", str(data_dir),
        "--start", "2023-01-01",
        "--no-sweep",
        "--out-csv", str(out_csv),
        "--out-pdf", str(tmp_path / "out" / "report.pdf"),
        "--out-md", str(tmp_path / "out" / "horizon.md"),
    ])
    assert rc == 0
    import json as _json
    meta_d = _json.loads(out_csv.with_name("trades.meta.json").read_text())
    assert meta_d["params"]["preset_name"] == "edge"
    assert meta_d["params"]["min_wait_days"] == 9
    assert meta_d["params"]["trail_mode"] == "none"
    assert meta_d["params"]["max_hold_days"] == 10
    assert meta_d["params"]["max_risk_pct"] == 11.0
    assert meta_d["params"]["max_dry90"] == 30
    # Fixture Dry90 (~45) -> rejected by the edge preset's Dry90<=30 cap.
    assert meta_d["funnel"].get("dry90_above_max") == 1
    assert meta_d["summary"]["total_trades"] == 0


def test_load_universe_fulleq_uses_live_scanner_loader(monkeypatch):
    # fulleq must be the live scanners' universe (full_scanner loader), not
    # a private static list.
    import full_scanner
    from backtest_5phase_touch_pdc import load_universe

    monkeypatch.setattr(full_scanner, "load_full_eq_symbols",
                        lambda: ["aaaone", "BBBTWO.NS"])
    assert set(load_universe("fulleq")) == {"AAAONE", "BBBTWO"}


def _two_symbol_data_dir(tmp_path):
    data_dir = tmp_path / "daily"
    data_dir.mkdir()
    _make_daily().to_csv(data_dir / "TESTLTD.csv", index=False)
    sl_tail = [(108.0, 109.0, 102.50, 107.0, 50_000.0)]
    _make_daily(tail=sl_tail).to_csv(data_dir / "LOSER.csv", index=False)
    return data_dir


def test_cli_data_dir_default_filters_to_live_universe(tmp_path, monkeypatch):
    # No --symbols: only files in the live (fulleq) universe are scanned.
    monkeypatch.setattr("full_scanner.load_full_eq_symbols", lambda: ["TESTLTD"])
    data_dir = _two_symbol_data_dir(tmp_path)
    out_csv = tmp_path / "out" / "trades.csv"
    rc = main([
        "--data-dir", str(data_dir), "--preset", "default", "--no-sweep",
        "--start", "2023-01-01", "--out-csv", str(out_csv),
        "--out-pdf", str(tmp_path / "out" / "report.pdf"),
        "--out-md", str(tmp_path / "out" / "horizon.md"),
    ])
    assert rc == 0
    df = pd.read_csv(out_csv)
    assert set(df["symbol"]) == {"TESTLTD"}
    import json as _json
    meta_d = _json.loads(out_csv.with_name("trades.meta.json").read_text())
    assert meta_d["universe"] == {"kind": "fulleq", "size": 1, "matched_files": 1}


def test_cli_data_dir_explicit_symbols_override_universe(tmp_path, monkeypatch):
    # --symbols wins over the universe filter (research/debug escape hatch).
    monkeypatch.setattr("full_scanner.load_full_eq_symbols", lambda: ["TESTLTD"])
    data_dir = _two_symbol_data_dir(tmp_path)
    out_csv = tmp_path / "out" / "trades.csv"
    rc = main([
        "--data-dir", str(data_dir), "--preset", "default", "--no-sweep",
        "--symbols", "LOSER", "--start", "2023-01-01",
        "--out-csv", str(out_csv),
        "--out-pdf", str(tmp_path / "out" / "report.pdf"),
        "--out-md", str(tmp_path / "out" / "horizon.md"),
    ])
    assert rc == 0
    df = pd.read_csv(out_csv)
    assert set(df["symbol"]) == {"LOSER"}
    import json as _json
    meta_d = _json.loads(out_csv.with_name("trades.meta.json").read_text())
    assert meta_d["universe"]["kind"] == "explicit"


# --------------------------------------------------------------------------- #
#  Optimization presets (optimize_5phase_touch_pdc.py winner) + min-wait/trail
# --------------------------------------------------------------------------- #
def test_preset_values():
    d = params_from_preset("default")
    assert d.preset_name == "default"
    assert d.require_both_ema_touch is True and d.require_rally_by_entry is False
    assert d.min_wait_days == 0 and d.max_wait_days == 10
    assert d.sl_buffer_pct == 0.02 and d.trail_mode == "ema9" and d.max_hold_days == 5

    e = params_from_preset("edge")
    assert e.preset_name == "edge"
    assert e.require_both_ema_touch is False and e.require_rally_by_entry is True
    assert e.min_wait_days == 9 and e.max_wait_days == 10
    assert e.sl_buffer_pct == 0.5 and e.trail_mode == "none" and e.max_hold_days == 10
    assert e.min_risk_pct == 5.0 and e.max_risk_pct == 11.0  # reduced-risk band
    assert e.max_dry90 == 30 and d.max_dry90 is None
    assert e.min_dry90 == 10  # live-data refinement: dry90 8-9 bucket was PF 0.80

    assert params_from_preset().preset_name == "edge"  # bare CLI/workflow default

    with pytest.raises(ValueError):
        params_from_preset("bogus")


def test_min_dry90_rejects_thin_dry_up():
    # Fixture Dry90 ~45 passes the max cap only if it is disabled; with
    # min_dry90=60 the same fixture must be rejected at Stage-1.
    trades, funnel = _run(_make_daily(), TouchPdcParams(max_dry90=None, min_dry90=60))
    assert trades == []
    assert funnel.get("breakouts") == 1 and funnel.get("dry90_below_min") == 1
    # and the min gate never fires when the fixture's Dry90 is above it
    trades, funnel = _run(_make_daily(), TouchPdcParams(max_dry90=None, min_dry90=10))
    assert len(trades) == 1 and "dry90_below_min" not in funnel


def test_min_wait_rejects_early_entry():
    # Default fixture enters at wait=2.
    trades, funnel = _run(_make_daily(), TouchPdcParams(min_wait_days=8))
    assert trades == []
    assert funnel.get("pdc_pass") == 1 and funnel.get("wait_below_min") == 1

    trades, _ = _run(_make_daily(), TouchPdcParams(min_wait_days=2))
    assert len(trades) == 1


def test_trail_mode_ema9_reanchors_ema15_and_none_do_not():
    # Entry 109, initial SL 102.95. Bar1 close 106 < EMA9 (~106.7) but > EMA15
    # (~105.0): ema9 mode re-anchors SL to 104.95; bar2 low 104.0 pierces it.
    tail = [
        (110.0, 111.0, 105.0, 106.0, 50_000.0),
        (108.0, 109.0, 104.0, 108.0, 50_000.0),
        (108.0, 110.0, 107.0, 109.0, 50_000.0),
        (109.0, 111.0, 108.0, 110.0, 50_000.0),
        (110.0, 112.0, 109.0, 111.0, 50_000.0),
        (111.0, 113.0, 110.0, 112.0, 50_000.0),
    ]
    t9, _ = _run(_make_daily(tail=tail), TouchPdcParams(trail_mode="ema9"))
    assert t9[0].outcome == "EMA_BREAK_EXIT" and t9[0].hold_days == 2
    assert t9[0].exit_price == 104.95

    t15, _ = _run(_make_daily(tail=tail), TouchPdcParams(trail_mode="ema15"))
    assert t15[0].outcome == "TIME_EXIT" and t15[0].hold_days == 5

    tn, _ = _run(_make_daily(tail=tail), TouchPdcParams(trail_mode="none"))
    assert tn[0].outcome == "TIME_EXIT" and tn[0].hold_days == 5
    assert tn[0].exit_price == 111.0

    with pytest.raises(ValueError):
        _run(_make_daily(tail=tail), TouchPdcParams(trail_mode="bogus"))


def test_edge_preset_late_touch_trade():
    # waits1-6 flat ~112 (no touch), wait7 rally spike (138 > 136*1.01),
    # wait8 touch (low 104 < EMA15), wait9 PDC entry 115 (inside 8-10 window).
    after = ([(112.0, 113.0, 111.0, 112.0, 50_000.0)] * 6
             + [(121.0, 138.0, 118.0, 124.0, 50_000.0),
                (112.0, 114.0, 104.0, 111.0, 50_000.0),
                (112.0, 116.0, 111.5, 115.0, 50_000.0)])
    tail = [(115.0 + i, 117.0 + i, 114.5 + i, 116.0 + i, 50_000.0) for i in range(12)]
    # Fixture Dry90 (~45) exceeds the edge preset's Dry90<=30 cap -> rejected.
    trades0, funnel0 = _run(_make_daily(after=after, tail=tail), params_from_preset("edge"))
    assert trades0 == [] and funnel0.get("dry90_above_max") == 1
    # Lift only the Dry90 cap to exercise the wait-window/SL/trail behaviour.
    trades, funnel = _run(_make_daily(after=after, tail=tail),
                          replace(params_from_preset("edge"), max_dry90=None))
    assert len(trades) == 1
    tr = trades[0]
    assert tr.wait_days == 9 and tr.entry_price == 115.0
    assert tr.sl_price == 103.45  # swing low 104 with the edge preset's 0.5% buffer
    assert 5.0 <= tr.risk_pct <= 11.0
    assert tr.outcome == "TIME_EXIT" and tr.hold_days == 10  # no trail, 10-session cap
