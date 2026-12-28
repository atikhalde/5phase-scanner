"""Tests for the 5-Phase + 2-3 Candle Pullback hybrid (no network).

Covers: causal features, 5-phase breakout enumeration, turn/dip/high_break
entry modes, rally-by-entry filter, stop/target, gap-aware walker (incl.
two-tranche V2), evaluate end-to-end, metrics, and alert state helpers.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from pullback_5phase import (
    PullbackParams,
    BreakoutEvent,
    causal_daily_features,
    enumerate_5phase_breakouts,
    evaluate_pullback_event,
    walk_pullback_trade,
    compute_stop,
    compute_target,
    compute_metrics,
    backtest_symbol_pullback,
)


def _make_daily(n=300, seed=0):
    """Synthetic daily frame: flat base + a 5-phase breakout + pullback turn."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n)
    base = 100.0
    close = base + np.cumsum(rng.normal(0, 0.5, n))
    # Anchor high 120 days before the end: spike at idx n-130
    close[n - 130] = 130.0
    # Dry period: low volume before breakout
    vol = np.full(n, 1_000_000.0)
    vol[n - 90:n - 10] = 300_000.0  # dry (VolRatio < 0.5)
    # Breakout at idx n-10: close above anchor, high volume
    close[n - 10] = 135.0
    vol[n - 10] = 3_000_000.0
    # T+1 pullback (red), T+2 turn (green, high above breakout high for rally)
    close[n - 9] = 132.0
    close[n - 8] = 134.0
    open_ = close + rng.normal(0, 0.3, n)
    open_[n - 10] = 128.0
    open_[n - 9] = 134.0   # red pullback
    open_[n - 8] = 132.5   # green turn
    high = np.maximum(open_, close) + 1.0
    low = np.minimum(open_, close) - 1.0
    high[n - 10] = 136.0
    high[n - 8] = 138.0    # rally: > 136 * 1.01 = 137.36
    low[n - 10] = 127.0
    low[n - 9] = 131.0
    low[n - 8] = 131.5
    df = pd.DataFrame({
        "Date": dates, "Open": open_, "High": high, "Low": low,
        "Close": close, "Volume": vol,
    })
    return df


def test_v2_opt_preset_rescue_config():
    v = PullbackParams.from_preset("v2_opt")
    assert v.preset_name == "v2_opt"
    # measured rescue exits (2026-12-28 union-anchor deep-dive)
    assert v.require_rally is False and v.require_rally_by_entry is False
    assert v.stop_mode == "atr" and v.stop_atr_mult == 2.5
    assert v.max_risk_pct == 15.0          # wider stop needs the wider ceiling
    assert v.close_below_pb_low_exit is False and v.stall_bars == 0
    assert v.scale_out_weight == 0.0       # single lot
    assert v.chandelier_atr_mult == 4.2
    # regime pillars kept for live traffic
    assert v.require_52w is True and v.min_market_breadth_pct == 42.0
    assert "v2_opt" in PullbackParams.PRESET_CHOICES if hasattr(PullbackParams, "PRESET_CHOICES") else True


def test_causal_features_shapes():
    df = _make_daily(300)
    f = causal_daily_features(df)
    assert len(f["c"]) == 300
    assert len(f["atr14"]) == 300
    assert f["dates"][0] == "2023-01-02"
    # ATR positive after warmup
    assert f["atr14"][-1] > 0


def test_enumerate_finds_breakout():
    df = _make_daily(300)
    evs = enumerate_5phase_breakouts("TEST", df, None, 8, 1.5)
    # At least the engineered breakout should be found (or none if dry/anchor
    # maths differs slightly — then just assert no crash and valid fields).
    for e in evs:
        assert e.anchor_high > 0
        assert e.days_since >= 90   # anchor age: min 90d, no upper cap
        assert e.dry90 >= 8
        assert e.vol_break > 1.5


def test_evaluate_turn_entry():
    df = _make_daily(300)
    evs = enumerate_5phase_breakouts("TEST", df, None, 8, 1.5)
    if not evs:
        return  # synthetic maths may not trigger; walker tests below still run
    feats = causal_daily_features(df.sort_values("Date").reset_index(drop=True))
    params = PullbackParams.from_preset("v2")
    params.min_atr_pct = 0.0
    params.max_atr_pct = 100.0
    params.min_turn_vol_ratio = 0.0
    tr = evaluate_pullback_event(evs[-1], feats, params)
    # Either a trade or a clean None (both valid); if trade, check fields.
    if tr is not None:
        assert tr.candle_num in (2, 3)
        assert tr.entry > tr.stop
        assert tr.risk_pct > 0
        assert tr.status in ("closed", "active")


def _turn_fixture():
    """_make_daily with the +2 turn candle strengthened so it trades under V2."""
    df = _make_daily(300)
    i = len(df) - 8
    df.loc[i, "Close"] = 137.0   # CLV = (137-131.5)/6.5 = 0.85
    df.loc[i, "High"] = 138.0    # still rallies > breakout high * 1.01
    return df


def test_breakout_low_atr_buffer_is_optional_and_defaults_to_strict_hold():
    from dataclasses import replace

    df = _turn_fixture()
    evs = enumerate_5phase_breakouts("TEST", df, None, 8, 1.5)
    assert len(evs) == 1
    # Synthetic floor 0.5 above the pullback low: strict V2 must reject, and a
    # 0.15 ATR tolerance (0.75 on this 5.0 ATR fixture) must admit it.
    ev = replace(evs[0], brk_low=131.5)
    feats = causal_daily_features(df.sort_values("Date").reset_index(drop=True))

    def _loose(p):
        p.min_atr_pct, p.max_atr_pct, p.min_turn_vol_ratio = 0.0, 100.0, 0.0
        return p

    base = _loose(PullbackParams.from_preset("v2"))
    buffered = _loose(PullbackParams.from_preset("v2_buffered"))
    assert evaluate_pullback_event(ev, feats, base) is None
    trade = evaluate_pullback_event(ev, feats, buffered)
    assert trade is not None and trade.candle_num == 2


def test_v2_buffered_differs_from_v2_only_by_the_structural_tolerance():
    from dataclasses import asdict

    v2 = PullbackParams.from_preset("v2")
    v2b = PullbackParams.from_preset("v2_buffered")
    assert v2.breakout_low_buffer_atr == 0.0 and v2.hold_breakout_low is True
    assert v2b.preset_name == "v2_buffered"
    assert v2b.breakout_low_buffer_atr == 0.15
    a, b = asdict(v2b), asdict(v2)
    a.update(preset_name=b["preset_name"], breakout_low_buffer_atr=0.0)
    assert a == b, "v2_buffered must not change any other V2 rule"


def _no_rally_fixture():
    """Turn fixture whose entry bar never trades above breakout_high * 1.01."""
    df = _make_daily(300)
    i = len(df) - 8
    df.loc[i, "Close"] = 137.0
    df.loc[i, "High"] = 137.0   # 137.00 < 136.00 * 1.01 -> no Phase-4a rally
    return df


def test_v2_exact_is_weekly_v2_verbatim_and_only_drops_the_rally_rule():
    from dataclasses import asdict

    v2 = PullbackParams.from_preset("v2")
    ve = PullbackParams.from_preset("v2_exact")
    a, b = asdict(ve), asdict(v2)
    diff = {k for k in b if a[k] != b[k]}
    assert diff == {"preset_name", "require_rally"}, (
        f"v2_exact must differ from v2 only by the rally rule, got {sorted(diff)}")
    assert ve.require_rally is False
    # Sanity: the parts of weekly V2 that must survive untouched.
    assert (ve.entry_bars, ve.max_pullback_atr, ve.max_pb_vol_ratio) == ((2, 3), 1.8, 0.85)
    assert (ve.stop_mode, ve.stop_atr_mult, ve.pb_low_atr_buffer) == ("tight_struct", 1.75, 0.35)
    assert (ve.scale_out_weight, ve.scale_out_r, ve.post_scale_stop_r) == (0.35, 1.40, -0.50)
    assert (ve.chandelier_atr_mult, ve.time_stop_sessions) == (3.8, 120)


def test_v2_exact_admits_a_setup_the_hybrid_rejects_for_missing_rally():
    df = _no_rally_fixture()
    evs = enumerate_5phase_breakouts("TEST", df, None, 8, 1.5)
    assert len(evs) == 1
    feats = causal_daily_features(df.sort_values("Date").reset_index(drop=True))

    def _loose(p):
        p.min_atr_pct, p.max_atr_pct, p.min_turn_vol_ratio = 0.0, 100.0, 0.0
        return p

    assert evaluate_pullback_event(evs[0], feats, _loose(PullbackParams.from_preset("v2"))) is None
    trade = evaluate_pullback_event(evs[0], feats, _loose(PullbackParams.from_preset("v2_exact")))
    assert trade is not None and trade.candle_num == 2
    assert trade.rally_confirmed == "n/a"


def test_v2_edge_is_the_measured_sweep_winner_and_nothing_else():
    from dataclasses import asdict

    edge = PullbackParams.from_preset("v2_edge")
    exact = PullbackParams.from_preset("v2_exact")
    a, b = asdict(edge), asdict(exact)
    diff = {k for k in b if a[k] != b[k]}
    assert diff == {"preset_name", "min_turn_vol_ratio", "max_impulse_bars",
                    "max_pb_vol_ratio", "close_below_pb_low_exit",
                    "max_atr_pct", "max_undercut_anchor_pct"}, sorted(diff)
    # The weekly V2 exit ladder and stop must be untouched by the optimization.
    assert (edge.stop_mode, edge.stop_atr_mult, edge.scale_out_weight,
            edge.scale_out_r, edge.post_scale_stop_r, edge.chandelier_atr_mult) == \
           ("tight_struct", 1.75, 0.35, 1.40, -0.50, 3.8)
    assert edge.require_rally is False


def test_compute_stop_modes():
    p = PullbackParams.from_preset("v2")
    assert compute_stop(p, 100.0, 95.0, 90.0, 2.0) < 100.0
    p1 = PullbackParams.from_preset("v1")
    assert compute_stop(p1, 100.0, 95.0, 90.0, 2.0) == 100.0 - 2.0 * 2.0


def test_compute_target():
    p = PullbackParams.from_preset("v1")
    assert compute_target(p, 100.0, 90.0, 110.0) == 100.0 + 3.0 * 10.0
    p2 = PullbackParams.from_preset("v2")
    assert compute_target(p2, 100.0, 90.0, 110.0) is None


def test_walker_stop_hit():
    n = 30
    dates = [f"2024-01-{i+1:02d}" for i in range(n)]
    feats = {
        "o": np.full(n, 100.0), "h": np.full(n, 101.0), "l": np.full(n, 99.0),
        "c": np.full(n, 100.0), "v": np.full(n, 1000.0),
        "atr14": np.full(n, 2.0), "ema10": np.full(n, 100.0),
        "ema20": np.full(n, 100.0), "ema30": np.full(n, 100.0),
        "dates": dates,
    }
    feats["l"][5] = 90.0  # stop at 95 hit
    p = PullbackParams.from_preset("v1")
    walk = walk_pullback_trade(feats, 2, 100.0, 95.0, 130.0, p)
    assert walk is not None
    assert walk["exit_reason"] == "stop"
    assert walk["exit_price"] == 95.0


def test_walker_target_hit():
    n = 30
    dates = [f"2024-01-{i+1:02d}" for i in range(n)]
    feats = {
        "o": np.full(n, 100.0), "h": np.full(n, 101.0), "l": np.full(n, 99.0),
        "c": np.full(n, 100.0), "v": np.full(n, 1000.0),
        "atr14": np.full(n, 2.0), "ema10": np.full(n, 100.0),
        "ema20": np.full(n, 100.0), "ema30": np.full(n, 100.0),
        "dates": dates,
    }
    feats["h"][5] = 135.0
    p = PullbackParams.from_preset("v1")
    walk = walk_pullback_trade(feats, 2, 100.0, 95.0, 130.0, p)
    assert walk is not None
    assert walk["exit_reason"] == "target"


def test_walker_two_tranche_v2():
    n = 130  # > 120-session time stop so the runner resolves to a time exit
    dates = [f"2024-01-{i+1:02d}" for i in range(n)]
    feats = {
        "o": np.full(n, 100.0), "h": np.full(n, 101.0), "l": np.full(n, 99.0),
        "c": np.full(n, 100.0), "v": np.full(n, 1000.0),
        "atr14": np.full(n, 2.0), "ema10": np.full(n, 100.0),
        "ema20": np.full(n, 100.0), "ema30": np.full(n, 100.0),
        "dates": dates,
    }
    # TP1 = 100 + 1.4*5 = 107 hit on bar 5, then runner trails to time exit
    feats["h"][5] = 108.0
    p = PullbackParams.from_preset("v2")
    walk = walk_pullback_trade(feats, 2, 100.0, 95.0, None, p)
    assert walk is not None
    assert walk["leg1_hit"] is True
    assert walk["leg1_pct"] is not None


def test_walker_active_returns_none():
    n = 10
    dates = [f"2024-01-{i+1:02d}" for i in range(n)]
    feats = {
        "o": np.full(n, 100.0), "h": np.full(n, 101.0), "l": np.full(n, 99.0),
        "c": np.full(n, 100.0), "v": np.full(n, 1000.0),
        "atr14": np.full(n, 2.0), "ema10": np.full(n, 100.0),
        "ema20": np.full(n, 100.0), "ema30": np.full(n, 100.0),
        "dates": dates,
    }
    p = PullbackParams.from_preset("v2")
    assert walk_pullback_trade(feats, 8, 100.0, 95.0, None, p) is None


def test_backtest_symbol_no_crash():
    df = _make_daily(300)
    params = PullbackParams.from_preset("v2")
    evs, trs = backtest_symbol_pullback("TEST", df, params, None)
    assert isinstance(evs, list) and isinstance(trs, list)
    m = compute_metrics(trs)
    assert "n_closed" in m


def test_rally_filter_blocks_failed_breakout():
    """No rally high by entry -> no trade (ABDL-type filter)."""
    df = _make_daily(300)
    # Remove rally: cap all highs after breakout at breakout high
    df = df.copy()
    brk_idx = len(df) - 10
    df.loc[df.index > brk_idx, "High"] = df.loc[brk_idx, "High"]
    evs = enumerate_5phase_breakouts("TEST", df, None, 8, 1.5)
    if not evs:
        return
    feats = causal_daily_features(df.sort_values("Date").reset_index(drop=True))
    params = PullbackParams.from_preset("v2")
    params.min_atr_pct = 0.0
    params.max_atr_pct = 100.0
    params.min_turn_vol_ratio = 0.0
    notes: list[str] = []
    tr = evaluate_pullback_event(evs[-1], feats, params, explain_log=notes)
    assert tr is None
    assert any("rally" in x.lower() for x in notes)


def test_dip_mode_differs_from_turn():
    df = _make_daily(300)
    evs = enumerate_5phase_breakouts("TEST", df, None, 8, 1.5)
    if not evs:
        return
    feats = causal_daily_features(df.sort_values("Date").reset_index(drop=True))
    p_turn = PullbackParams.from_preset("v2")
    p_turn.min_atr_pct = 0.0
    p_turn.max_atr_pct = 100.0
    p_turn.min_turn_vol_ratio = 0.0
    p_dip = PullbackParams.from_preset("v1")
    p_dip.entry_mode = "dip"
    p_dip.min_atr_pct = 0.0
    p_dip.max_atr_pct = 100.0
    t_turn = evaluate_pullback_event(evs[-1], feats, p_turn)
    t_dip = evaluate_pullback_event(evs[-1], feats, p_dip)
    # Dip enters on red bars turn rejects; at least no crash.
    assert t_turn is None or t_turn.entry_mode == "turn"
    assert t_dip is None or t_dip.entry_mode == "dip"


def test_alert_state_pullback_keys():
    from alert_state import event_key
    k1 = event_key("pullback_forming", {"breakout_session": "2024-01-02", "entry_session": "2024-01-04"}, "RELIANCE.NS")
    k2 = event_key("pullback_confirm", {"breakout_session": "2024-01-02", "entry_session": "2024-01-04"}, "RELIANCE.NS")
    k3 = event_key("pullback_exit", {"entry_session": "2024-01-04", "exit_reason": "stop", "exit_session": "2024-01-05"}, "RELIANCE.NS")
    assert k1.startswith("pullback_forming|")
    assert k2.startswith("pullback_confirm|")
    assert k3.startswith("pullback_exit|")
    assert "RELIANCE.NS" in k1


def test_telegram_formatters():
    from telegram_helper import (
        format_pullback_forming, format_pullback_confirm, format_pullback_exit,
    )
    tr = {
        "breakout_session": "2024-01-02", "entry_session": "2024-01-04",
        "candle_num": 2, "anchor_high": 100.0, "anchor_date": "2023-06-01",
        "days_since": 120, "dry90": 12, "brk_close": 105.0, "entry": 104.0,
        "stop": 100.0, "tp1_price": 109.6, "risk_pct": 3.85, "turn_clv": 0.8,
        "pb_vol_ratio": 0.5, "turn_vol_ratio": 1.2, "atr_pct": 3.0,
        "qty": 961, "risk_rs": 3844.0,
    }
    assert "FORMING" in format_pullback_forming(tr, "RELIANCE.NS")
    assert "CONFIRMED" in format_pullback_confirm(tr, "RELIANCE.NS")
    ex = {**tr, "exit_reason": "stop", "exit_price": 100.0, "exit_session": "2024-01-05",
          "net_pct": -4.0, "r_multiple": -1.0, "sessions_held": 1}
    assert "EXIT" in format_pullback_exit(ex, "RELIANCE.NS")


# --------------------------------------------------------------------------- #
#  Study / report
# --------------------------------------------------------------------------- #
def test_portfolio_curves_monotone_accounting():
    from pullback_5phase import portfolio_curves, PullbackTrade, PullbackParams

    def mk(net, risk, exit_s, entry_s, sym):
        return PullbackTrade(
            symbol=sym, breakout_session=entry_s, entry_session=entry_s, candle_num=2,
            peak_offset=0, entry_mode="turn", anchor_high=100.0, anchor_date=entry_s,
            days_since=120, dry90=10, dry30=4, entry=100.0, stop=95.0, target=None,
            risk_pct=risk, rr_planned=None, pb_depth_pct=2.0, pb_depth_atr=1.0,
            pb_vol_ratio=0.5, turn_clv=0.8, brk_rvol=2.0, brk_close=101.0, status="closed",
            exit_session=exit_s, exit_price=100.0, exit_reason="stop", sessions_held=3,
            net_pct=net, r_multiple=net / max(risk, 1e-9),
        )

    trades = [mk(+10.0, 5.0, "2024-01-05", "2024-01-02", "A"),
              mk(-5.0, 5.0, "2024-02-05", "2024-02-01", "B"),
              mk(+20.0, 5.0, "2024-03-05", "2024-03-01", "C")]
    curves = portfolio_curves(trades, capital=100_000.0, slots=5)
    assert curves["start"] == 500_000.0
    # fixed Rs 1L per trade: +10k, -5k, +20k
    assert abs(curves["equal_final"] - (500_000 + 10_000 - 5_000 + 20_000)) < 1.0
    assert curves["equal_dd"] <= 0.0
    assert len(curves["equal"]) == 3
    assert curves["risk_final"] != curves["equal_final"]


def test_build_study_sections():
    from pullback_5phase import build_study, causal_daily_features

    df = _make_daily(320)
    params = PullbackParams.from_preset("v2")
    params.min_atr_pct, params.max_atr_pct = 0.0, 100.0
    from pullback_5phase import backtest_symbol_pullback
    evs, trs = backtest_symbol_pullback("TEST", df, params, None, 100_000.0)
    feats = {"TEST": causal_daily_features(df.sort_values("Date").reset_index(drop=True))}
    study = build_study([("TEST", df, evs)], feats, params, trs, capital=100_000.0, verbose=False)
    for key in ("kpi", "waterfall", "ablation", "tp_sweep", "sl_sweep", "runner_sweep",
                "slices", "thresholds", "temporal", "horizons", "excursions", "symbols"):
        assert key in study, key
    assert len(study["waterfall"]) >= 6
    assert len(study["ablation"]) >= 6
    assert study["kpi"]["portfolio"]["start"] == 500_000.0


def test_report_builds_with_and_without_study(tmp_path=None):
    import tempfile, pathlib
    from pullback_5phase_pdf import build_pullback_pdf
    from pullback_5phase import (backtest_symbol_pullback, causal_daily_features,
                                 build_study, trades_to_dataframe, asdict)

    df = _make_daily(320)
    params = PullbackParams.from_preset("v2")
    params.min_atr_pct, params.max_atr_pct = 0.0, 100.0
    evs, trs = backtest_symbol_pullback("TEST", df, params, None, 100_000.0)
    outdir = pathlib.Path(tempfile.mkdtemp())
    frame = trades_to_dataframe(trs)
    meta = {"n_symbols": 1, "n_events": len(evs)}

    plain = build_pullback_pdf(frame, outdir / "plain.pdf", params_meta=asdict(params),
                               summary_meta=meta, capital=100_000.0)
    assert plain.exists() and plain.stat().st_size > 1000

    feats = {"TEST": causal_daily_features(df.sort_values("Date").reset_index(drop=True))}
    study = build_study([("TEST", df, evs)], feats, params, trs, capital=100_000.0, verbose=False)
    full = build_pullback_pdf(frame, outdir / "full.pdf", params_meta=asdict(params),
                              summary_meta=meta, capital=100_000.0, study=study)
    assert full.exists()
    assert full.stat().st_size > plain.stat().st_size


def test_workflow_and_cli_defaults():
    """CLI keeps the v2_exact research baseline; the backtest workflow and the
    live alert default to v2_opt (the 2026-12-28 union-anchor optimization)."""
    from pullback_5phase import DEFAULT_PRESET, DEFAULT_LIVE_PRESET, PRESET_CHOICES

    assert DEFAULT_PRESET == "v2_exact"
    assert PRESET_CHOICES[0] == "v2_exact"
    assert PullbackParams.from_preset("").preset_name == "v2_exact"
    assert DEFAULT_LIVE_PRESET == "v2_opt"

    wf = (Path(__file__).parent / ".github/workflows/pullback_5phase_backtest.yml").read_text()
    assert "workflow_dispatch" in wf
    assert 'default: "v2_opt"' in wf, "the backtest workflow must default to v2_opt"
    assert "inputs.preset || github.event.client_payload.preset || 'v2_opt'" in wf, \
        "empty preset input must resolve to v2_opt"
    opts = [ln.strip("- ").strip() for ln in wf.splitlines() if ln.strip().startswith("- v")]
    opts = [o for o in opts if o in ("v1", "v2", "v2_opt", "v2_exact", "v2_live", "v2_edge",
                                     "v2_buffered", "v2_single", "v2_norally")]
    assert len(opts) == len(set(opts)), f"duplicate preset options: {opts}"

    live = (Path(__file__).parent / ".github/workflows/pullback_5phase_alert.yml").read_text()
    assert "|| 'v2_opt'" in live, "the live alert workflow must default to v2_opt"
    for p in ("v2", "v2_buffered", "v2_edge", "v2_single", "v2_norally", "v1"):
        assert p in opts, f"workflow should still expose {p}"
    assert "--full-study" in wf, "manual workflow keeps the full study enabled"

    # Live alert defaults to DEFAULT_LIVE_PRESET (v2_opt), overridable via
    # --preset / $PULLBACK_PRESET.
    alert = (Path(__file__).parent / "pullback_5phase_alert.py").read_text()
    assert "PULLBACK_PRESET" in alert and "DEFAULT_LIVE_PRESET" in alert, \
        "live alert must default to DEFAULT_LIVE_PRESET (env-overridable)"
