#!/usr/bin/env python3
"""
5-Phase Breakout + 2-3 Candle Pullback Turn Backtest (Hybrid).

Stage-1 anchor is THIS repo's 5-phase breakout (scanner.py), NOT weekly's 26W:
  Phase1: Anchor = max High in [i-180:i-90], DaysSince 90-180, not broken by
          CLOSE in last 90 days
  Phase2: Dry90 >= 8 (Dry = VolRatio < 0.5, VolRatio = Volume / VolMA20)
  Phase3: Close > Anchor + VolRatio > 1.5 + Close > EMA50
  Phase4a (rally, hybrid addition): rally_high in [i+1 .. entry_bar] must
          exceed breakout_high * 1.01 by the ENTRY bar (zero hindsight).
          Full 7-day window is used only when require_rally_by_entry=False
          (research mode, disclosed look-ahead).

Stage-2 pullback is ported from atikhalde/weekly pullback_backtest.py (V2):
  After the Phase-3 breakout bar (T+0, peak), 1-2 dry pullback candles,
  then a green TURN candle strictly on candle +2 or +3:
    - prior bar(s) all pullback candles (Close < Open or Close < prev Close)
    - pullback low holds breakout-bar low, undercut <= 4% below ANCHOR level
    - depth (peak_high - min_pb_low) / ATR14 <= 1.8
    - avg pullback volume <= 0.85 x breakout volume
    - turn: Close > Open, CLV >= 0.60, chase <= +3% above peak high,
      turn volume >= 0.85 x avg pullback volume
    - ATR% (ATR14 / Entry) in [2.3%, 5.5%]
  Exits (V2 asymmetric, gap-aware walker, 0.22% round-trip cost):
    - Stop: TightStruct = max(Entry - 1.75*ATR, PB_Low - 0.35*ATR),
      floored at 0.90*ATR, max risk 6.5%
    - 35% scale-out at +1.40R, runner stop to -0.50R
    - 65% runner: uncapped Chandelier (Highest_High - 3.8*ATR) after +2.0R,
      120-session cap, plus Close < PB_Low (pre +1.25R) and 12d stall exits

Point-in-time discipline: ATR/EMA/VolMA are causal; exits walk bars strictly
after entry; gaps fill at open; same-bar stop+target resolves as stop.

Usage:
    python pullback_5phase.py --data-dir /tmp/eod2_data/daily --preset v2
    python pullback_5phase.py --symbols RELIANCE,TCS --preset v2 --explain RELIANCE
    python pullback_5phase.py --data-dir /tmp/eod2_data/daily --compare-matrix
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import statistics
import sys
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scanner import prepare_df, _is_phase3_breakout_bar

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("pullback_5phase")

HORIZONS = (1, 3, 5, 10, 20)
PRESET_CHOICES = ("v2", "v2_single", "v2_norally", "v1")
DEFAULT_CAPITAL = 100000.0


# --------------------------------------------------------------------------- #
#  Parameters & Data Structures
# --------------------------------------------------------------------------- #
@dataclass
class PullbackParams:
    """Configurable rules for the 5-phase + 2-3 candle pullback engine."""
    preset_name: str = "custom"
    entry_mode: str = "turn"                # "turn" | "dip" | "high_break"
    entry_bars: tuple[int, ...] = (2, 3)    # candle offsets after breakout bar
    max_impulse_bars: int = 0               # green-extension bars (V2: 0)

    # 5-phase breakout (Stage-1)
    dry_thresh: int = 8
    vol_break: float = 1.5
    rally_mult: float = 1.01                # rally_high > breakout_high * mult
    rally_window_bars: int = 7              # Phase4a full window
    require_rally_by_entry: bool = True     # True: rally by entry bar (live-honest)
                                            # False: rally within full 7d (research)

    # Pullback geometry & volume contraction
    hold_breakout_low: bool = True
    max_pullback_atr: float = 1.8
    max_undercut_anchor_pct: float = 4.0    # vs ANCHOR level (5-phase analogue of 26W)
    max_pb_vol_ratio: float = 0.85

    # Turn candle quality
    require_green_turn: bool = True
    min_turn_clv: float = 0.60
    max_turn_clv: float = 1.00
    require_reclaim_prev_close: bool = False
    max_chase_above_peak_pct: float = 3.0
    min_turn_vol_ratio: float = 0.85

    # Volatility filter (Goldilocks, from weekly V2; no 52W/breadth in hybrid)
    min_atr_pct: float = 2.3
    max_atr_pct: float = 5.5

    # Stop-loss
    stop_mode: str = "tight_struct"         # "atr" | "tight_struct" | "pb_low_atr" | "brk_low" | "pb_low"
    stop_atr_mult: float = 1.75
    pb_low_atr_buffer: float = 0.35
    min_stop_atr_mult: float = 0.90
    max_risk_pct: float = 6.5
    close_below_pb_low_exit: bool = True
    stall_bars: int = 12
    stall_min_r: float = 0.80

    # Take-profit / runner
    target_mode: str = "chandelier"         # "rr" | "chandelier" | "trail_ema30" | "swing_high" | "pct" | "none"
    target_rr: float = 3.5
    target_pct: float = 10.0
    chandelier_atr_mult: float = 3.8
    trail_activate_r: float = 2.0
    scale_out_weight: float = 0.35
    scale_out_r: float = 1.40
    post_scale_stop_r: float = -0.50
    breakeven_at_r: float = 0.0
    time_stop_sessions: int = 120
    round_trip_cost_pct: float = 0.22

    @classmethod
    def from_preset(cls, preset: str) -> "PullbackParams":
        p = str(preset or "v2").strip().lower()
        if p == "v1":
            return cls(
                preset_name="v1",
                entry_mode="turn",
                entry_bars=(2, 3),
                max_impulse_bars=0,
                require_rally_by_entry=True,
                hold_breakout_low=True,
                max_pullback_atr=1.6,
                max_undercut_anchor_pct=4.0,
                max_pb_vol_ratio=0.80,
                min_turn_clv=0.60,
                min_turn_vol_ratio=0.0,
                min_atr_pct=0.0,
                max_atr_pct=100.0,
                stop_mode="atr",
                stop_atr_mult=2.0,
                max_risk_pct=15.0,
                close_below_pb_low_exit=False,
                stall_bars=0,
                target_mode="rr",
                target_rr=3.0,
                scale_out_weight=0.0,
                time_stop_sessions=90,
            )
        if p in ("v2", "v2_single", "v2_norally"):
            base = cls(
                preset_name=p,
                entry_mode="turn",
                entry_bars=(2, 3),
                max_impulse_bars=0,
                require_rally_by_entry=(p != "v2_norally"),
                hold_breakout_low=True,
                max_pullback_atr=1.8,
                max_undercut_anchor_pct=4.0,
                max_pb_vol_ratio=0.85,
                require_green_turn=True,
                min_turn_clv=0.60,
                max_turn_clv=1.00,
                max_chase_above_peak_pct=3.0,
                min_turn_vol_ratio=0.85,
                min_atr_pct=2.3,
                max_atr_pct=5.5,
                stop_mode="tight_struct",
                stop_atr_mult=1.75,
                pb_low_atr_buffer=0.35,
                min_stop_atr_mult=0.90,
                max_risk_pct=6.5,
                close_below_pb_low_exit=True,
                stall_bars=12,
                stall_min_r=0.80,
                target_mode="chandelier",
                target_rr=3.5,
                chandelier_atr_mult=3.8,
                trail_activate_r=2.0,
                scale_out_weight=0.35,
                scale_out_r=1.40,
                post_scale_stop_r=-0.50,
                time_stop_sessions=120,
                round_trip_cost_pct=0.22,
            )
            if p == "v2_single":
                base.scale_out_weight = 0.0
                base.chandelier_atr_mult = 3.6
            return base
        raise ValueError(f"Unknown preset: {preset!r} (expected one of {PRESET_CHOICES})")


@dataclass
class BreakoutEvent:
    symbol: str
    idx: int
    session: str
    anchor_high: float
    anchor_date: str
    days_since: int
    dry90: int
    dry30: int
    brk_open: float
    brk_high: float
    brk_low: float
    brk_close: float
    brk_volume: float
    vol_break: float          # VolRatio on breakout bar (= RVOL)
    atr14: float
    vol_sma20: float


@dataclass
class PullbackTrade:
    symbol: str
    breakout_session: str
    entry_session: str
    candle_num: int
    peak_offset: int
    entry_mode: str
    anchor_high: float
    anchor_date: str
    days_since: int
    dry90: int
    dry30: int
    entry: float
    stop: float
    target: float | None
    risk_pct: float
    rr_planned: float | None
    pb_depth_pct: float
    pb_depth_atr: float
    pb_vol_ratio: float
    turn_clv: float
    brk_rvol: float
    brk_close: float
    status: str
    exit_session: str | None = None
    exit_price: float | None = None
    exit_reason: str | None = None
    sessions_held: int = 0
    gross_pct: float | None = None
    net_pct: float | None = None
    r_multiple: float | None = None
    mfe_pct: float = 0.0
    mae_pct: float = 0.0
    tp_pct: float | None = None
    vs_anchor_low_pct: float = 0.0
    brk_day_ret: float = 0.0
    brk_close_pos: float = 0.0
    brk_ext_pct: float = 0.0
    turn_day_ret: float = 0.0
    turn_vol_ratio: float = 0.0
    atr14: float = 0.0
    atr_pct: float = 0.0
    capital: float = DEFAULT_CAPITAL
    qty: int = 0
    invested: float = 0.0
    gross_pnl: float | None = None
    net_pnl: float | None = None
    mfe_r: float = 0.0
    mae_r: float = 0.0
    sl_touched: str = "no"
    tp_touched: str = "no"
    leg1_hit: str = "no"
    leg1_pct: float | None = None
    runner_pct: float | None = None
    rally_confirmed: str = "yes"
    rally_high: float | None = None
    fwd: dict[int, float] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
#  Causal Series Helpers
# --------------------------------------------------------------------------- #
def _norm_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Accept 5-phase (Date/Open/...) or weekly (datetime/open/...) frames."""
    d = df.copy()
    lower = {c.lower(): c for c in d.columns}
    mapping = {}
    for want, variants in [
        ("Date", ["date", "datetime", "timestamp"]),
        ("Open", ["open"]),
        ("High", ["high"]),
        ("Low", ["low"]),
        ("Close", ["close"]),
        ("Volume", ["volume", "vol"]),
    ]:
        if want in d.columns:
            continue
        for v in variants:
            if v in lower:
                mapping[lower[v]] = want
                break
    if mapping:
        d = d.rename(columns=mapping)
    return d


def causal_daily_features(daily: pd.DataFrame) -> dict[str, Any]:
    """Strictly causal arrays from a 5-phase-style daily frame."""
    d = _norm_cols(daily)
    o = d["Open"].to_numpy(dtype=float)
    h = d["High"].to_numpy(dtype=float)
    l = d["Low"].to_numpy(dtype=float)
    c = d["Close"].to_numpy(dtype=float)
    v = d["Volume"].to_numpy(dtype=float)
    n = len(c)
    tr = np.empty(n, dtype=float)
    if n:
        tr[0] = h[0] - l[0]
        if n > 1:
            tr[1:] = np.maximum(
                h[1:] - l[1:],
                np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])),
            )
    atr14 = pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy(dtype=float)
    vol20 = pd.Series(v).rolling(20, min_periods=5).mean().shift(1).to_numpy(dtype=float)
    c_ser = pd.Series(c)
    ema10 = c_ser.ewm(span=10, adjust=False).mean().to_numpy(dtype=float)
    ema20 = c_ser.ewm(span=20, adjust=False).mean().to_numpy(dtype=float)
    ema30 = c_ser.ewm(span=30, adjust=False).mean().to_numpy(dtype=float)
    ema50 = c_ser.ewm(span=50, adjust=False).mean().to_numpy(dtype=float)
    dates = [pd.Timestamp(ts).strftime("%Y-%m-%d") for ts in d["Date"]]
    return {
        "o": o, "h": h, "l": l, "c": c, "v": v,
        "atr14": atr14, "vol20": vol20,
        "ema10": ema10, "ema20": ema20, "ema30": ema30, "ema50": ema50,
        "dates": dates,
    }


# --------------------------------------------------------------------------- #
#  Stage 1: Enumerate 5-phase Phase1+2+3 Breakouts
# --------------------------------------------------------------------------- #
def enumerate_5phase_breakouts(
    symbol: str,
    daily: pd.DataFrame,
    start_date: date | None = None,
    dry_thresh: int = 8,
    vol_break: float = 1.5,
) -> list[BreakoutEvent]:
    """
    Phase1+2+3 enumeration reusing scanner.prepare_df + _is_phase3_breakout_bar
    (exact parity with the live scanner). Exact prefilter: breakout requires
    Close > anchor > last-90 Close max, so Close <= last-90 Close max can
    never break out.
    """
    if daily is None or daily.empty:
        return []
    d = _norm_cols(daily).copy()
    d["Date"] = pd.to_datetime(d["Date"])
    d = d.sort_values("Date").reset_index(drop=True)
    if len(d) < 200:
        return []
    feats = causal_daily_features(d)
    prep = prepare_df(d)
    n = len(prep)
    close = prep["Close"].to_numpy(dtype=float)
    # Rolling max of Close over prior 90 bars (exact prefilter).
    last90_max = pd.Series(close).rolling(90, min_periods=90).max().shift(1).to_numpy(dtype=float)
    start_ts = pd.Timestamp(start_date) if start_date is not None else None
    events: list[BreakoutEvent] = []
    for i in range(180, n):
        if start_ts is not None and pd.Timestamp(feats["dates"][i]) < start_ts:
            continue
        if not np.isnan(last90_max[i]) and close[i] <= last90_max[i]:
            continue
        bo = _is_phase3_breakout_bar(prep, i, dry_thresh=dry_thresh, vol_break=vol_break)
        if bo is None:
            continue
        v20 = feats["vol20"][i]
        events.append(BreakoutEvent(
            symbol=symbol,
            idx=i,
            session=feats["dates"][i],
            anchor_high=float(bo["anchor_high"]),
            anchor_date=pd.Timestamp(bo["anchor_date"]).strftime("%Y-%m-%d"),
            days_since=int(bo["days_since"]),
            dry90=int(bo["dry90"]),
            dry30=int(bo["dry30"]),
            brk_open=float(feats["o"][i]),
            brk_high=float(feats["h"][i]),
            brk_low=float(feats["l"][i]),
            brk_close=float(feats["c"][i]),
            brk_volume=float(feats["v"][i]),
            vol_break=float(bo["vol_break"]),
            atr14=float(feats["atr14"][i]),
            vol_sma20=float(v20) if not np.isnan(v20) else float(feats["v"][i]),
        ))
    return events


# --------------------------------------------------------------------------- #
#  Stage 2: Stop/Target + Gap-Aware Walker (ported from weekly, verbatim logic)
# --------------------------------------------------------------------------- #
def compute_stop(
    params: PullbackParams,
    entry_px: float,
    min_pb_low: float,
    brk_low: float,
    atr_ref: float,
) -> float:
    mode = params.stop_mode
    if mode == "atr":
        return entry_px - params.stop_atr_mult * atr_ref
    if mode == "tight_struct":
        s_atr = entry_px - params.stop_atr_mult * atr_ref
        s_pb = min_pb_low - params.pb_low_atr_buffer * atr_ref
        sl = max(s_atr, s_pb)
        floor_sl = entry_px - params.min_stop_atr_mult * atr_ref
        return min(sl, floor_sl)
    if mode == "pb_low_atr":
        return min_pb_low - params.pb_low_atr_buffer * atr_ref
    if mode == "brk_low":
        return brk_low
    if mode == "pb_low":
        return min_pb_low * 0.995
    raise ValueError(f"Unknown stop_mode: {mode}")


def compute_target(
    params: PullbackParams,
    entry_px: float,
    stop_px: float,
    swing_high: float,
) -> float | None:
    mode = params.target_mode
    risk = entry_px - stop_px
    if mode == "rr":
        return entry_px + params.target_rr * risk
    if mode == "swing_high":
        return swing_high if swing_high > entry_px else (entry_px + params.target_rr * risk)
    if mode == "pct":
        return entry_px * (1.0 + params.target_pct / 100.0)
    if mode in ("chandelier", "trail_ema30", "trail_ema10", "none"):
        return None
    raise ValueError(f"Unknown target_mode: {mode}")


def walk_pullback_trade(
    feats: dict[str, Any],
    entry_idx: int,
    entry_px: float,
    stop_px: float,
    target_px: float | None,
    params: PullbackParams,
    min_pb_low: float | None = None,
) -> dict[str, Any] | None:
    """Walk bars strictly AFTER entry_idx. Returns None if still active."""
    o, h, l, c = feats["o"], feats["h"], feats["l"], feats["c"]
    atr14 = feats["atr14"]
    ema10 = feats["ema10"]
    ema20 = feats.get("ema20", ema10)
    ema30 = feats.get("ema30", ema10)
    dates = feats["dates"]
    n = len(c)
    if entry_idx + 1 >= n:
        return None

    mfe = 0.0
    mae = 0.0
    highest_h = float(entry_px)
    cur_stop = float(stop_px)
    r_dist = max(float(entry_px - stop_px), 1e-9)
    max_i = min(n, entry_idx + 1 + params.time_stop_sessions)

    w1 = float(params.scale_out_weight) if 0.0 < float(params.scale_out_weight) < 1.0 else 0.0
    tp1_px = entry_px + float(params.scale_out_r) * r_dist
    leg1_done = (w1 <= 0.0)
    leg1_px: float | None = None

    def _finish(exit_i: int, step_n: int, leg2_px: float, reason: str) -> dict[str, Any]:
        if w1 > 0.0 and leg1_px is not None:
            l1_ret = (leg1_px / entry_px - 1.0) * 100.0
            l2_ret = (leg2_px / entry_px - 1.0) * 100.0
            gross_ret = w1 * l1_ret + (1.0 - w1) * l2_ret
            eff_px = entry_px * (1.0 + gross_ret / 100.0)
            return {
                "exit_idx": exit_i, "exit_session": dates[exit_i],
                "exit_price": eff_px, "runner_exit_price": leg2_px,
                "exit_reason": reason, "sessions_held": step_n,
                "mfe": mfe, "mae": mae, "gross_pct": gross_ret,
                "net_pct": gross_ret - params.round_trip_cost_pct,
                "leg1_hit": True, "leg1_pct": l1_ret, "runner_pct": l2_ret,
            }
        gross_ret = (leg2_px / entry_px - 1.0) * 100.0
        return {
            "exit_idx": exit_i, "exit_session": dates[exit_i],
            "exit_price": leg2_px, "runner_exit_price": leg2_px,
            "exit_reason": reason, "sessions_held": step_n,
            "mfe": mfe, "mae": mae, "gross_pct": gross_ret,
            "net_pct": gross_ret - params.round_trip_cost_pct,
            "leg1_hit": False, "leg1_pct": None, "runner_pct": gross_ret,
        }

    for step, i in enumerate(range(entry_idx + 1, max_i), start=1):
        oi, hi, li, ci = float(o[i]), float(h[i]), float(l[i]), float(c[i])
        mfe = max(mfe, (hi / entry_px - 1.0) * 100.0)
        mae = min(mae, (li / entry_px - 1.0) * 100.0)
        trailed = (cur_stop > entry_px + 1e-9) or (w1 > 0.0 and leg1_done)

        if not leg1_done:
            if oi <= cur_stop:
                return _finish(i, step, oi, "stop_gap")
            hit_stop = li <= cur_stop
            hit_tp1 = hi >= tp1_px
            if hit_stop and hit_tp1:
                return _finish(i, step, cur_stop, "both_stop")
            if hit_stop:
                return _finish(i, step, cur_stop, "stop")
            if hit_tp1:
                leg1_px = oi if oi >= tp1_px else tp1_px
                leg1_done = True
                new_stop = max(cur_stop, entry_px + float(params.post_scale_stop_r) * r_dist)
                if target_px is not None and oi >= target_px:
                    return _finish(i, step, oi, "target_gap")
                if ci <= new_stop:
                    return _finish(i, step, ci, "trail_stop")
                cur_stop = new_stop
        else:
            if oi <= cur_stop:
                return _finish(i, step, oi, "trail_stop" if trailed else "stop_gap")
            if target_px is not None and oi >= target_px:
                return _finish(i, step, oi, "target_gap")
            hit_stop = li <= cur_stop
            hit_tgt = target_px is not None and hi >= target_px
            if hit_stop and hit_tgt:
                return _finish(i, step, cur_stop, "trail_stop" if trailed else "both_stop")
            if hit_stop:
                return _finish(i, step, cur_stop, "trail_stop" if trailed else "stop")
            if hit_tgt:
                return _finish(i, step, float(target_px), "target")

        highest_h = max(highest_h, hi)
        max_mfe_r = (highest_h - entry_px) / r_dist

        if params.close_below_pb_low_exit and min_pb_low is not None and max_mfe_r < 1.25 and ci < min_pb_low:
            return _finish(i, step, ci, "pb_low_close")

        if (
            params.stall_bars > 0
            and step >= params.stall_bars
            and max_mfe_r < params.stall_min_r
            and ci < entry_px
            and ci < float(ema20[i])
        ):
            return _finish(i, step, ci, "stall_exit")

        if params.target_mode == "trail_ema10" and step >= 2 and ci < float(ema10[i]):
            return _finish(i, step, ci, "trail_close")

        if params.target_mode == "trail_ema30" and max_mfe_r >= params.trail_activate_r and ci < float(ema30[i]):
            return _finish(i, step, ci, "trail_close")

        if params.target_mode == "chandelier" and max_mfe_r >= params.trail_activate_r:
            cur_stop = max(cur_stop, highest_h - float(params.chandelier_atr_mult) * float(atr14[i]))

        if params.breakeven_at_r > 0.0 and hi >= entry_px + params.breakeven_at_r * r_dist:
            cur_stop = max(cur_stop, entry_px)

    last_i = max_i - 1
    held = last_i - entry_idx
    if held < params.time_stop_sessions and last_i == n - 1:
        return None
    return _finish(last_i, held, float(c[last_i]), "time")


def evaluate_pullback_event(
    ev: BreakoutEvent,
    feats: dict[str, Any],
    params: PullbackParams,
    explain_log: list[str] | None = None,
    capital: float = DEFAULT_CAPITAL,
) -> PullbackTrade | None:
    """Evaluate one 5-phase breakout for a +2/+3 turn entry. One trade max."""
    o, h, l, c, v, atr, dates = (
        feats["o"], feats["h"], feats["l"], feats["c"],
        feats["v"], feats["atr14"], feats["dates"],
    )
    n = len(c)
    i0 = ev.idx

    def note(msg: str) -> None:
        if explain_log is not None:
            explain_log.append(msg)

    peak_i = i0
    for step in range(1, params.max_impulse_bars + 1):
        j = i0 + step
        if j >= n:
            break
        if c[j] > c[j - 1] and h[j] >= h[j - 1] and c[j] >= o[j]:
            peak_i = j
        else:
            break

    peak_vol = max(float(v[i0]), float(v[peak_i]), 1.0)
    atr_ref = max(float(atr[peak_i]), 1e-6)
    peak_high = float(max(h[i0:peak_i + 1]))
    peak_close = float(c[peak_i])
    brk_ext = (float(c[peak_i]) / ev.anchor_high - 1.0) * 100.0

    is_pb_bar = lambda j: (c[j] < o[j]) or (c[j] < c[j - 1])  # noqa: E731

    for candle_num in sorted(params.entry_bars):
        if candle_num < 1:
            continue
        k = peak_i + candle_num
        if k >= n:
            note(f"  candle +{candle_num}: pending (bar not yet in data)")
            continue

        # --- Phase 4a rally confirmation ---
        if params.require_rally_by_entry:
            rally_end = k  # inclusive: rally may print on the turn bar itself
        else:
            rally_end = min(i0 + params.rally_window_bars, n - 1)
        rally_window = h[i0 + 1:rally_end + 1] if rally_end >= i0 + 1 else np.array([])
        rally_high = float(rally_window.max()) if len(rally_window) else 0.0
        if rally_high < ev.brk_high * params.rally_mult:
            note(f"  candle +{candle_num} ({dates[k]}): wait — rally not yet confirmed "
                 f"(max high {rally_high:.2f} < brk {ev.brk_high:.2f} x {params.rally_mult})")
            continue

        if params.entry_mode in ("turn", "high_break"):
            pb_indices = list(range(peak_i + 1, k))
            if not pb_indices:
                continue
            if not all(is_pb_bar(j) for j in pb_indices):
                note(f"  candle +{candle_num} ({dates[k]}): skip — prior bar(s) not all pullback candles")
                continue
            if min(float(c[j]) for j in pb_indices) >= peak_close:
                note(f"  candle +{candle_num} ({dates[k]}): skip — no close pullback below peak {peak_close:.2f}")
                continue
        elif params.entry_mode == "dip":
            pb_indices = list(range(peak_i + 1, k + 1))
            if not all(is_pb_bar(j) for j in pb_indices):
                note(f"  candle +{candle_num} ({dates[k]}): skip — bar +{candle_num} is not a pullback candle")
                continue
            if float(c[k]) >= peak_close:
                continue
        else:
            raise ValueError(f"Unknown entry_mode: {params.entry_mode}")

        depth_end = (k - 1) if params.entry_mode == "high_break" else k
        min_pb_low = float(min(l[peak_i + 1:depth_end + 1]))
        min_pb_low_full = float(min(l[peak_i + 1:k + 1])) if params.entry_mode == "high_break" else min_pb_low

        if params.hold_breakout_low and min_pb_low_full < ev.brk_low:
            note(f"  candle +{candle_num} ({dates[k]}): REJECT — low {min_pb_low_full:.2f} broke breakout low {ev.brk_low:.2f}")
            continue

        vs_anchor_pct = (min_pb_low_full / ev.anchor_high - 1.0) * 100.0
        if vs_anchor_pct < -params.max_undercut_anchor_pct:
            note(f"  candle +{candle_num} ({dates[k]}): REJECT — low {vs_anchor_pct:+.2f}% vs anchor (< -{params.max_undercut_anchor_pct:.1f}%)")
            continue

        pb_depth_atr = (peak_high - min_pb_low_full) / atr_ref
        if pb_depth_atr > params.max_pullback_atr:
            note(f"  candle +{candle_num} ({dates[k]}): REJECT — depth {pb_depth_atr:.2f} ATR > {params.max_pullback_atr:.2f} ATR")
            continue

        pb_mean_vol = max(float(np.mean([v[j] for j in pb_indices])), 1.0)
        pb_vol_ratio = pb_mean_vol / peak_vol
        if pb_vol_ratio > params.max_pb_vol_ratio:
            note(f"  candle +{candle_num} ({dates[k]}): REJECT — pb vol ratio {pb_vol_ratio:.2f}x > {params.max_pb_vol_ratio:.2f}x")
            continue

        rng_k = max(float(h[k] - l[k]), 1e-9)
        clv_k = float(c[k] - l[k]) / rng_k
        turn_vol_ratio = float(v[k]) / pb_mean_vol

        if params.entry_mode == "turn":
            if params.require_green_turn and not (c[k] > o[k]):
                note(f"  candle +{candle_num} ({dates[k]}): wait — red candle, no turn yet")
                continue
            if clv_k < params.min_turn_clv or clv_k > params.max_turn_clv:
                note(f"  candle +{candle_num} ({dates[k]}): wait — CLV {clv_k:.2f} outside [{params.min_turn_clv:.2f}, {params.max_turn_clv:.2f}]")
                continue
            if params.require_reclaim_prev_close and not (c[k] > c[k - 1]):
                note(f"  candle +{candle_num} ({dates[k]}): wait — close <= prev close")
                continue
            if c[k] > peak_high * (1.0 + params.max_chase_above_peak_pct / 100.0):
                note(f"  candle +{candle_num} ({dates[k]}): REJECT — chased > +{params.max_chase_above_peak_pct:.1f}% above peak")
                continue
            if params.min_turn_vol_ratio > 0.0 and turn_vol_ratio < params.min_turn_vol_ratio:
                note(f"  candle +{candle_num} ({dates[k]}): REJECT — turn vol ratio {turn_vol_ratio:.2f}x < {params.min_turn_vol_ratio:.2f}x")
                continue
            entry_px = float(c[k])
        elif params.entry_mode == "dip":
            entry_px = float(c[k])
        else:  # high_break
            trig_px = float(h[k - 1])
            if float(h[k]) <= trig_px:
                note(f"  candle +{candle_num} ({dates[k]}): wait — high did not break prior high")
                continue
            entry_px = max(float(o[k]), trig_px)

        atr_pct = atr_ref / max(entry_px, 1e-9) * 100.0
        if atr_pct < params.min_atr_pct or atr_pct > params.max_atr_pct:
            note(f"  candle +{candle_num} ({dates[k]}): REJECT — ATR% {atr_pct:.2f}% outside [{params.min_atr_pct:.1f}%, {params.max_atr_pct:.1f}%]")
            continue

        swing_high = float(max(h[i0:k + 1]))
        stop_px = compute_stop(params, entry_px, min_pb_low_full, ev.brk_low, atr_ref)
        if stop_px >= entry_px * 0.995:
            note(f"  candle +{candle_num} ({dates[k]}): REJECT — invalid stop {stop_px:.2f} >= entry {entry_px:.2f}")
            continue
        risk_pct = (entry_px - stop_px) / entry_px * 100.0
        if risk_pct > params.max_risk_pct:
            note(f"  candle +{candle_num} ({dates[k]}): REJECT — risk {risk_pct:.2f}% > max {params.max_risk_pct:.1f}%")
            continue

        target_px = compute_target(params, entry_px, stop_px, swing_high)
        tp_pct = ((target_px / entry_px - 1.0) * 100.0) if target_px is not None else None
        rr_planned = ((target_px - entry_px) / (entry_px - stop_px)) if target_px is not None else None
        pb_depth_pct = (peak_high - min_pb_low_full) / peak_high * 100.0

        prev_brk_c = float(c[i0 - 1]) if i0 > 0 else ev.brk_open
        brk_day_ret = (ev.brk_close / max(prev_brk_c, 1e-9) - 1.0) * 100.0
        brk_close_pos = (ev.brk_close - ev.brk_low) / max(ev.brk_high - ev.brk_low, 1e-9)
        turn_day_ret = (float(c[k]) / max(float(c[k - 1]), 1e-9) - 1.0) * 100.0 if k > 0 else 0.0
        qty = max(1, int(capital // max(entry_px, 1e-9)))
        invested = float(qty) * entry_px

        fwd: dict[int, float] = {}
        for hz in HORIZONS:
            if k + hz < n:
                fwd[hz] = (float(c[k + hz]) / entry_px - 1.0) * 100.0 - params.round_trip_cost_pct

        walk = walk_pullback_trade(feats, k, entry_px, stop_px, target_px, params, min_pb_low=min_pb_low_full)
        tgt_desc = (
            f"{target_px:.2f}" if target_px is not None
            else (f"{int(params.scale_out_weight*100)}%@{params.scale_out_r:.2f}R+Chand{params.chandelier_atr_mult:.1f}x"
                  if params.scale_out_weight > 0 and params.target_mode == "chandelier" else f"{params.target_mode}")
        )
        note(f"  candle +{candle_num} ({dates[k]}): ENTRY ({params.entry_mode}) @ {entry_px:.2f} | "
             f"SL={stop_px:.2f} (-{risk_pct:.2f}%) | Tgt={tgt_desc} | CLV={clv_k:.2f} | "
             f"PB_Vol={pb_vol_ratio:.2f}x | Turn_Vol={turn_vol_ratio:.2f}x | Rally {rally_high:.2f}")

        if walk is None:
            mfe_open = max([0.0] + [(float(h[j]) / entry_px - 1.0) * 100.0 for j in range(k + 1, n)])
            mae_open = min([0.0] + [(float(l[j]) / entry_px - 1.0) * 100.0 for j in range(k + 1, n)])
            return PullbackTrade(
                symbol=ev.symbol, breakout_session=ev.session, entry_session=dates[k],
                candle_num=candle_num, peak_offset=peak_i - i0, entry_mode=params.entry_mode,
                anchor_high=ev.anchor_high, anchor_date=ev.anchor_date, days_since=ev.days_since,
                dry90=ev.dry90, dry30=ev.dry30, entry=entry_px, stop=stop_px, target=target_px,
                risk_pct=risk_pct, rr_planned=rr_planned, pb_depth_pct=pb_depth_pct,
                pb_depth_atr=pb_depth_atr, pb_vol_ratio=pb_vol_ratio, turn_clv=clv_k,
                brk_rvol=ev.vol_break, brk_close=ev.brk_close, status="active", sessions_held=max(0, n - 1 - k),
                mfe_pct=mfe_open, mae_pct=mae_open, tp_pct=tp_pct, vs_anchor_low_pct=vs_anchor_pct,
                brk_day_ret=brk_day_ret, brk_close_pos=brk_close_pos, brk_ext_pct=brk_ext,
                turn_day_ret=turn_day_ret, turn_vol_ratio=turn_vol_ratio, atr14=atr_ref,
                atr_pct=atr_pct, capital=capital, qty=qty, invested=invested,
                mfe_r=mfe_open / risk_pct if risk_pct > 0 else 0.0,
                mae_r=mae_open / risk_pct if risk_pct > 0 else 0.0,
                rally_confirmed="yes", rally_high=round(rally_high, 2), fwd=fwd,
            )

        gross = float(walk.get("gross_pct", (walk["exit_price"] / entry_px - 1.0) * 100.0))
        net = gross - params.round_trip_cost_pct
        ex_reason = str(walk["exit_reason"])
        leg1_hit_flag = bool(walk.get("leg1_hit", False))
        sl_hit_flag = ex_reason in ("stop", "stop_gap", "both_stop", "pb_low_close", "stall_exit") and net <= 0.0
        tp_hit_flag = ex_reason in ("target", "target_gap") or leg1_hit_flag or (ex_reason in ("trail_stop", "trail_close") and net > 0.0)
        return PullbackTrade(
            symbol=ev.symbol, breakout_session=ev.session, entry_session=dates[k],
            candle_num=candle_num, peak_offset=peak_i - i0, entry_mode=params.entry_mode,
            anchor_high=ev.anchor_high, anchor_date=ev.anchor_date, days_since=ev.days_since,
            dry90=ev.dry90, dry30=ev.dry30, entry=entry_px, stop=stop_px, target=target_px,
            risk_pct=risk_pct, rr_planned=rr_planned, pb_depth_pct=pb_depth_pct,
            pb_depth_atr=pb_depth_atr, pb_vol_ratio=pb_vol_ratio, turn_clv=clv_k,
            brk_rvol=ev.vol_break, brk_close=ev.brk_close, status="closed", exit_session=walk["exit_session"],
            exit_price=walk["exit_price"], exit_reason=ex_reason,
            sessions_held=walk["sessions_held"], gross_pct=gross, net_pct=net,
            r_multiple=net / risk_pct if risk_pct > 0 else 0.0, mfe_pct=walk["mfe"],
            mae_pct=walk["mae"], tp_pct=tp_pct, vs_anchor_low_pct=vs_anchor_pct,
            brk_day_ret=brk_day_ret, brk_close_pos=brk_close_pos, brk_ext_pct=brk_ext,
            turn_day_ret=turn_day_ret, turn_vol_ratio=turn_vol_ratio, atr14=atr_ref,
            atr_pct=atr_pct, capital=capital, qty=qty, invested=invested,
            gross_pnl=invested * gross / 100.0, net_pnl=invested * net / 100.0,
            mfe_r=walk["mfe"] / risk_pct if risk_pct > 0 else 0.0,
            mae_r=walk["mae"] / risk_pct if risk_pct > 0 else 0.0,
            sl_touched="yes" if sl_hit_flag else "no",
            tp_touched="yes" if tp_hit_flag else "no",
            leg1_hit="yes" if leg1_hit_flag else "no",
            leg1_pct=walk.get("leg1_pct"),
            runner_pct=(float(walk["runner_pct"]) - params.round_trip_cost_pct)
            if walk.get("runner_pct") is not None else None,
            rally_confirmed="yes", rally_high=round(rally_high, 2), fwd=fwd,
        )
    return None


def backtest_symbol_pullback(
    symbol: str,
    daily: pd.DataFrame,
    params: PullbackParams,
    start_date: date | None = None,
    capital: float = DEFAULT_CAPITAL,
) -> tuple[list[BreakoutEvent], list[PullbackTrade]]:
    if daily is None or daily.empty:
        return [], []
    events = enumerate_5phase_breakouts(symbol, daily, start_date, params.dry_thresh, params.vol_break)
    if not events:
        return [], []
    feats = causal_daily_features(_norm_cols(daily).sort_values("Date").reset_index(drop=True)
                                    if "Date" in _norm_cols(daily).columns else daily)
    # enumerate uses its own sorted copy; feats must align by index.
    # Re-sort identically (Date ascending) so idx matches.
    trades: list[PullbackTrade] = []
    for ev in events:
        tr = evaluate_pullback_event(ev, feats, params, capital=capital)
        if tr is not None:
            trades.append(tr)
    return events, trades


# --------------------------------------------------------------------------- #
#  Data Loaders (eod2 CSVs + yfinance fallback)
# --------------------------------------------------------------------------- #
def norm_key(sym: str) -> str:
    return re.sub(r"[^a-z0-9]", "", sym.lower())


def load_daily_csv(path: Path, since: str = "2019-06-01", until: str | None = None) -> pd.DataFrame | None:
    """Read eod2 (Date,Open,High,Low,Close,Volume[,Series]) or bhavcopy CSVs."""
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    if df.empty:
        return None
    d = _norm_cols(df)
    if not {"Date", "Open", "High", "Low", "Close", "Volume"}.issubset(set(d.columns)):
        return None
    d = d[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce")
    d = d.dropna(subset=["Date"])
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    d = d.sort_values("Date").reset_index(drop=True)
    if since:
        d = d[d["Date"] >= pd.Timestamp(since)]
    if until:
        d = d[d["Date"] <= pd.Timestamp(until)]
    return d.reset_index(drop=True) if not d.empty else None


def fetch_yfinance_daily(symbol: str, start: str, end: str | None = None) -> pd.DataFrame | None:
    """Fetch via daily_scanner dual API (Dhan primary, yfinance fallback)."""
    try:
        from daily_scanner import get_history_dual_api
        from datetime import datetime
        s = datetime.strptime(start, "%Y-%m-%d")
        e = datetime.strptime(end, "%Y-%m-%d") if end else datetime.now()
        df = get_history_dual_api(symbol, s, e)
        if df is None or df.empty:
            return None
        return _norm_cols(df).sort_values("Date").reset_index(drop=True)
    except Exception as e:
        log.warning("yfinance fetch %s failed: %s", symbol, e)
        return None


# --------------------------------------------------------------------------- #
#  Analytics & Reporting
# --------------------------------------------------------------------------- #
def compute_metrics(trades: list[PullbackTrade]) -> dict[str, Any]:
    closed = [t for t in trades if t.status == "closed" and t.net_pct is not None]
    active = [t for t in trades if t.status == "active"]
    if not closed:
        return {"n_closed": 0, "n_active": len(active)}
    nets = [float(t.net_pct) for t in closed]
    grosses = [float(t.gross_pct) for t in closed if t.gross_pct is not None]
    rs = [float(t.r_multiple) for t in closed if t.r_multiple is not None]
    wins = [t for t in closed if (t.net_pct or 0.0) > 0.0]
    losses = [t for t in closed if (t.net_pct or 0.0) <= 0.0]
    gross_win_sum = sum(t.net_pct for t in wins if t.net_pct is not None)
    gross_loss_sum = abs(sum(t.net_pct for t in losses if t.net_pct is not None))
    pf = gross_win_sum / gross_loss_sum if gross_loss_sum > 0 else float("inf")
    by_year: dict[int, list[PullbackTrade]] = {}
    for t in closed:
        yr = int(t.entry_session[:4])
        by_year.setdefault(yr, []).append(t)
    year_stats = {}
    for yr in sorted(by_year):
        yt = by_year[yr]
        yn = [float(x.net_pct) for x in yt]
        yw = sum(1 for v in yn if v > 0)
        year_stats[yr] = {
            "n": len(yn), "win_rate": yw / len(yn) * 100.0,
            "expectancy": statistics.fmean(yn),
            "expectancy_r": statistics.fmean(float(x.r_multiple) for x in yt if x.r_multiple is not None),
        }
    is_nets = [float(t.net_pct) for t in closed if int(t.entry_session[:4]) <= 2023]
    oos_nets = [float(t.net_pct) for t in closed if int(t.entry_session[:4]) >= 2024]
    by_candle: dict[int, dict[str, Any]] = {}
    for k_num in sorted({t.candle_num for t in closed}):
        sub = [t for t in closed if t.candle_num == k_num]
        sn = [float(x.net_pct) for x in sub]
        by_candle[k_num] = {
            "n": len(sn), "win_rate": sum(1 for v in sn if v > 0) / len(sn) * 100.0,
            "expectancy": statistics.fmean(sn),
            "expectancy_r": statistics.fmean(float(x.r_multiple) for x in sub if x.r_multiple is not None),
        }
    fwd_stats = {}
    for hz in HORIZONS:
        vals = [t.fwd[hz] for t in trades if hz in t.fwd]
        if vals:
            fwd_stats[hz] = {
                "n": len(vals), "win_rate": sum(1 for v in vals if v > 0) / len(vals) * 100.0,
                "mean_net": statistics.fmean(vals), "median_net": statistics.median(vals),
            }
    reasons: dict[str, int] = {}
    for t in closed:
        r = t.exit_reason or "unknown"
        reasons[r] = reasons.get(r, 0) + 1
    big_15 = sum(1 for v in nets if v >= 15.0) / len(nets) * 100.0
    big_25 = sum(1 for v in nets if v >= 25.0) / len(nets) * 100.0
    loss_gt5 = sum(1 for v in nets if v <= -5.0) / len(nets) * 100.0
    return {
        "n_closed": len(closed), "n_active": len(active),
        "win_rate": len(wins) / len(closed) * 100.0,
        "avg_win_net": statistics.fmean(float(t.net_pct) for t in wins) if wins else 0.0,
        "avg_loss_net": statistics.fmean(float(t.net_pct) for t in losses) if losses else 0.0,
        "expectancy_net": statistics.fmean(nets),
        "expectancy_gross": statistics.fmean(grosses) if grosses else 0.0,
        "median_net": statistics.median(nets),
        "expectancy_r": statistics.fmean(rs) if rs else 0.0,
        "profit_factor": pf, "best_net": max(nets), "worst_net": min(nets),
        "big_15_pct": big_15, "big_25_pct": big_25, "loss_gt5_pct": loss_gt5,
        "median_sessions": statistics.median(t.sessions_held for t in closed),
        "avg_mfe": statistics.fmean(t.mfe_pct for t in closed),
        "avg_mae": statistics.fmean(t.mae_pct for t in closed),
        "avg_risk_pct": statistics.fmean(t.risk_pct for t in closed),
        "is_expectancy": statistics.fmean(is_nets) if is_nets else None, "is_n": len(is_nets),
        "oos_expectancy": statistics.fmean(oos_nets) if oos_nets else None, "oos_n": len(oos_nets),
        "by_year": year_stats, "by_candle": by_candle, "fwd": fwd_stats, "reasons": reasons,
    }


def print_report(params: PullbackParams, n_symbols: int, n_events: int,
                 trades: list[PullbackTrade], show_trades: int = 20) -> None:
    m = compute_metrics(trades)
    print(f"\n{'=' * 92}")
    print(f"  5-PHASE BREAKOUT · 2-3 CANDLE PULLBACK BACKTEST  [Preset: {params.preset_name.upper()}]")
    print(f"{'=' * 92}")
    print(f"  Breakout: Phase1 anchor 90-180d + Dry90>={params.dry_thresh} + Vol>{params.vol_break}x + EMA50 "
          f"| Rally x{params.rally_mult} {'by entry' if params.require_rally_by_entry else 'in 7d'}")
    print(f"  Pullback: depth<={params.max_pullback_atr}xATR, undercut_anchor>=-{params.max_undercut_anchor_pct}%, "
          f"pb_vol<={params.max_pb_vol_ratio}x, turn_vol>={params.min_turn_vol_ratio:.2f}x")
    print(f"  Conviction: CLV>={params.min_turn_clv:.2f}, ATR%=[{params.min_atr_pct:.1f},{params.max_atr_pct:.1f}], "
          f"entry={params.entry_mode} candles {list(params.entry_bars)}")
    scale_desc = (f"{int(params.scale_out_weight*100)}%@{params.scale_out_r:.2f}R(SL->{params.post_scale_stop_r:+.2f}R) + "
                  if params.scale_out_weight > 0 else "")
    tgt_desc = (f"Chandelier({params.chandelier_atr_mult:.1f}xATR after +{params.trail_activate_r:.1f}R)"
                if params.target_mode == "chandelier" else f"{params.target_mode}({params.target_rr}R)")
    print(f"  Exit & Risk: stop={params.stop_mode}(max_risk={params.max_risk_pct:.1f}%) | {scale_desc}{tgt_desc}")
    print("-" * 92)
    print(f"  Symbols scanned              : {n_symbols:,}")
    print(f"  5-phase breakout cycles      : {n_events:,}")
    print(f"  Qualifying 2-3 bar pullbacks : {len(trades):,}" +
          (f" ({len(trades) / n_events * 100:.1f}% of breakouts)" if n_events else ""))
    print(f"    .. Resolved (closed)       : {m['n_closed']:,}")
    print(f"    .. Active / open at cutoff : {m['n_active']:,}")
    if m["n_closed"] > 0:
        pf_txt = f"{m['profit_factor']:.2f}" if math.isfinite(m["profit_factor"]) else "inf"
        print(f"\n  HEADLINE PERFORMANCE (n = {m['n_closed']:,}, net of {params.round_trip_cost_pct:.2f}% cost)")
        print(f"    Win rate (Accuracy) : {m['win_rate']:.1f}%")
        print(f"    Avg win / Avg loss  : {m['avg_win_net']:+.2f}%  /  {m['avg_loss_net']:+.2f}%")
        print(f"    Big winners         : >=+15%: {m['big_15_pct']:.1f}%  |  >=+25%: {m['big_25_pct']:.1f}%  |  Best: {m['best_net']:+.2f}%")
        print(f"    Small-loss control  : Losses <=-5%: {m['loss_gt5_pct']:.1f}%  |  Worst loss: {m['worst_net']:+.2f}%")
        print(f"    Expectancy (net)    : {m['expectancy_net']:+.2f}% per trade  ({m['expectancy_r']:+.2f}R)")
        print(f"    Median net          : {m['median_net']:+.2f}%  |  Avg risk (1R): {m['avg_risk_pct']:.2f}%")
        print(f"    Profit factor       : {pf_txt}  |  Median hold: {m['median_sessions']:.0f} sessions")
        print(f"    Avg MFE / MAE       : {m['avg_mfe']:+.2f}%  /  {m['avg_mae']:+.2f}%")
        if m["is_expectancy"] is not None and m["oos_expectancy"] is not None:
            print(f"    IS (<=2023)         : {m['is_expectancy']:+.2f}% (n={m['is_n']})  |  OOS (>=2024): {m['oos_expectancy']:+.2f}% (n={m['oos_n']})")
        print("\n  BY PULLBACK CANDLE NUMBER")
        for k_num, cs in m["by_candle"].items():
            print(f"    Candle +{k_num} : n={cs['n']:<4d}  win={cs['win_rate']:5.1f}%  exp={cs['expectancy']:+6.2f}%  ({cs['expectancy_r']:+5.2f}R)")
        print("\n  YEAR-BY-YEAR STABILITY")
        for yr, ys in m["by_year"].items():
            print(f"    {yr} : n={ys['n']:<4d}  win={ys['win_rate']:5.1f}%  exp={ys['expectancy']:+6.2f}%  ({ys['expectancy_r']:+5.2f}R)")
        if m["fwd"]:
            print("\n  FIXED-HORIZON FORWARD RETURNS (net)")
            for hz, fs in m["fwd"].items():
                print(f"    +{hz:>2d}d : n={fs['n']:<4d}  win={fs['win_rate']:5.1f}%  mean={fs['mean_net']:+6.2f}%  median={fs['median_net']:+6.2f}%")
        print("\n  EXIT REASONS:", ", ".join(f"{k}={v}" for k, v in sorted(m["reasons"].items())))
    active = [t for t in trades if t.status == "active"]
    if active:
        print(f"\n  ACTIVE / RECENT SETUPS AT DATASET CUTOFF ({len(active)}):")
        for t in sorted(active, key=lambda x: (x.entry_session, x.symbol))[-15:]:
            tgt_s = f"{t.target:.2f}" if t.target else "chand/trail"
            print(f"    {t.symbol:<12s} brk={t.breakout_session}  entry={t.entry_session} (candle +{t.candle_num})  "
                  f"px={t.entry:8.2f}  SL={t.stop:8.2f} (-{t.risk_pct:.1f}%)  Tgt={tgt_s:>11s}  CLV={t.turn_clv:.2f}  TurnVol={t.turn_vol_ratio:.2f}x")
    closed = sorted([t for t in trades if t.status == "closed"], key=lambda x: (x.entry_session, x.symbol))
    if show_trades > 0 and closed:
        tail = closed[-show_trades:]
        print(f"\n  RECENT CLOSED TRADES (last {len(tail)} of {len(closed)}):")
        print(f"  {'Symbol':<12s}{'Breakout':<12s}{'EntryDate':<12s}{'Bar':>4s}{'Entry':>9s}{'Stop':>9s}{'Exit':>9s}{'Reason':>13s}{'Net%':>8s}{'R':>7s}")
        print("  " + "-" * 95)
        for t in tail:
            print(f"  {t.symbol:<12s}{t.breakout_session:<12s}{t.entry_session:<12s}  +{t.candle_num:<1d}{t.entry:9.2f}{t.stop:9.2f}"
                  f"{(t.exit_price or 0.0):9.2f}{(t.exit_reason or ''):>13s}{(t.net_pct or 0.0):+7.2f}%{(t.r_multiple or 0.0):+6.2f}R")
    print(f"{'=' * 92}\n")


def run_explain_symbol(symbol: str, daily: pd.DataFrame, params: PullbackParams,
                       start_date: date | None = None) -> None:
    events = enumerate_5phase_breakouts(symbol, daily, start_date, params.dry_thresh, params.vol_break)
    d = _norm_cols(daily).sort_values("Date").reset_index(drop=True)
    feats = causal_daily_features(d)
    print(f"\n{'=' * 84}")
    print(f"  EXPLAIN: {symbol}  ({len(events)} 5-phase breakout cycle(s))")
    print(f"{'=' * 84}")
    for ev in events:
        print(f"\n  Cycle {ev.session} | Anchor={ev.anchor_high:.2f} ({ev.anchor_date}, {ev.days_since}d) | "
              f"Dry90={ev.dry90} | Brk OHLC=({ev.brk_open:.1f}, {ev.brk_high:.1f}, {ev.brk_low:.1f}, {ev.brk_close:.1f}) | "
              f"Vol={ev.vol_break:.2f}x | ATR14={ev.atr14:.2f}")
        for step in range(0, min(6, len(d) - ev.idx)):
            j = ev.idx + step
            rng = max(feats["h"][j] - feats["l"][j], 1e-9)
            clv = (feats["c"][j] - feats["l"][j]) / rng
            tag = "GRN" if feats["c"][j] >= feats["o"][j] else "RED"
            v_rat = feats["v"][j] / max(ev.brk_volume, 1.0)
            print(f"    T+{step} {feats['dates'][j]} {tag} O={feats['o'][j]:8.2f} H={feats['h'][j]:8.2f} "
                  f"L={feats['l'][j]:8.2f} C={feats['c'][j]:8.2f} CLV={clv:.2f} V/V0={v_rat:.2f}")
        notes: list[str] = []
        tr = evaluate_pullback_event(ev, feats, params, explain_log=notes)
        for line in notes:
            print(f"    -> {line}")
        if tr is not None:
            if tr.status == "active":
                tgt_txt = f"{tr.target:.2f}" if tr.target is not None else "chand/trail"
                print(f"    => ACTIVE SIGNAL on {tr.entry_session} (candle +{tr.candle_num}) @ {tr.entry:.2f} | SL={tr.stop:.2f} (-{tr.risk_pct:.2f}%) | Tgt={tgt_txt}")
            else:
                print(f"    => TRADE RESOLVED on {tr.exit_session} ({tr.exit_reason}) @ {tr.exit_price:.2f} | Net={tr.net_pct:+.2f}% ({tr.r_multiple:+.2f}R) in {tr.sessions_held}d")


def trades_to_dataframe(trades: list[PullbackTrade]) -> pd.DataFrame:
    rows_out: list[dict[str, Any]] = []
    for t in trades:
        d = asdict(t)
        fwd = d.pop("fwd", {})
        for hz in HORIZONS:
            d[f"fwd_{hz}d_net_pct"] = fwd.get(hz)
        rows_out.append(d)
    return pd.DataFrame(rows_out)


def export_trades_csv(trades: list[PullbackTrade], out_path: Path,
                      params_meta: dict[str, Any] | None = None,
                      summary_meta: dict[str, Any] | None = None,
                      optimization_grids: dict[str, list[dict[str, Any]]] | None = None) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = trades_to_dataframe(trades)
    df.to_csv(out_path, index=False)
    if params_meta is not None or optimization_grids is not None:
        meta_path = out_path.with_suffix(".meta.json")
        meta_path.write_text(json.dumps({
            "params": params_meta or {}, "summary": summary_meta or {},
            "optimization_grids": optimization_grids or {},
        }, indent=2, default=str))
    return out_path


# --------------------------------------------------------------------------- #
#  Ablation / Comparison Matrix
# --------------------------------------------------------------------------- #
def _grid_summary_row(label: str, trades: list[PullbackTrade]) -> dict[str, Any]:
    m = compute_metrics(trades)
    closed = [t for t in trades if t.status == "closed" and t.net_pct is not None]
    if not closed or m["n_closed"] == 0:
        return {"label": label, "n_closed": 0, "n_active": m.get("n_active", 0)}
    aw = float(m["avg_win_net"])
    al = abs(float(m["avg_loss_net"]))
    payoff = aw / al if al > 0 else (float("inf") if aw > 0 else 0.0)
    be_wr = (1.0 / (1.0 + payoff) * 100.0) if (math.isfinite(payoff) and payoff > 0) else (0.0 if math.isinf(payoff) else 100.0)
    win_r = float(m["win_rate"])
    return {
        "label": label, "n_closed": int(m["n_closed"]), "n_active": int(m["n_active"]),
        "win_rate": win_r, "be_win_rate": be_wr, "edge_pts": win_r - be_wr,
        "expectancy_net": float(m["expectancy_net"]), "expectancy_r": float(m["expectancy_r"]),
        "avg_win": aw, "avg_loss": float(m["avg_loss_net"]),
        "profit_factor": float(m["profit_factor"]) if math.isfinite(float(m["profit_factor"])) else 999.0,
        "big_25_pct": float(m["big_25_pct"]), "worst_net": float(m["worst_net"]),
        "is_exp": float(m["is_expectancy"]) if m["is_expectancy"] is not None else 0.0,
        "oos_exp": float(m["oos_expectancy"]) if m["oos_expectancy"] is not None else 0.0,
    }


def _ablation_configs(base_params: PullbackParams) -> list[tuple[str, PullbackParams]]:
    cost = base_params.round_trip_cost_pct
    v1 = asdict(PullbackParams.from_preset("v1"))
    v1["round_trip_cost_pct"] = cost
    v2 = PullbackParams.from_preset("v2")
    v2.round_trip_cost_pct = cost
    v2s = PullbackParams.from_preset("v2_single")
    v2s.round_trip_cost_pct = cost
    v2nr = PullbackParams.from_preset("v2_norally")
    v2nr.round_trip_cost_pct = cost
    return [
        ("1. Blind Dip (k=2,3) | SL=PB_Low | 3R", PullbackParams(**{**v1, "entry_mode": "dip", "stop_mode": "pb_low"})),
        ("2. Intraday PrevHigh Break | SL=PB_Low-0.5ATR | 3R", PullbackParams(**{**v1, "entry_mode": "high_break", "stop_mode": "pb_low_atr"})),
        ("3. Turn | SL=PB_Low-0.5ATR | 3R", PullbackParams(**{**v1, "entry_mode": "turn", "stop_mode": "pb_low_atr"})),
        ("4. Turn | SL=Entry-2ATR | 3R [V1 Base]", PullbackParams(**{**v1, "entry_mode": "turn", "stop_mode": "atr", "stop_atr_mult": 2.0})),
        ("5. V2 Precision (rally-by-entry + TightSL + 35%@1.4R + Chand)", v2),
        ("6. V2 Single-Lot (Chandelier 3.6xATR)", v2s),
        ("7. V2 No-Rally-Filter (7d look-ahead, research only)", v2nr),
    ]


def run_comparison_matrix(loaded: list[tuple[str, pd.DataFrame, list[BreakoutEvent]]],
                          base_params: PullbackParams) -> list[dict[str, Any]]:
    print(f"\n{'=' * 92}")
    print("  ABLATION MATRIX (same breakouts, different Stage-2 rules)")
    print(f"{'=' * 92}")
    print(f"  {'Variant':<52s} {'n':>5s} {'Win%':>6s} {'Exp%':>8s} {'ExpR':>6s} {'PF':>6s} {'IS':>8s} {'OOS':>8s}")
    rows: list[dict[str, Any]] = []
    for label, p in _ablation_configs(base_params):
        trades: list[PullbackTrade] = []
        for sym, df, evs in loaded:
            feats = causal_daily_features(df)
            for ev in evs:
                tr = evaluate_pullback_event(ev, feats, p)
                if tr is not None:
                    trades.append(tr)
        row = _grid_summary_row(label, trades)
        rows.append(row)
        if row["n_closed"] == 0:
            print(f"  {label:<52s} {0:>5d}   --     --     --     --     --     --")
        else:
            print(f"  {label:<52s} {row['n_closed']:>5d} {row['win_rate']:>5.1f}% {row['expectancy_net']:>+7.2f}% {row['expectancy_r']:>+5.2f}R "
                  f"{row['profit_factor']:>5.2f} {row['is_exp']:>+7.2f}% {row['oos_exp']:>+7.2f}%")
    print(f"{'=' * 92}\n")
    return rows


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="5-Phase Breakout + 2-3 Candle Pullback Backtest")
    ap.add_argument("--data-dir", type=str, default="", help="Directory of per-symbol daily CSVs (eod2)")
    ap.add_argument("--symbols", type=str, default="", help="Comma-separated symbols (yfinance/Dhan fetch)")
    ap.add_argument("--preset", type=str, default="v2", choices=list(PRESET_CHOICES))
    ap.add_argument("--entry-mode", type=str, default="preset", choices=["preset", "turn", "dip", "high_break"])
    ap.add_argument("--entry-bars", type=str, default="", help="e.g. 2,3")
    ap.add_argument("--start", type=str, default="2021-01-01")
    ap.add_argument("--end", type=str, default="")
    ap.add_argument("--capital", type=float, default=DEFAULT_CAPITAL)
    ap.add_argument("--csv-out", type=str, default="")
    ap.add_argument("--pdf-out", type=str, default="")
    ap.add_argument("--compare-matrix", action="store_true")
    ap.add_argument("--explain", type=str, default="")
    ap.add_argument("--show-trades", type=int, default=20)
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    params = PullbackParams.from_preset(args.preset)
    if args.entry_mode != "preset":
        params.entry_mode = args.entry_mode
    if args.entry_bars:
        params.entry_bars = tuple(int(x) for x in args.entry_bars.split(",") if x.strip())
    start_date = date.fromisoformat(args.start) if args.start else None

    loaded: list[tuple[str, pd.DataFrame, list[BreakoutEvent]]] = []
    all_events: list[BreakoutEvent] = []
    all_trades: list[PullbackTrade] = []

    if args.data_dir:
        data_dir = Path(args.data_dir)
        paths = sorted(data_dir.glob("*.csv"))
        if args.symbols:
            want = {norm_key(s) for s in args.symbols.split(",") if s.strip()}
            paths = [p for p in paths if norm_key(p.stem) in want]
        print(f"Scanning {len(paths)} files in {data_dir} ...")
        for p in paths:
            sym = p.stem.upper().replace(".NS", "")
            df = load_daily_csv(p, since="2019-06-01", until=args.end or None)
            if df is None or len(df) < 200:
                continue
            evs, trs = backtest_symbol_pullback(sym, df, params, start_date, args.capital)
            if evs:
                all_events.extend(evs)
                loaded.append((sym, df, evs))
            all_trades.extend(trs)
    elif args.symbols:
        syms = [s.strip().upper().replace(".NS", "") for s in args.symbols.split(",") if s.strip()]
        print(f"Fetching {len(syms)} symbols via Dhan/yfinance ...")
        for sym in syms:
            df = fetch_yfinance_daily(sym, "2019-06-01", args.end or None)
            if df is None or len(df) < 200:
                print(f"  {sym}: no data")
                continue
            evs, trs = backtest_symbol_pullback(sym, df, params, start_date, args.capital)
            if evs:
                all_events.extend(evs)
                loaded.append((sym, df, evs))
            all_trades.extend(trs)
            print(f"  {sym}: {len(evs)} breakouts, {len(trs)} pullback trades")
    else:
        ap.error("Provide --data-dir or --symbols")

    print_report(params, len(loaded), len(all_events), all_trades, show_trades=args.show_trades)

    if args.explain:
        for sym, df, evs in loaded:
            if sym.upper() == args.explain.upper().replace(".NS", ""):
                run_explain_symbol(sym, df, params, start_date)
                break
        else:
            print(f"Explain: {args.explain} not in loaded set")

    grids: dict[str, list[dict[str, Any]]] = {}
    if args.compare_matrix and loaded:
        rows = run_comparison_matrix(loaded, params)
        grids["ablation"] = rows

    summary_meta = {"n_symbols": len(loaded), "n_events": len(all_events)}
    if args.csv_out and all_trades:
        out_path = export_trades_csv(all_trades, Path(args.csv_out), asdict(params), summary_meta, grids)
        print(f"Wrote {len(all_trades)} trades -> {out_path}")
    elif args.csv_out:
        print("No trades to write (empty CSV not created)")

    if not args.no_pdf and args.pdf_out and all_trades:
        from pullback_5phase_pdf import build_pullback_pdf
        pdf_path = build_pullback_pdf(
            trades_to_dataframe(all_trades), args.pdf_out,
            params_meta=asdict(params), summary_meta=summary_meta,
            optimization_grids=grids, capital=args.capital,
        )
        print(f"Generated PDF report -> {pdf_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
