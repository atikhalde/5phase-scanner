#!/usr/bin/env python3
"""
5-Phase Breakout + 2-3 Candle Pullback Turn Backtest (Hybrid).

Stage-1 anchor is THIS repo's 5-phase breakout (scanner.py), NOT weekly's 26W:
  Phase1: Anchor = deepest high 90+ trading days old that the breakout CLOSE
          clears and that no CLOSE reached in the last 90 days -- EVERY
          breakout over a 90d+ level fires (shelf 90-180d AND multi-year
          highs), anchored at the deepest such level cleared today
  Phase2: Dry90 >= 8 (Dry = VolRatio < 0.5, VolRatio = Volume / VolMA20)
  Phase3: Close > Anchor + VolRatio > 1.5 + Close > EMA50
  Phase4a (rally, hybrid addition): rally_high in [i+1 .. entry_bar] must
          exceed breakout_high * 1.01 by the ENTRY bar (zero hindsight).
          Full 7-day window is used only when require_rally_by_entry=False
          (research mode, disclosed look-ahead). Set require_rally=False to
          drop the rule entirely -- that is `--preset v2_exact`, where every
          pullback/exit rule is weekly V2 verbatim and only the anchor differs.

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

  The live/backtest default preset `v2_opt` (2026-12-28 optimization) swaps
  this stack for the measured rescue exits: SL = Entry - 2.5*ATR (risk
  ceiling 15%), single lot (no scale-out), Chandelier 4.2*ATR, Close<PB_Low
  and stall exits off -- see PullbackParams.from_preset. (The CLI research
  baseline stays `--preset v2_exact`.)

Point-in-time discipline: ATR/EMA/VolMA are causal; exits walk bars strictly
after entry; gaps fill at open; same-bar stop+target resolves as stop.

Usage:
    python pullback_5phase.py --data-dir /tmp/eod2_data/daily --preset v2
    python pullback_5phase.py --data-dir /tmp/eod2_data/daily --preset v2_live
        # live preset: weekly V2 verbatim (incl. 52W + breadth>=42%) on the
        # 5-phase anchor -- measure this before trusting the live scanner.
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

from scanner import ANCHOR_HISTORY_FLOOR, prepare_df, _is_phase3_breakout_bar

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("pullback_5phase")

HORIZONS = (1, 3, 5, 10, 20)
PRESET_CHOICES = ("v2_exact", "v2_live", "v2_opt", "v2", "v2_edge", "v2_buffered", "v2_single", "v2_norally", "v1")
DEFAULT_PRESET = "v2_exact"   # weekly V2 rules verbatim + 5-phase breakout anchor
# Live-scanner preset: the 2026-12-28 union-anchor optimization (v2_opt) --
# v2_exact Stage-2 with the measured rescue exits (wide ATR stop, single lot,
# no TightStruct extras) plus the two weekly V2 regime pillars (52W + breadth).
# See README "Where the edge is" and the 840-trade deep-dive evidence.
DEFAULT_LIVE_PRESET = "v2_opt"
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
    require_rally: bool = True              # False: no Phase-4a rally rule at all (weekly V2 parity)
    require_rally_by_entry: bool = True     # True: rally by entry bar (live-honest)
                                            # False: rally within full 7d (research)

    # Pullback geometry & volume contraction
    hold_breakout_low: bool = True          # enforce breakout-bar-low floor
    breakout_low_buffer_atr: float = 0.0    # allow the pullback low this many ATR below breakout-bar low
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

    # Volatility filter (Goldilocks, from weekly V2)
    min_atr_pct: float = 2.3
    max_atr_pct: float = 5.5

    # Anchor-agnostic weekly V2 pillars (only enabled by the v2_live preset;
    # every pre-existing preset keeps these off / 0 so its measured numbers
    # are unchanged). 52W: breakout close above the prior-252-session high,
    # or the 5-phase anchor itself within 1.5% of it. Breadth: causal
    # % of the scanned universe with Close > EMA50 on the ENTRY session.
    require_52w: bool = False
    min_market_breadth_pct: float = 0.0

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
        p = str(preset or DEFAULT_PRESET).strip().lower()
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
        if p in ("v2", "v2_edge", "v2_exact", "v2_live", "v2_opt", "v2_buffered", "v2_single", "v2_norally"):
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
            if p == "v2_edge":
                # Winner of the 2021-2026 rule sweep (see README "Where the edge
                # is"). Only thresholds move -- the weekly V2 rule set and exit
                # ladder are untouched. Selected because every change improved
                # both the in-sample and out-of-sample halves independently.
                base.require_rally = False        # no Phase-4a rally rule
                base.min_turn_vol_ratio = 1.20    # turn candle expands vs pullback volume
                base.max_impulse_bars = 2         # allow <=2 green bars before the peak
                base.max_pb_vol_ratio = 1.00      # the 0.85 cap filtered nothing useful here
                base.close_below_pb_low_exit = False
                base.max_atr_pct = 4.5            # tighter volatility ceiling
                base.max_undercut_anchor_pct = 3.0
            elif p == "v2_exact":
                # Pure port of the weekly V2 pullback system: every pullback and
                # exit rule is weekly V2 verbatim; only the breakout condition is
                # replaced by the 5-phase Phase1-3 anchor. The Phase-4a rally rule
                # (this repo's addition, in either window form) is switched off --
                # that is the only difference vs `v2`.
                base.require_rally = False
            elif p == "v2_live":
                # The live-scanner preset: weekly V2 *verbatim* (all four
                # pillars) with ONLY the Stage-1 anchor swapped 26W -> 5-phase.
                # v2_exact dropped the 52W and breadth pillars; v2_live restores
                # them because neither depends on the anchor definition --
                # both are entry-session regime/level filters in weekly's
                # evaluate_pullback_event. This is the exact rule set behind
                # the attached weekly backtest PDF (60.0% win, +5.46%, PF 3.96
                # on the 26W anchor; measured on the union 5-phase anchor
                # 2026-12-28 -- see README for the numbers).
                base.require_rally = False
                base.require_52w = True
                base.min_market_breadth_pct = 42.0
            elif p == "v2_opt":
                # 2026-12-28 union-anchor optimization (840-trade deep-dive,
                # see README). The waterfall pins the OOS edge collapse on the
                # TightStruct stop (S5: OOS +0.21 -> -0.90) and the scale-out
                # ladder (S6b), while the TP=None replay stays strongest
                # (+5.51%) -- so the exits, not the entries, were the leak.
                # Every change below is a MEASURED row from the study sweeps:
                #   rally-by-entry gate dropped   (S4: OOS +0.73 -> +0.21)
                #   SL = Entry - 2.5x ATR         (SL sweep best OOS -0.38 vs -0.86;
                #                                  requires a wider risk ceiling)
                #   Close<PB / stall exits off    (TightStruct extras cost ~0.6pt)
                #   single lot, no scale-out      (S6a +1.75 vs S6b +1.24)
                #   Chandelier 4.2x ATR           (TP sweep best measured +2.19)
                #   late trail activation (+2R)   (approximates the TP=None
                #                                  winner while keeping gap cover)
                # Plus the two regime pillars from v2_live (52W + breadth>=42%):
                # is_52w trades were OOS -0.37% vs -1.12% without, and live
                # traffic keeps its regime gate.
                base.require_rally = False
                base.require_rally_by_entry = False
                base.stop_mode = "atr"
                base.stop_atr_mult = 2.5
                base.max_risk_pct = 15.0      # 2.5xATR on a <=5.5% ATR band (v1 parity)
                base.close_below_pb_low_exit = False
                base.stall_bars = 0
                base.scale_out_weight = 0.0
                base.chandelier_atr_mult = 4.2
                base.require_52w = True
                base.min_market_breadth_pct = 42.0
            elif p == "v2_buffered":
                # Geometry-only experiment: identical V2 rules, plus a 0.15 ATR
                # tolerance below the breakout-bar low (ported from the weekly repo).
                base.breakout_low_buffer_atr = 0.15
            elif p == "v2_single":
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
    # Prior-252-session high strictly before the breakout bar (daily analogue
    # of weekly's level_52w from prior weekly bars), and the weekly-V2
    # true-52W test: brk_close > level_52w OR anchor_high >= 0.985*level_52w.
    level_52w: float = 0.0
    is_52w: bool = False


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
    level_52w: float = 0.0
    is_52w: bool = False
    market_breadth_pct: float | None = None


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


def compute_universe_breadth_from_feats(
    feats_by_sym: dict[str, dict[str, Any]],
    min_symbols: int = 30,
) -> dict[str, float]:
    """
    Causal market breadth: for each session date, % of scanned symbols with
    Close > EMA50 on that date (EMA50 includes that date's close only).
    Dates covered by fewer than `min_symbols` symbols are omitted, so a
    1-2 symbol --symbols run can never produce a meaningless breadth value
    (callers then fail open, exactly like weekly when its breadth sample is
    unavailable). Weekly's backtest builds the same map from its full
    universe pairs; the live scanner builds it from the frames it already
    fetched for discovery, so it costs no extra API calls.
    """
    counts: dict[str, int] = {}
    above: dict[str, int] = {}
    for feats in (feats_by_sym or {}).values():
        dates, c, ema50 = feats.get("dates") or [], feats.get("c"), feats.get("ema50")
        if c is None or ema50 is None:
            continue
        for j, ds in enumerate(dates):
            e = float(ema50[j])
            if not math.isfinite(e) or e <= 0:
                continue
            counts[ds] = counts.get(ds, 0) + 1
            if float(c[j]) > e:
                above[ds] = above.get(ds, 0) + 1
    return {
        ds: round(100.0 * above.get(ds, 0) / n, 2)
        for ds, n in counts.items() if n >= max(1, int(min_symbols))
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
    highs = prep["High"].to_numpy(dtype=float)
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
        prior_52 = highs[max(0, i - 252):i]
        level_52w = float(prior_52.max()) if len(prior_52) else float(highs[i])
        anchor_h = float(bo["anchor_high"])
        is_52w = bool(float(feats["c"][i]) > level_52w or anchor_h >= level_52w * 0.985)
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
            level_52w=level_52w,
            is_52w=is_52w,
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
    market_breadth_map: dict[str, float] | None = None,
) -> PullbackTrade | None:
    """Evaluate one 5-phase breakout for a +2/+3 turn entry. One trade max.

    `market_breadth_map` (date -> % of universe Close>EMA50) mirrors weekly's
    signature: when the gate is on but no map/value is available for the entry
    session, the check fails open (the breadth is recorded as None). Callers
    that scan a real universe pass the map built by
    compute_universe_breadth_from_feats.
    """
    o, h, l, c, v, atr, dates = (
        feats["o"], feats["h"], feats["l"], feats["c"],
        feats["v"], feats["atr14"], feats["dates"],
    )
    n = len(c)
    i0 = ev.idx

    def note(msg: str) -> None:
        if explain_log is not None:
            explain_log.append(msg)

    # --- Weekly V2 Pillar: true-52W proximity (anchor-agnostic) ---
    # Events built by enumerate_5phase_breakouts carry level_52w/is_52w; for
    # hand-built events fall back to the prior-252-session high from feats.
    level_52w = float(getattr(ev, "level_52w", 0.0) or 0.0)
    if level_52w <= 0 and 0 < i0 <= n:
        prior_52 = h[max(0, i0 - 252):i0]
        level_52w = float(prior_52.max()) if len(prior_52) else float(h[i0])
    is_52w = bool(
        getattr(ev, "is_52w", False)
        or float(ev.brk_close) > level_52w
        or (level_52w > 0 and float(ev.anchor_high) >= level_52w * 0.985)
    )
    if params.require_52w and not is_52w:
        note(f"[{ev.session}] REJECT breakout: anchor {ev.anchor_high:.2f} / close "
             f"{ev.brk_close:.2f} below 52W level {level_52w:.2f} (need close > 52W "
             f"or anchor >= 0.985 x 52W)")
        return None
    mkt_breadth: float | None = None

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

        # --- Phase 4a rally confirmation (hybrid add-on; off = weekly V2 parity) ---
        rally_end = k if params.require_rally_by_entry else min(i0 + params.rally_window_bars, n - 1)
        rally_window = h[i0 + 1:rally_end + 1] if rally_end >= i0 + 1 else np.array([])
        rally_high = float(rally_window.max()) if len(rally_window) else 0.0
        if params.require_rally and rally_high < ev.brk_high * params.rally_mult:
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

        breakout_low_floor = ev.brk_low - params.breakout_low_buffer_atr * atr_ref
        if params.hold_breakout_low and min_pb_low_full < breakout_low_floor:
            note(
                f"  candle +{candle_num} ({dates[k]}): REJECT — low {min_pb_low_full:.2f} "
                f"broke breakout-low floor {breakout_low_floor:.2f} "
                f"(breakout low {ev.brk_low:.2f} - {params.breakout_low_buffer_atr:.2f} ATR)"
            )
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

        # --- Weekly V2 Pillar: entry-session market breadth ---
        mkt_breadth = market_breadth_map.get(dates[k]) if market_breadth_map else None
        if params.min_market_breadth_pct > 0.0 and mkt_breadth is not None and mkt_breadth < params.min_market_breadth_pct:
            note(f"  candle +{candle_num} ({dates[k]}): REJECT — market breadth {mkt_breadth:.1f}% < {params.min_market_breadth_pct:.1f}% (gate)")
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
                rally_confirmed=("yes" if params.require_rally else "n/a"),
                rally_high=round(rally_high, 2), fwd=fwd,
                level_52w=round(level_52w, 2), is_52w=is_52w,
                market_breadth_pct=mkt_breadth,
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
            rally_confirmed=("yes" if params.require_rally else "n/a"),
            rally_high=round(rally_high, 2), fwd=fwd,
            level_52w=round(level_52w, 2), is_52w=is_52w,
            market_breadth_pct=mkt_breadth,
        )
    return None


def backtest_symbol_pullback(
    symbol: str,
    daily: pd.DataFrame,
    params: PullbackParams,
    start_date: date | None = None,
    capital: float = DEFAULT_CAPITAL,
    market_breadth_map: dict[str, float] | None = None,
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
        tr = evaluate_pullback_event(ev, feats, params, capital=capital,
                                     market_breadth_map=market_breadth_map)
        if tr is not None:
            trades.append(tr)
    return events, trades


# --------------------------------------------------------------------------- #
#  Data Loaders (eod2 CSVs + yfinance fallback)
# --------------------------------------------------------------------------- #
def norm_key(sym: str) -> str:
    return re.sub(r"[^a-z0-9]", "", sym.lower())


def load_daily_csv(path: Path, since: str = ANCHOR_HISTORY_FLOOR, until: str | None = None) -> pd.DataFrame | None:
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
    print(f"  Breakout: Phase1 every 90d+ level (deepest 90d+ high cleared, 90d-fresh) + Dry90>={params.dry_thresh} + Vol>{params.vol_break}x + EMA50 "
          f"| Rally {('x%.2f %s' % (params.rally_mult, 'by entry' if params.require_rally_by_entry else 'in 7d')) if params.require_rally else 'off (weekly V2 parity)'}")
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
                       start_date: date | None = None,
                       market_breadth_map: dict[str, float] | None = None) -> None:
    events = enumerate_5phase_breakouts(symbol, daily, start_date, params.dry_thresh, params.vol_break)
    d = _norm_cols(daily).sort_values("Date").reset_index(drop=True)
    feats = causal_daily_features(d)
    print(f"\n{'=' * 84}")
    print(f"  EXPLAIN: {symbol}  ({len(events)} 5-phase breakout cycle(s))")
    print(f"{'=' * 84}")
    for ev in events:
        print(f"\n  Cycle {ev.session} | Anchor={ev.anchor_high:.2f} ({ev.anchor_date}, {ev.days_since}d) | "
              f"Dry90={ev.dry90} | Brk OHLC=({ev.brk_open:.1f}, {ev.brk_high:.1f}, {ev.brk_low:.1f}, {ev.brk_close:.1f}) | "
              f"Vol={ev.vol_break:.2f}x | ATR14={ev.atr14:.2f} | "
              f"52W={getattr(ev, 'level_52w', 0.0):.2f} is_52w={getattr(ev, 'is_52w', False)}")
        for step in range(0, min(6, len(d) - ev.idx)):
            j = ev.idx + step
            rng = max(feats["h"][j] - feats["l"][j], 1e-9)
            clv = (feats["c"][j] - feats["l"][j]) / rng
            tag = "GRN" if feats["c"][j] >= feats["o"][j] else "RED"
            v_rat = feats["v"][j] / max(ev.brk_volume, 1.0)
            print(f"    T+{step} {feats['dates'][j]} {tag} O={feats['o'][j]:8.2f} H={feats['h'][j]:8.2f} "
                  f"L={feats['l'][j]:8.2f} C={feats['c'][j]:8.2f} CLV={clv:.2f} V/V0={v_rat:.2f}")
        notes: list[str] = []
        tr = evaluate_pullback_event(ev, feats, params, explain_log=notes,
                                     market_breadth_map=market_breadth_map)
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


def _json_safe(obj: Any) -> Any:
    """Replace inf/nan with JSON-friendly numbers and datetimes with strings."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float):
        if math.isinf(obj):
            return 999.0 if obj > 0 else -999.0
        if math.isnan(obj):
            return 0.0
        return obj
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return obj


def export_trades_csv(trades: list[PullbackTrade], out_path: Path,
                      params_meta: dict[str, Any] | None = None,
                      summary_meta: dict[str, Any] | None = None,
                      optimization_grids: dict[str, Any] | None = None,
                      study: dict[str, Any] | None = None) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = trades_to_dataframe(trades)
    df.to_csv(out_path, index=False)
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(_json_safe({
        "params": params_meta or {}, "summary": summary_meta or {},
        "optimization_grids": optimization_grids or {}, "study": study or {},
    }), indent=2, default=str))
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
#  Full research study (waterfall / sweeps / slices / portfolio curves)
# --------------------------------------------------------------------------- #
def _clone(base: "PullbackParams", **over) -> "PullbackParams":
    """Copy a params object with overrides."""
    d = asdict(base)
    d.update(over)
    return PullbackParams(**d)


def _row_from_trades(label: str, trades: list["PullbackTrade"]) -> dict[str, Any]:
    """Extended metric row for a study table."""
    closed = [t for t in trades if t.status == "closed" and t.net_pct is not None]
    active = [t for t in trades if t.status == "active"]
    base = _grid_summary_row(label, trades)
    if not closed:
        base.update({"tp_hit_pct": 0.0, "sl_hit_pct": 0.0, "median_hold": 0.0,
                     "payoff": 0.0, "big_15_pct": 0.0, "expectancy_r": 0.0})
        return base
    nets = [float(t.net_pct) for t in closed]
    tp_hits = sum(1 for t in closed
                  if (str(getattr(t, "leg1_hit", "no")) == "yes") or t.exit_reason == "target")
    aw = float(base["avg_win"])
    al = abs(float(base["avg_loss"]))
    base.update({
        "tp_hit_pct": tp_hits / len(closed) * 100.0,
        "sl_hit_pct": (len(closed) - tp_hits) / len(closed) * 100.0,
        "median_hold": float(statistics.median(t.sessions_held for t in closed)),
        "payoff": aw / al if al > 0 else (float("inf") if aw > 0 else 0.0),
        "big_15_pct": sum(1 for v in nets if v >= 15.0) / len(nets) * 100.0,
        "avg_mfe": float(statistics.fmean(t.mfe_pct for t in closed)),
        "avg_mae": float(statistics.fmean(t.mae_pct for t in closed)),
        "n_active": len(active),
    })
    return base


def _run_variant(loaded, feats_map, params: "PullbackParams", capital: float) -> list["PullbackTrade"]:
    out: list["PullbackTrade"] = []
    for sym, _df, evs in loaded:
        feats = feats_map[sym]
        for ev in evs:
            tr = evaluate_pullback_event(ev, feats, params, capital=capital)
            if tr is not None:
                out.append(tr)
    return out


def portfolio_curves(trades: list["PullbackTrade"], capital: float = DEFAULT_CAPITAL,
                     slots: int = 5, risk_pct: float = 1.25) -> dict[str, Any]:
    """Chronological equal-slot (fixed Rs 1L/trade) and risk-sized (compounding) curves."""
    closed = [t for t in trades if t.status == "closed" and t.net_pct is not None]
    if not closed:
        return {"labels": [], "equal": [], "risk": [], "dd_equal": [], "dd_risk": [],
                "equal_final": capital * slots, "risk_final": capital * slots,
                "equal_cagr": 0.0, "risk_cagr": 0.0, "equal_dd": 0.0, "risk_dd": 0.0,
                "equal_pnl": 0.0, "risk_pnl": 0.0, "start": capital * slots,
                "slots": slots, "risk_pct": risk_pct, "years": 0.0}
    closed.sort(key=lambda t: (t.exit_session or "", t.symbol))

    start_eq = capital * slots
    eq = start_eq
    eq_risk = start_eq
    labels: list[str] = []
    eqs: list[float] = []
    eqr: list[float] = []
    for t in closed:
        eq += capital * float(t.net_pct) / 100.0
        r_trade = max(float(t.risk_pct or 0.0), 0.01)
        eq_risk *= 1.0 + (risk_pct / 100.0) * (float(t.net_pct) / r_trade)
        labels.append(f"{t.symbol} {t.exit_session or ''}".strip())
        eqs.append(eq)
        eqr.append(eq_risk)

    def _dd(series: list[float]) -> tuple[list[float], float]:
        peak = series[0] if series else 0.0
        dds: list[float] = []
        worst = 0.0
        for v in series:
            peak = max(peak, v)
            dd = (v / peak - 1.0) * 100.0 if peak > 0 else 0.0
            dds.append(dd)
            worst = min(worst, dd)
        return dds, worst

    dd_eq, worst_eq = _dd(eqs)
    dd_rk, worst_rk = _dd(eqr)

    first = date.fromisoformat(min(t.entry_session for t in closed))
    last = date.fromisoformat(max(t.exit_session for t in closed if t.exit_session))
    years = max((last - first).days / 365.25, 1e-6)

    def _cagr(final: float) -> float:
        return ((final / start_eq) ** (1.0 / years) - 1.0) * 100.0 if start_eq > 0 and final > 0 else 0.0

    return {
        "labels": labels, "equal": eqs, "risk": eqr,
        "dd_equal": dd_eq, "dd_risk": dd_rk,
        "equal_final": eqs[-1], "risk_final": eqr[-1],
        "equal_cagr": _cagr(eqs[-1]), "risk_cagr": _cagr(eqr[-1]),
        "equal_dd": worst_eq, "risk_dd": worst_rk,
        "equal_pnl": eqs[-1] - start_eq, "risk_pnl": eqr[-1] - start_eq,
        "slots": slots, "risk_pct": risk_pct, "start": start_eq,
        "years": years,
    }


def _streaks(closed: list["PullbackTrade"]) -> tuple[int, int]:
    """(best win streak, worst loss streak)."""
    bw = bl = cw = cl = 0
    for t in sorted(closed, key=lambda x: x.exit_session or ""):
        if float(t.net_pct or 0.0) > 0:
            cw += 1
            cl = 0
            bw = max(bw, cw)
        else:
            cl += 1
            cw = 0
            bl = max(bl, cl)
    return bw, bl


def _risk_stats(nets: list[float]) -> dict[str, float]:
    if len(nets) < 2:
        return {"tstat": 0.0, "skew": 0.0, "kurt": 0.0, "sharpe": 0.0, "sortino": 0.0}
    mu = statistics.fmean(nets)
    sd = statistics.stdev(nets)
    if sd <= 0:
        return {"tstat": 0.0, "skew": 0.0, "kurt": 0.0, "sharpe": 0.0, "sortino": 0.0}
    n = len(nets)
    skew = sum(((x - mu) / sd) ** 3 for x in nets) / n
    kurt = sum(((x - mu) / sd) ** 4 for x in nets) / n - 3.0
    downside = [min(0.0, x - mu) for x in nets]
    dsd = math.sqrt(sum(d * d for d in downside) / n)
    return {
        "tstat": mu / (sd / math.sqrt(n)),
        "skew": skew, "kurt": kurt,
        "sharpe": mu / sd * math.sqrt(252.0 / max(1.0, 16.0)),
        "sortino": mu / dsd * math.sqrt(252.0 / max(1.0, 16.0)) if dsd > 0 else 0.0,
    }


def build_study(loaded, feats_map, base_params: "PullbackParams",
                base_trades: list["PullbackTrade"], capital: float = DEFAULT_CAPITAL,
                verbose: bool = True) -> dict[str, Any]:
    """Run the full optimization study on a single (already loaded) universe."""
    say = print if verbose else (lambda *a, **k: None)
    base = _clone(base_params)
    v1 = PullbackParams.from_preset("v1")
    v1.round_trip_cost_pct = base.round_trip_cost_pct

    # ---- 2.0 Waterfall: V1 baseline -> V2, one filter at a time --------------
    steps: list[tuple[str, "PullbackParams", list["PullbackTrade"]]] = []

    def step(label: str, p: "PullbackParams") -> "PullbackParams":
        trs = _run_variant(loaded, feats_map, p, capital)
        steps.append((label, p, trs))
        return p

    s0 = _clone(v1, entry_bars=(2, 3, 4), require_rally_by_entry=False,
                min_turn_clv=0.0, min_turn_vol_ratio=0.0, min_atr_pct=0.0, max_atr_pct=100.0,
                stop_mode="atr", stop_atr_mult=2.0, target_mode="rr", target_rr=3.0,
                scale_out_weight=0.0, close_below_pb_low_exit=False, stall_bars=0,
                time_stop_sessions=90, max_risk_pct=15.0)
    step("S0†. V1 Baseline (k=2..4, 2ATR SL, 3R TP)", s0)

    s1 = _clone(s0, entry_bars=(2, 3))
    step("S1†. Drop dead candles +4,+5 -> k in (2,3)", s1)

    s2 = _clone(s1, min_turn_clv=0.60, min_atr_pct=2.3, max_atr_pct=5.5)
    step("S2†. + CLV>=0.60 and Goldilocks ATR% [2.3,5.5]", s2)

    s3 = _clone(s2, min_turn_vol_ratio=0.85)
    step("S3†. + Turn-candle volume expansion (>=0.85x PB)", s3)

    s4 = _clone(s3, require_rally_by_entry=True)
    step("S4. + Phase-4a rally confirmed BY entry bar", s4)

    s5 = _clone(s4, stop_mode="tight_struct", stop_atr_mult=1.75, pb_low_atr_buffer=0.35,
                max_risk_pct=6.5, close_below_pb_low_exit=True, stall_bars=12, stall_min_r=0.80,
                max_pullback_atr=1.8, max_pb_vol_ratio=0.85, max_undercut_anchor_pct=4.0)
    step("S5. + Smart small-loss SL (TightStruct + Close<PB + 12d stall)", s5)

    s6a = _clone(s5, target_mode="chandelier", chandelier_atr_mult=3.6, trail_activate_r=2.0,
                 scale_out_weight=0.0, time_stop_sessions=120)
    step("S6a. Single-lot uncapped Chandelier 3.6xATR runner", s6a)

    s6b = _clone(s6a, chandelier_atr_mult=3.8, scale_out_weight=0.35, scale_out_r=1.40,
                 post_scale_stop_r=-0.50)
    step("S6b. V2 Precision (35% @ +1.40R + 65% Chand 3.8x)", s6b)

    waterfall = [_row_from_trades(lbl, trs) for lbl, _p, trs in steps]

    # ---- 2.1 Entry x Stop x Conviction ablation -----------------------------
    abl_cfgs: list[tuple[str, "PullbackParams"]] = [
        ("1. Blind Dip Close (k=2,3) | SL=PB_Low | 3R",
         _clone(v1, entry_mode="dip", stop_mode="pb_low", target_mode="rr", target_rr=3.0)),
        ("2. Intraday PrevHigh Break (k=2,3) | SL=PB_Low-0.5ATR | 3R",
         _clone(v1, entry_mode="high_break", stop_mode="pb_low_atr", target_mode="rr", target_rr=3.0)),
        ("3. Turn Candle (k=2,3) | SL=PB_Low-0.5ATR | 3R",
         _clone(v1, stop_mode="pb_low_atr", target_mode="rr", target_rr=3.0)),
        ("4. Turn Candle (k=2,3) | SL=Entry-2.0xATR | 3R [V1 Base]",
         _clone(v1, stop_mode="atr", stop_atr_mult=2.0, target_mode="rr", target_rr=3.0)),
        ("5. Turn + ATR band | SL=Entry-2ATR | 3R",
         _clone(v1, stop_mode="atr", stop_atr_mult=2.0, target_mode="rr", target_rr=3.0,
                min_atr_pct=2.3, max_atr_pct=5.5)),
        ("6. Turn + ATR + TurnVol>=0.85x | 3R",
         _clone(v1, stop_mode="atr", stop_atr_mult=2.0, target_mode="rr", target_rr=3.0,
                min_atr_pct=2.3, max_atr_pct=5.5, min_turn_vol_ratio=0.85)),
        ("7. V2 Single-Lot (4 filters + TightSL + Chand 3.6xATR)",
         _clone(s6a)),
        ("8. V2 Precision (4 filters + TightSL + 35%@1.4R + Chand 3.8x)",
         _clone(s6b)),
    ]
    ablation = [_row_from_trades(lbl, _run_variant(loaded, feats_map, p, capital)) for lbl, p in abl_cfgs]

    # ---- 2.2 Take-profit / runner sweep ------------------------------------
    tp_rows: list[dict[str, Any]] = []
    for rr in (1.5, 2.0, 3.0, 4.0, 5.0):
        p = _clone(s5, target_mode="rr", target_rr=rr, scale_out_weight=0.0)
        tp_rows.append(_row_from_trades(f"TP = {rr:.1f}R (single-lot fixed)", _run_variant(loaded, feats_map, p, capital)))
    for mult in (3.2, 3.6, 3.8, 4.2):
        p = _clone(s5, target_mode="chandelier", chandelier_atr_mult=mult, scale_out_weight=0.0,
                   trail_activate_r=2.0, time_stop_sessions=120)
        tp_rows.append(_row_from_trades(f"TP = Chandelier {mult:.1f}x ATR (1-lot)", _run_variant(loaded, feats_map, p, capital)))
    p = _clone(s5, target_mode="trail_ema30", trail_activate_r=2.0, scale_out_weight=0.0)
    tp_rows.append(_row_from_trades("TP = EMA30 close trail after +2R", _run_variant(loaded, feats_map, p, capital)))
    p = _clone(s5, target_mode="none", scale_out_weight=0.0, time_stop_sessions=120)
    tp_rows.append(_row_from_trades("TP = None (time-stop hold)", _run_variant(loaded, feats_map, p, capital)))
    for w, r, mult in ((0.35, 1.40, 3.4), (0.35, 1.40, 3.8), (0.30, 1.50, 3.8), (0.50, 1.20, 3.8)):
        p = _clone(s5, target_mode="chandelier", chandelier_atr_mult=mult, scale_out_weight=w,
                   scale_out_r=r, post_scale_stop_r=-0.50, trail_activate_r=2.0, time_stop_sessions=120)
        tp_rows.append(_row_from_trades(f"TP = {int(w*100)}% @ {r:.2f}R + {int((1-w)*100)}% Chand {mult:.1f}x",
                                        _run_variant(loaded, feats_map, p, capital)))

    # ---- 2.3 Stop-loss sweep ------------------------------------------------
    sl_rows: list[dict[str, Any]] = []
    for mult in (1.25, 1.5, 1.75, 2.0, 2.5):
        p = _clone(s6b, stop_mode="atr", stop_atr_mult=mult, max_risk_pct=50.0)
        sl_rows.append(_row_from_trades(f"SL = Entry - {mult:.2f}x ATR14", _run_variant(loaded, feats_map, p, capital)))
    for lbl, mode, buf in (("SL = Pullback Low", "pb_low", 0.0),
                           ("SL = Pullback Low - 0.35x ATR", "pb_low_atr", 0.35)):
        p = _clone(s6b, stop_mode=mode, pb_low_atr_buffer=buf, max_risk_pct=50.0)
        sl_rows.append(_row_from_trades(lbl, _run_variant(loaded, feats_map, p, capital)))
    p = _clone(s6b, stop_mode="brk_low", max_risk_pct=50.0)
    sl_rows.append(_row_from_trades("SL = Breakout candle low", _run_variant(loaded, feats_map, p, capital)))
    p = _clone(s6b, stop_mode="tight_struct", stop_atr_mult=1.75, max_risk_pct=50.0,
               close_below_pb_low_exit=False, stall_bars=0)
    sl_rows.append(_row_from_trades("SL = TightStruct only (no PB-close / stall)", _run_variant(loaded, feats_map, p, capital)))
    sl_rows.append(_row_from_trades("SL = TightStruct + Close<PB + 12d stall [V2]", base_trades))

    # ---- 2.4 Runner protection (breakeven choke) ---------------------------
    run_rows: list[dict[str, Any]] = []
    for be in (0.0, 1.0, 1.5, 2.0):
        p = _clone(s6a, breakeven_at_r=be, scale_out_weight=0.0)
        lbl = "1-lot: no breakeven (full structural room)" if be == 0.0 else f"1-lot: SL -> entry at +{be:.1f}R"
        run_rows.append(_row_from_trades(lbl, _run_variant(loaded, feats_map, p, capital)))
    for post in (0.0, -0.50):
        p = _clone(s6b, post_scale_stop_r=post)
        lbl = "2-tranche: runner SL -> 0.0R breakeven" if post == 0.0 else "2-tranche: runner SL -> -0.50R [V2]"
        run_rows.append(_row_from_trades(lbl, _run_variant(loaded, feats_map, p, capital)))

    # ---- 3.x Feature slices (on the larger V1-base sample) -----------------
    # Slicing the 32-trade V2 set into four buckets is noise; the k=(2,3) V1
    # base (S1) keeps the same entry geometry without the conviction filters,
    # so feature efficacy can be read off a wider sample.
    v1_causal = _run_variant(loaded, feats_map, _clone(v1), capital)
    slice_set = [t for t in v1_causal if t.status == "closed" and t.net_pct is not None]

    def _spec(attr: str, spec: list[tuple[str, float, float]]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for label, lo, hi in spec:
            sub = []
            for t in slice_set:
                v = getattr(t, attr, None)
                if v is None:
                    continue
                if lo <= float(v) < hi:
                    sub.append(t)
            if sub:
                rows.append(_row_from_trades(label, sub))
        return rows

    slices: dict[str, list[dict[str, Any]]] = {}
    slices["3.1 By pullback candle"] = [
        _row_from_trades(f"Candle +{k}", [t for t in slice_set if t.candle_num == k])
        for k in sorted({t.candle_num for t in slice_set})
    ]
    slices["3.2 By turn-candle CLV"] = _spec("turn_clv", [
        ("CLV < 0.70", 0.0, 0.70), ("CLV 0.70–0.80", 0.70, 0.80),
        ("CLV 0.80–0.90", 0.80, 0.90), ("CLV ≥ 0.90", 0.90, 1.01)])
    slices["3.3 By pullback depth (ATR14)"] = _spec("pb_depth_atr", [
        ("Depth ≤ 0.8 ATR", 0.0, 0.8), ("Depth 0.8–1.2 ATR", 0.8, 1.2),
        ("Depth 1.2–1.6 ATR", 1.2, 1.6), ("Depth > 1.6 ATR", 1.6, 1e9)])
    slices["3.4 By pullback volume dry-up"] = _spec("pb_vol_ratio", [
        ("PB vol < 0.30x breakout", 0.0, 0.30), ("PB vol 0.30–0.55x", 0.30, 0.55),
        ("PB vol 0.55–0.85x", 0.55, 0.85), ("PB vol ≥ 0.85x", 0.85, 1e9)])
    slices["3.5 By turn volume re-expansion"] = _spec("turn_vol_ratio", [
        ("Turn vol < 1.0x PB avg", 0.0, 1.0), ("Turn vol 1.0–1.5x", 1.0, 1.5),
        ("Turn vol 1.5–3.0x", 1.5, 3.0), ("Turn vol ≥ 3.0x", 3.0, 1e9)])
    slices["3.6 By breakout RVOL"] = _spec("brk_rvol", [
        ("RVOL 1.5–2.0x", 1.5, 2.0), ("RVOL 2.0–3.0x", 2.0, 3.0),
        ("RVOL 3.0–5.0x", 3.0, 5.0), ("RVOL ≥ 5.0x", 5.0, 1e9)])
    slices["3.7 By ATR% at breakout"] = _spec("atr_pct", [
        ("ATR% < 2.3%", 0.0, 2.3), ("ATR% 2.3–3.0%", 2.3, 3.0),
        ("ATR% 3.0–4.0%", 3.0, 4.0), ("ATR% 4.0–5.5%", 4.0, 5.5), ("ATR% ≥ 5.5%", 5.5, 1e9)])
    slices["3.8 By anchor undercut"] = _spec("vs_anchor_low_pct", [
        ("Undercut ≤ -4%", -1e9, -4.0), ("Undercut -4% to -2%", -4.0, -2.0),
        ("Undercut -2% to 0%", -2.0, 0.0), ("At/above anchor (≥0%)", 0.0, 1e9)])
    slices["3.9 By anchor age"] = _spec("days_since", [
        ("Anchor 90–110d", 90, 111), ("Anchor 111–130d", 111, 131),
        ("Anchor 131–150d", 131, 151), ("Anchor 151–180d", 151, 181),
        ("Anchor > 180d", 181, 1e9)])
    slices["3.10 By breakout day return"] = _spec("brk_day_ret", [
        ("Breakout day < 0%", -1e9, 0.0), ("Breakout day 0–2%", 0.0, 2.0),
        ("Breakout day 2–5%", 2.0, 5.0), ("Breakout day ≥ 5%", 5.0, 1e9)])

    # ---- 3.x Threshold sweeps (re-run) ------------------------------------
    thresholds: dict[str, list[dict[str, Any]]] = {}
    clv_rows = [("Threshold: min CLV >= 0.60 [V2]", base_trades)]
    for v in (0.70, 0.75, 0.80, 0.85):
        clv_rows.append((f"Threshold: min CLV >= {v:.2f}",
                         _run_variant(loaded, feats_map, _clone(s6b, min_turn_clv=v), capital)))
    thresholds["3.11 Threshold sweep — turn CLV"] = [_row_from_trades(l, t) for l, t in clv_rows]

    depth_rows = []
    for v in (1.2, 1.5, 1.8, 2.2):
        depth_rows.append((f"Max pullback depth <= {v:.1f}x ATR",
                           _run_variant(loaded, feats_map, _clone(s6b, max_pullback_atr=v), capital)))
    thresholds["3.12 Threshold sweep — pullback depth"] = [_row_from_trades(l, t) for l, t in depth_rows]

    tv_rows = [("Turn vol >= 0.85x PB vol [V2]", base_trades)]
    for v in (0.60, 0.70, 1.00, 1.25):
        tv_rows.append((f"Turn vol >= {v:.2f}x PB vol",
                        _run_variant(loaded, feats_map, _clone(s6b, min_turn_vol_ratio=v), capital)))
    thresholds["3.13 Threshold sweep — turn volume"] = [_row_from_trades(l, t) for l, t in tv_rows]

    pv_rows = []
    for v in (0.55, 0.70, 0.85, 1.00):
        pv_rows.append((f"PB vol <= {v:.2f}x breakout vol",
                        _run_variant(loaded, feats_map, _clone(s6b, max_pb_vol_ratio=v), capital)))
    thresholds["3.14 Threshold sweep — pullback volume"] = [_row_from_trades(l, t) for l, t in pv_rows]

    rv_rows = []
    for v in (1.5, 2.0, 3.0, 4.0):
        rv_rows.append((f"Breakout RVOL >= {v:.1f}x",
                        _run_variant(loaded, feats_map, _clone(s6b, vol_break=v), capital)))
    thresholds["3.15 Threshold sweep — breakout RVOL"] = [_row_from_trades(l, t) for l, t in rv_rows]

    atr_rows = []
    for lo, hi in ((0.0, 100.0), (2.0, 6.0), (2.3, 4.0), (3.0, 5.5), (2.3, 5.5)):
        atr_rows.append((f"ATR% band [{lo:.1f}, {hi:.1f}]",
                         _run_variant(loaded, feats_map, _clone(s6b, min_atr_pct=lo, max_atr_pct=hi), capital)))
    thresholds["3.16 Threshold sweep — volatility band"] = [_row_from_trades(l, t) for l, t in atr_rows]

    uc_rows = []
    for v in (0.0, 2.0, 4.0, 6.0):
        uc_rows.append((f"Undercut anchor <= {v:.0f}%",
                        _run_variant(loaded, feats_map, _clone(s6b, max_undercut_anchor_pct=v), capital)))
    thresholds["3.17 Threshold sweep — anchor undercut"] = [_row_from_trades(l, t) for l, t in uc_rows]

    # ---- 3.18 Breakout-low floor tolerance (parity with the weekly repo's
    # `v2_buffered` preset). Strict V2 keeps the pullback low at/above the
    # breakout bar's low; a buffer lets it dip below by N x ATR14.
    bl_rows = []
    for v in (0.0, 0.10, 0.15, 0.25, 0.40):
        lbl = "Floor = breakout low (strict, V2)" if v == 0.0 else f"Floor = breakout low - {v:.2f} ATR"
        bl_rows.append((lbl, _run_variant(loaded, feats_map,
                                          _clone(s6b, breakout_low_buffer_atr=v), capital)))
    bl_rows.append(("No breakout-low floor at all",
                    _run_variant(loaded, feats_map,
                                 _clone(s6b, hold_breakout_low=False), capital)))
    thresholds["3.18 Threshold sweep — breakout-low floor tolerance"] = [
        _row_from_trades(l, t) for l, t in bl_rows]

    # ---- 4.x Temporal stability -------------------------------------------
    closed = [t for t in base_trades if t.status == "closed" and t.net_pct is not None]
    years = sorted({int(t.entry_session[:4]) for t in closed})
    temporal: dict[str, list[dict[str, Any]]] = {
        "4.1 Year": [_row_from_trades(f"Year {y}", [t for t in closed if int(t.entry_session[:4]) == y]) for y in years],
    }
    temporal["4.2 Sample"] = [
        _row_from_trades("In-Sample (2021-2023)", [t for t in closed if int(t.entry_session[:4]) <= 2023]),
        _row_from_trades("Out-of-Sample (2024+)", [t for t in closed if int(t.entry_session[:4]) >= 2024]),
    ]
    reasons = sorted({t.exit_reason or "unknown" for t in closed})
    temporal["4.3 Exit reason"] = [
        _row_from_trades(f"Exit: {r}", [t for t in closed if (t.exit_reason or "unknown") == r]) for r in reasons
    ]
    hold_edges = [(1, 5), (6, 15), (16, 30), (31, 60), (61, 10_000)]
    temporal["4.4 Holding period"] = [
        _row_from_trades(f"Hold {lo}-{hi if hi < 10_000 else '+'} sessions",
                         [t for t in closed if lo <= t.sessions_held <= hi])
        for lo, hi in hold_edges
        if any(lo <= t.sessions_held <= hi for t in closed)
    ]

    # ---- 4.3 Forward horizons & excursions --------------------------------
    horizons: list[dict[str, Any]] = []
    for hz in HORIZONS:
        vals = [t.fwd[hz] for t in base_trades if hz in t.fwd]
        if vals:
            s = sorted(vals)
            horizons.append({
                "label": f"+{hz} trading days", "n": len(s), "win_rate": sum(1 for v in s if v > 0) / len(s) * 100.0,
                "mean": statistics.fmean(s), "median": statistics.median(s),
                "p25": s[int(0.25 * (len(s) - 1))], "p75": s[int(0.75 * (len(s) - 1))],
                "best": s[-1], "worst": s[0],
            })

    def _pctl(vals: list[float], q: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]

    winners = [t for t in closed if float(t.net_pct or 0) > 0]
    losers = [t for t in closed if float(t.net_pct or 0) <= 0]
    excursions: list[dict[str, Any]] = []
    for name, cohort, attr in (
        ("MFE % (peak upside)", "All closed", [t.mfe_pct for t in closed]),
        ("MFE % (peak upside)", "Winners only", [t.mfe_pct for t in winners]),
        ("MFE % (peak upside)", "Losers only", [t.mfe_pct for t in losers]),
        ("MAE % (max heat)", "All closed", [t.mae_pct for t in closed]),
        ("MAE % (max heat)", "Winners only", [t.mae_pct for t in winners]),
        ("MAE % (max heat)", "Losers only", [t.mae_pct for t in losers]),
        ("MFE in R", "All closed", [t.mfe_r for t in closed]),
        ("MFE in R", "Winners only", [t.mfe_r for t in winners]),
        ("MAE in R", "All closed", [t.mae_r for t in closed]),
        ("MAE in R", "Losers only", [t.mae_r for t in losers]),
    ):
        if not attr:
            continue
        excursions.append({
            "label": name, "cohort": cohort, "n": len(attr),
            "p10": _pctl(attr, 0.10), "p25": _pctl(attr, 0.25), "median": statistics.median(attr),
            "mean": statistics.fmean(attr), "p75": _pctl(attr, 0.75), "p90": _pctl(attr, 0.90),
        })

    # ---- 5.x Per-symbol summary -------------------------------------------
    by_sym: dict[str, list["PullbackTrade"]] = {}
    for t in closed:
        by_sym.setdefault(t.symbol, []).append(t)
    symbols: list[dict[str, Any]] = []
    for sym, ts in by_sym.items():
        nets = [float(t.net_pct) for t in ts]
        symbols.append({
            "symbol": sym, "n": len(ts), "wins": sum(1 for v in nets if v > 0),
            "win_rate": sum(1 for v in nets if v > 0) / len(nets) * 100.0,
            "avg_net": statistics.fmean(nets),
            "avg_r": statistics.fmean(float(t.r_multiple or 0.0) for t in ts),
            "pnl": sum(capital * v / 100.0 for v in nets),
            "first": min(t.entry_session for t in ts), "last": max(t.entry_session for t in ts),
        })
    symbols.sort(key=lambda r: -r["pnl"])

    # ---- KPI block ---------------------------------------------------------
    kpi = dict(_row_from_trades("V2", base_trades))
    kpi.update(_risk_stats([float(t.net_pct) for t in closed]))
    kpi["streaks"] = _streaks(closed)
    kpi["pf_payoff"] = kpi.get("payoff", 0.0)
    kpi["total_pnl"] = sum(capital * float(t.net_pct) / 100.0 for t in closed)
    kpi["avg_pnl"] = kpi["total_pnl"] / len(closed) if closed else 0.0
    kpi["portfolio"] = portfolio_curves(base_trades, capital)
    kpi["worst_net"] = min((float(t.net_pct) for t in closed), default=0.0)
    kpi["best_net"] = max((float(t.net_pct) for t in closed), default=0.0)
    kpi["avg_risk_pct"] = statistics.fmean(t.risk_pct for t in closed) if closed else 0.0
    kpi["loss_gt5_pct"] = (sum(1 for t in closed if float(t.net_pct) <= -5.0) / len(closed) * 100.0) if closed else 0.0
    kpi["median_hold"] = statistics.median(t.sessions_held for t in closed) if closed else 0

    say(f"  study: {len(waterfall)} waterfall + {len(ablation)} ablation + "
        f"{len(tp_rows)} TP + {len(sl_rows)} SL + {len(run_rows)} runner + "
        f"{sum(len(v) for v in thresholds.values())} threshold sweeps")

    return {
        "kpi": kpi,
        "waterfall": waterfall,
        "ablation": ablation,
        "tp_sweep": tp_rows,
        "sl_sweep": sl_rows,
        "runner_sweep": run_rows,
        "slices": slices,
        "thresholds": thresholds,
        "temporal": temporal,
        "horizons": horizons,
        "excursions": excursions,
        "symbols": symbols,
    }

# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="5-Phase Breakout + 2-3 Candle Pullback Backtest")
    ap.add_argument("--data-dir", type=str, default="", help="Directory of per-symbol daily CSVs (eod2)")
    ap.add_argument("--symbols", type=str, default="", help="Comma-separated symbols (yfinance/Dhan fetch)")
    ap.add_argument("--preset", type=str, default=DEFAULT_PRESET, choices=list(PRESET_CHOICES))
    ap.add_argument("--entry-mode", type=str, default="preset", choices=["preset", "turn", "dip", "high_break"])
    ap.add_argument("--entry-bars", type=str, default="", help="e.g. 2,3")
    ap.add_argument("--breakout-low-buffer-atr", type=float, default=None,
                    help="When holding the breakout low, permit the pullback low this many ATR below it")
    ap.add_argument("--no-hold-breakout-low", dest="hold_breakout_low", action="store_false", default=None,
                    help="Disable the breakout-candle-low structure floor")
    ap.add_argument("--require-52w", dest="require_52w", action="store_true", default=None,
                    help="Weekly V2 pillar: require true-52W proximity at the breakout")
    ap.add_argument("--no-require-52w", dest="require_52w", action="store_false",
                    help="Disable the true-52W pillar")
    ap.add_argument("--min-breadth-pct", type=float, default=None,
                    help="Weekly V2 pillar: min entry-session market breadth %% >EMA50 (0 = off)")
    ap.add_argument("--start", type=str, default="2021-01-01")
    ap.add_argument("--end", type=str, default="")
    ap.add_argument("--capital", type=float, default=DEFAULT_CAPITAL)
    ap.add_argument("--csv-out", type=str, default="")
    ap.add_argument("--pdf-out", type=str, default="")
    ap.add_argument("--compare-matrix", action="store_true")
    ap.add_argument("--full-study", action="store_true",
                    help="Run the full optimization study (waterfall, TP/SL/runner sweeps, "
                         "threshold sweeps, slices, portfolio curves) and render it in the PDF")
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
    if args.breakout_low_buffer_atr is not None:
        params.breakout_low_buffer_atr = float(args.breakout_low_buffer_atr)
    if args.hold_breakout_low is not None:
        params.hold_breakout_low = bool(args.hold_breakout_low)
    if args.require_52w is not None:
        params.require_52w = bool(args.require_52w)
    if args.min_breadth_pct is not None:
        params.min_market_breadth_pct = float(args.min_breadth_pct)
    start_date = date.fromisoformat(args.start) if args.start else None

    loaded: list[tuple[str, pd.DataFrame, list[BreakoutEvent]]] = []
    # Every scanned frame (with or without breakouts) — the breadth map must
    # be built over the full scanned universe, not just breakout symbols
    # (which are selected to be above EMA50 and would inflate breadth).
    breadth_frames: dict[str, pd.DataFrame] = {}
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
            df = load_daily_csv(p, since=ANCHOR_HISTORY_FLOOR, until=args.end or None)
            if df is None or len(df) < 200:
                continue
            breadth_frames[sym] = df
            evs, trs = backtest_symbol_pullback(sym, df, params, start_date, args.capital)
            if evs:
                all_events.extend(evs)
                loaded.append((sym, df, evs))
            all_trades.extend(trs)
    elif args.symbols:
        syms = [s.strip().upper().replace(".NS", "") for s in args.symbols.split(",") if s.strip()]
        print(f"Fetching {len(syms)} symbols via Dhan/yfinance ...")
        for sym in syms:
            df = fetch_yfinance_daily(sym, ANCHOR_HISTORY_FLOOR, args.end or None)
            if df is None or len(df) < 200:
                print(f"  {sym}: no data")
                continue
            breadth_frames[sym] = df
            evs, trs = backtest_symbol_pullback(sym, df, params, start_date, args.capital)
            if evs:
                all_events.extend(evs)
                loaded.append((sym, df, evs))
            all_trades.extend(trs)
            print(f"  {sym}: {len(evs)} breakouts, {len(trs)} pullback trades")
    else:
        ap.error("Provide --data-dir or --symbols")

    # Second pass for the breadth pillar: the per-symbol first pass above
    # cannot know entry-session breadth yet. Re-evaluate every loaded cycle
    # with the causal universe map (only when the gate is on; presets with
    # the gate off keep their first-pass trades bit-for-bit).
    if params.min_market_breadth_pct > 0 and loaded:
        universe = breadth_frames or {sym: df for sym, df, _evs in loaded}
        feats_by_sym = {
            sym: causal_daily_features(
                _norm_cols(df).sort_values("Date").reset_index(drop=True)
                if "Date" in _norm_cols(df).columns else df)
            for sym, df in universe.items()
        }
        breadth_map = compute_universe_breadth_from_feats(feats_by_sym)
        print(f"Market breadth map: {len(breadth_map)} sessions "
              f"(gate >= {params.min_market_breadth_pct:.1f}% >EMA50)")
        if breadth_map:
            all_trades = []
            for sym, _df, evs in loaded:
                for ev in evs:
                    tr = evaluate_pullback_event(ev, feats_by_sym[sym], params,
                                                 capital=args.capital,
                                                 market_breadth_map=breadth_map)
                    if tr is not None:
                        all_trades.append(tr)
        else:
            print("  WARNING: breadth map empty (<30 symbols/session) - gate fails open")

    print_report(params, len(loaded), len(all_events), all_trades, show_trades=args.show_trades)

    if args.explain:
        for sym, df, evs in loaded:
            if sym.upper() == args.explain.upper().replace(".NS", ""):
                run_explain_symbol(sym, df, params, start_date)
                break
        else:
            print(f"Explain: {args.explain} not in loaded set")

    grids: dict[str, Any] = {}
    study: dict[str, Any] = {}
    if args.full_study and loaded and all_trades:
        print("\nRunning full optimization study (waterfall, sweeps, slices) ...")
        feats_map = {sym: causal_daily_features(df) for sym, df, _ in loaded}
        study = build_study(loaded, feats_map, params, all_trades, capital=args.capital)
        grids = {"ablation": study.get("ablation", []),
                 "waterfall": study.get("waterfall", [])}
        kpi = study.get("kpi", {})
        pf = kpi.get("portfolio", {})
        if kpi.get("n_closed"):
            print(f"  V2: n={kpi['n_closed']} win={kpi['win_rate']:.1f}% exp={kpi['expectancy_net']:+.2f}% "
                  f"({kpi['expectancy_r']:+.2f}R) PF={kpi['profit_factor']:.2f} "
                  f"1R={kpi['avg_risk_pct']:.2f}% t={kpi.get('tstat', 0):.2f}")
            print(f"  Equal-slot (5x1L): Rs {pf.get('equal_final', 0):,.0f} "
                  f"(CAGR {pf.get('equal_cagr', 0):+.1f}%, DD {pf.get('equal_dd', 0):.1f}%) | "
                  f"Risk-sized 1.25%R: Rs {pf.get('risk_final', 0):,.0f} "
                  f"(CAGR {pf.get('risk_cagr', 0):+.1f}%, DD {pf.get('risk_dd', 0):.1f}%)")
    elif args.compare_matrix and loaded:
        grids["ablation"] = run_comparison_matrix(loaded, params)

    summary_meta = {"n_symbols": len(loaded), "n_events": len(all_events)}
    if args.csv_out and all_trades:
        out_path = export_trades_csv(all_trades, Path(args.csv_out), asdict(params), summary_meta,
                                     grids, study=study)
        print(f"Wrote {len(all_trades)} trades -> {out_path}")
    elif args.csv_out:
        print("No trades to write (empty CSV not created)")

    if not args.no_pdf and args.pdf_out and all_trades:
        from pullback_5phase_pdf import build_pullback_pdf
        pdf_path = build_pullback_pdf(
            trades_to_dataframe(all_trades), args.pdf_out,
            params_meta=asdict(params), summary_meta=summary_meta,
            optimization_grids=grids, capital=args.capital, study=study,
        )
        print(f"Generated PDF report -> {pdf_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
