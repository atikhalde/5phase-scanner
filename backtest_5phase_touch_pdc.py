#!/usr/bin/env python3
"""
5-Phase Breakout + EMA9/EMA15 Touch + PDC Pullback Backtest.

A faithful port of atikhalde/flag-and-pole's
``scripts/backtest_gap_touch_pdc.py`` (workflow
``backtest_gap_touch_pdc.yml``) with exactly ONE change: the signal day.

    flag-and-pole (gap_touch_pdc)          this engine (5phase_touch_pdc)
    ------------------------------------   ----------------------------------
    Rule 2  Gap-up open in [5%, 7%]        Phase1 Anchor: every 90d+ level
            Mon/Wed only                          breakout -- close clears the
                                                  deepest 90d+ high that held
                                                  (no CLOSE) for 90d
    Rule 3  Close gain >= +5%              Phase2 Dry90(prev bar) >= 8
                                           Phase3 Close > Anchor + VolRatio > 1.5
                                                  + Close > EMA50
    signal close > ₹100                    signal close > ₹100 (kept, configurable)

Everything downstream of the signal day is IDENTICAL to the gap engine
(``src/gap_backtester.py`` semantics, ``backtest_gap_touch_pdc.py`` variant):

    Rule 4  TOUCH : within ``max_wait_days`` sessions after the signal
                    (default 10 bars), the first candle whose Low pierces
                    BOTH EMA9 and EMA15 (``Low <= EMA * (1 + tol)`` for both;
                    tol default 0).
    Rule 5  PDC   : the NEXT candle after the touch (touch+1, still inside the
                    wait window) must close ABOVE EMA9 AND ABOVE the touch
                    candle's close (prior-day close, "PDC").
                    Entry fills at that candle's close. If the touch candle
                    has no next candle inside the window — or the next candle
                    fails the PDC test — the signal is discarded; later touch
                    candles inside the same window are NOT retried (parity
                    with backtest_gap_touch_pdc.py).
    Rule 6  ENTRY price band ₹100–2000 (0 disables a side).
    Rule 7  SL    : min Low from signal+1 .. entry, minus 0.02% buffer,
                    floored to the 0.05 NSE tick (strictly below swing low).
    Risk band     : initial risk (entry→SL) must sit in [5%, 12%] by default
                    (the touch_pdc script's effective opt_* fallbacks; pass
                    --min-risk-pct 3 --max-risk-pct 25 for the production
                    gap_backtester band).
    Rules 8-9     : SL stays static while candles close above EMA9; the first
                    close below EMA9 re-anchors the SL just below that
                    candle's low (monotonic — never widens); exit when the
                    active SL is hit (gap-through opens fill at the open;
                    SL is checked BEFORE the trail move on the same candle).
    Rule 10       : time exit at the close of session ``max_hold_days``
                    (default 5, the touch_pdc opt fallback; pass 15 for the
                    production gap_backtester cap).
    Costs         : gross returns per trade; summary also reports net of a
                    0.25% NSE round-trip cost (flag-and-pole parity).

Zero-look-ahead guarantees (inherited from gap_backtester.py):
  - EMA9/EMA15/EMA50 and VolRatio are causal (bar t uses only bars <= t).
  - Phase 1-3 uses scanner.py's ``_is_phase3_breakout_bar`` on
    ``prepare_df`` output — the exact checks behind this repo's live
    "Breakout Today" alert, including Dry90 read on the PREVIOUS bar.
  - The entry decision uses only data known at the PDC candle's close.
  - SL/trail checks start the session AFTER the entry fill.
  - Optional Phase-4a rally gate (--require-rally-by-entry) is causal:
    rally_high over (breakout+1 .. entry) must exceed breakout_high*1.01
    BY the entry bar. The full 7-day scanner window is never used, so the
    backtest cannot peek past the fill.

What deliberately does NOT carry over from the gap engine:
  - gap band [5%,7%], close-gain >=5% and the Mon/Wed weekday gate were
    gap-day phenomena; a 5-phase breakout is not a Monday/Wednesday effect.
    (--allowed-breakout-dows can re-impose a weekday gate if wanted.)
  - market-cap filter (flag-and-pole src/market_cap.py) — not ported; this
    repo has no market-cap source. Price bands above still apply.

Outputs (mirrors the flag-and-pole workflow artifacts):
  - trades CSV (one row per trade, incl. forward returns at 3/5/10/15d after
    entry and capped hold-cap replays at 3/5/10/15/30/50/60d)
  - ``<stem>.meta.json`` (params + summary + funnel + sweep for the workflow)
  - full multi-page PDF optimization report: KPI summary, signal funnel,
    3/5/10/15d forward-return study (wait/rally splits), hold-cap sweep,
    factor slices (wait, rally, risk, breakout volume, Dry90, anchor
    extension, entry price, entry volume), true re-run parameter sweep
    (wait window / rally gate / both-EMA rule), equity + drawdown, trade
    register, and a winners/losers chart gallery when data is retained
  - touch/horizon markdown report (output/backtest/..._horizon_report.md)

Universe: by default the SAME full NSE EQ universe as the live scanner
(full_scanner.load_full_eq_symbols: live EQUITY_L -> cache -> Dhan security
map -> Nifty500). With --data-dir and no --symbols, only CSVs in that
universe are scanned; --symbols overrides, --universe nifty500 opts out.

Usage:
    # eod2 daily CSV directory (used by the GitHub workflow; universe-filtered)
    python backtest_5phase_touch_pdc.py --data-dir /tmp/eod2_data/daily --years 5
    # explicit signal window (history is always loaded from
    # scanner.ANCHOR_HISTORY_FLOOR (2019-06-01), so the uncapped Phase-1
    # anchor sees the same depth as pullback_5phase and every other backtest)
    python backtest_5phase_touch_pdc.py --data-dir ./daily --start 2021-01-01
    # a few symbols via Dhan/yfinance dual API
    python backtest_5phase_touch_pdc.py --symbols RELIANCE,TCS --years 5
    # full-universe yfinance batch (slow; the workflow prefers --data-dir)
    python backtest_5phase_touch_pdc.py --years 5 --universe fulleq
    # with the causal Phase-4a rally gate
    python backtest_5phase_touch_pdc.py --data-dir ./daily --require-rally-by-entry
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from dataclasses import asdict, dataclass, fields, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scanner import ANCHOR_HISTORY_FLOOR, _is_phase3_breakout_bar, prepare_df  # noqa: E402

logger = logging.getLogger("backtest_5phase_touch_pdc")

# Horizon study: close-to-close forward returns (buy-and-hold marks) at
# 3/5/10/15 sessions after entry, plus capped replays of the strategy itself
# with the time exit forced at each horizon (hold-cap optimization).
FORWARD_HORIZONS: Tuple[int, ...] = (3, 5, 10, 15, 30, 50)
HOLD_CAP_HORIZONS: Tuple[int, ...] = (3, 5, 10, 15, 30, 50, 60)
PAGE_HORIZONS: Tuple[int, ...] = (3, 5, 10, 15)

# (The old window-relative warmup constant was removed: with the Phase-1
# anchor age uncapped (min 90d, no max), history depth IS the effective
# anchor-age bound, so the loader uses the shared scanner.ANCHOR_HISTORY_FLOOR
# — identical to pullback_5phase — instead of a window-relative warmup.)


# --------------------------------------------------------------------------- #
#  Parameters & trade record
# --------------------------------------------------------------------------- #
@dataclass
class TouchPdcParams:
    """Every rule knob of the 5-phase touch+PDC engine (defaults = the
    effective defaults of flag-and-pole's backtest_gap_touch_pdc.py)."""
    preset_name: str = "default"

    # Stage-1: 5-phase Phase1+2+3 breakout (scanner.py parity)
    dry_thresh: int = 8
    max_dry90: Optional[int] = None     # reject breakouts with Dry90 above this (edge preset: 30)
    min_dry90: Optional[int] = None     # reject breakouts with Dry90 below this (edge preset: 10)
    vol_break: float = 1.5
    require_rally_by_entry: bool = False  # causal Phase-4a gate (see module doc)
    rally_mult: float = 1.01
    allowed_breakout_dows: Tuple[str, ...] = ()  # () = every weekday

    # Rule 4: EMA touch inside the wait window
    ema_fast: int = 9
    ema_slow: int = 15
    max_wait_days: int = 10
    ema_touch_tolerance_pct: float = 0.0
    require_both_ema_touch: bool = True
    min_wait_days: int = 0             # reject entries whose breakout->entry wait < this
    trail_mode: str = "ema9"           # "ema9" | "ema15" | "none" (trail re-anchor EMA)

    # Rule 6/7: entry band, stop and risk band
    min_entry_price: float = 100.0
    max_entry_price: float = 2000.0
    min_signal_price: float = 100.0  # breakout-day close must exceed this (0 = off)
    min_price: float = 0.0           # signal-day close universe band (0 = off)
    max_price: float = 0.0           # 0 = no ceiling
    sl_buffer_pct: float = 0.02
    min_risk_pct: float = 5.0        # touch_pdc opt fallback (production gap: 3.0)
    max_risk_pct: float = 12.0       # touch_pdc opt fallback (production gap: 25.0)

    # Rule 10 + costs
    max_hold_days: int = 5           # touch_pdc opt fallback (production gap: 15)
    round_trip_cost_pct: float = 0.25

    # Entry-quality gates (validated by the 2026 optimization/validation study)
    min_entry_vol_ratio: float = 0.0   # reject entries whose entry-bar VolRatio < this (0 = off; edge: 0.5)
    require_bull_regime: bool = False  # reject entries when the market index is not bullish (see regime_index_csv)
    regime_index_csv: str = ""          # path to a daily index CSV (Date,Close) used by require_bull_regime


PRESET_CHOICES = ("default", "edge")


def params_from_preset(preset: str = "edge") -> TouchPdcParams:
    """Named parameter presets.

    ``default``: the flag-and-pole touch_pdc behaviour (both-EMA touch,
    wait<=10, swing SL -0.02%, EMA9 trail, 5d hold, risk 5-12%).

    ``edge`` (the CLI and workflow default): winner of ``optimize_5phase_touch_pdc.py`` (183 configurations;
    the only family positive on BOTH IS (<2024) and OOS (>=2024) halves with
    n>=60), refined by ``optimize_5phase_edge_risk.py`` (winner-trait +
    reduced-risk study). Either-EMA (EMA9-or-EMA15) touch, causal
    rally-by-entry gate, entry wait restricted to 9-10 bars, Dry90 10-30,
    risk band 5-11%, wide swing-low SL (-0.5% initial buffer; trail
    disabled so the trail re-anchor buffer never applies), no EMA trail,
    10-session hold. 5Y full-universe validation (b511_dry90_le30):
    86 closed, +3.87% avg net, PF 2.61 (IS +5.30% / OOS +2.73%).
    Selected on 2021-2026 data — expect shrinkage; confirm on fresh data.
    """
    name = str(preset or "edge").strip().lower()
    if name == "default":
        return TouchPdcParams(preset_name="default")
    if name == "edge":
        return TouchPdcParams(
            preset_name="edge",
            require_both_ema_touch=False,
            require_rally_by_entry=True,
            min_wait_days=9,
            max_wait_days=10,
            max_dry90=30,
            min_dry90=10,
            min_risk_pct=5.0,
            max_risk_pct=11.0,
            sl_buffer_pct=0.5,
            trail_mode="none",
            max_hold_days=10,
            # Entry-quality gate validated by the 2026 optimization/validation
            # study: entry-bar VolRatio >= 0.5 is the only threshold that improves
            # both IS and OOS on every sample (OPT1 PF 3.16->4.70, OPT3 3.55->5.13).
            min_entry_vol_ratio=0.5,
        )
    raise ValueError(f"Unknown preset {preset!r} (expected {PRESET_CHOICES})")


@dataclass
class FivePhaseTouchPdcTrade:
    symbol: str
    company_name: str

    # Stage-1: 5-phase breakout (replaces gap day)
    breakout_date: str
    anchor_date: str
    anchor_high: float
    days_since: int                  # breakout bar - anchor bar (deepest 90d+ level cleared; >= 90)
    dry90: int                       # Dry90 on the bar BEFORE the breakout
    dry30: int
    vol_break: float                 # VolRatio on the breakout bar (> 1.5)
    breakout_close: float
    breakout_high: float
    breakout_low: float
    brk_day_open_pct: float          # open gain vs prev close (info only, no gate)
    brk_day_close_pct: float         # close gain vs prev close (info only, no gate)
    close_vs_anchor_pct: float       # (breakout_close / anchor_high - 1) * 100

    # Rule 4/5: touch + PDC entry
    touch_date: str
    touch_ema: str                   # "EMA9/EMA15" | "EMA9" | "EMA15"
    bounce_date: str                 # PDC candle (== entry_date)
    wait_days: int                   # sessions breakout -> entry
    rally_by_entry: bool             # max High (brk+1..entry) > brk_high * 1.01
    rally_high_by_entry: float
    touch_vol_ratio: Optional[float]
    entry_vol_ratio: Optional[float]

    # Execution & initial stop
    entry_date: str
    entry_price: float
    swing_low: float                 # min Low, breakout+1 .. entry
    sl_price: float
    risk_pct: float

    # Trail lifecycle
    ema_break_date: str
    sl_move_date: str
    final_sl_price: float
    sl_date: str

    # Exit & performance (gross; net_pct deducts the round-trip cost)
    exit_date: str
    exit_price: float
    outcome: str                     # SL_HIT | EMA_BREAK_EXIT | TIME_EXIT | OPEN
    return_pct: float
    net_pct: float
    r_multiple: float
    max_gain_pct: float              # MFE % while trade open (post-fill bars only)
    hold_days: int

    # Horizon study (see gap_backtester.py for exact semantics)
    fwd_ret_3d: Optional[float] = None
    fwd_ret_5d: Optional[float] = None
    fwd_ret_10d: Optional[float] = None
    fwd_ret_15d: Optional[float] = None
    fwd_ret_30d: Optional[float] = None
    fwd_ret_50d: Optional[float] = None
    capped_ret_3d: Optional[float] = None
    capped_ret_5d: Optional[float] = None
    capped_ret_10d: Optional[float] = None
    capped_ret_15d: Optional[float] = None
    capped_ret_30d: Optional[float] = None
    capped_ret_50d: Optional[float] = None
    capped_ret_60d: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
#  Ported helpers (flag-and-pole src/gap_backtester.py — logic unchanged)
# --------------------------------------------------------------------------- #
def compute_ema_pairs(closes: Any, fast_n: int, slow_n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Causal EMA pair — value at bar t uses only bars <= t."""
    close_s = pd.Series(np.asarray(closes, dtype=float))
    ema_fast = close_s.ewm(span=int(fast_n), adjust=False).mean().to_numpy()
    ema_slow = close_s.ewm(span=int(slow_n), adjust=False).mean().to_numpy()
    return ema_fast, ema_slow


def _floor_tick(price: float) -> float:
    """Floor to the NSE 0.05 tick so a stop stays STRICTLY below its reference."""
    if not np.isfinite(price) or price <= 0:
        return 0.0
    return math.floor(price * 20.0) / 20.0


def _fmt_dt(ts: Any) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def _forward_returns(
    closes: np.ndarray,
    entry_idx: int,
    entry_price: float,
    horizons: Tuple[int, ...] = FORWARD_HORIZONS,
) -> Dict[str, Optional[float]]:
    """Close-to-close return % N sessions after the entry close (buy-and-hold
    mark, exploratory only — never feeds KPIs). None when data ends first."""
    n = len(closes)
    out: Dict[str, Optional[float]] = {}
    for h in horizons:
        k = entry_idx + h
        if k < n and entry_price > 0:
            out[f"fwd_ret_{h}d"] = round((float(closes[k]) / entry_price - 1.0) * 100.0, 2)
        else:
            out[f"fwd_ret_{h}d"] = None
    return out


def _capped_returns(
    opens: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    entry_idx: int,
    entry_price: float,
    sl_init: float,
    ema_fast: np.ndarray,
    sl_buffer_pct: float,
) -> Dict[str, Optional[float]]:
    """The SAME trade (initial swing-low SL + monotonic EMA9 trail) with a
    forced time exit at session N after entry, for N in HOLD_CAP_HORIZONS.
    A horizon already stopped out before N realizes the stop fill; a horizon
    the data cannot reach is None."""
    n = len(closes)
    active_sl = float(sl_init)
    out: Dict[str, Optional[float]] = {}
    horizons = sorted(HOLD_CAP_HORIZONS)
    pending = set(horizons)
    stopped_at: Optional[int] = None
    stopped_price = 0.0

    end_idx = min(n - 1, entry_idx + max(horizons))
    for k in range(entry_idx + 1, end_idx + 1):
        o, l, c = float(opens[k]), float(lows[k]), float(closes[k])
        if o <= active_sl:
            stopped_at, stopped_price = k, o
            break
        if l <= active_sl:
            stopped_at, stopped_price = k, float(active_sl)
            break
        if c < ema_fast[k]:
            new_sl = _floor_tick(l * (1.0 - sl_buffer_pct / 100.0))
            active_sl = max(active_sl, new_sl)
        for h in list(pending):
            if entry_idx + h == k:
                pending.discard(h)
                out[f"capped_ret_{h}d"] = (
                    round((c / entry_price - 1.0) * 100.0, 2) if entry_price > 0 else None
                )

    if stopped_at is not None:
        for h in horizons:
            if (entry_idx + h) >= stopped_at:
                out[f"capped_ret_{h}d"] = (
                    round((stopped_price / entry_price - 1.0) * 100.0, 2) if entry_price > 0 else None
                )
    for h in horizons:
        out.setdefault(f"capped_ret_{h}d", None)
    return out


def _simulate_forward(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    dates_str: List[str],
    entry_idx: int,
    entry_price: float,
    sl_init: float,
    ema_fast: np.ndarray,
    sl_buffer_pct: float,
    max_hold_days: int,
) -> Tuple[Dict[str, Any], int]:
    """Walk the trade forward from entry_idx (fill at that bar's close).

    Conservative same-candle tie-break: the stop is checked BEFORE the
    EMA-break trail move. Returns (sim_dict, exit_bar_idx)."""
    n = len(closes)
    active_sl = float(sl_init)
    ema_break_date = "-"
    sl_move_date = "-"
    max_high = float(entry_price)  # MFE counts only post-fill bars

    last_k = min(n - 1, entry_idx + max_hold_days)
    exit_idx: Optional[int] = None
    exit_price = 0.0
    outcome = ""

    for k in range(entry_idx + 1, last_k + 1):
        o, h, l, c = float(opens[k]), float(highs[k]), float(lows[k]), float(closes[k])
        if h > max_high:
            max_high = h
        if o <= active_sl:  # gap-through stop: honest open fill
            exit_idx, exit_price = k, o
            break
        if l <= active_sl:
            exit_idx, exit_price = k, float(active_sl)
            break
        if c < ema_fast[k]:  # Rule 9: re-anchor SL below the breaking candle
            new_sl = _floor_tick(l * (1.0 - sl_buffer_pct / 100.0))
            active_sl = max(active_sl, new_sl)  # monotonic: never widens
            if ema_break_date == "-":
                ema_break_date = dates_str[k]
            sl_move_date = dates_str[k]

    if exit_idx is None:
        exit_idx = last_k
        exit_price = float(closes[last_k])
        outcome = "TIME_EXIT" if last_k < n - 1 else "OPEN"

    risk_per_share = max(entry_price - sl_init, entry_price * 0.005)  # R floor
    ret_pct = round((exit_price - entry_price) / entry_price * 100.0, 2)
    r_mult = round((exit_price - entry_price) / risk_per_share, 2)
    mfe_pct = round((max_high - entry_price) / entry_price * 100.0, 2)

    if outcome == "":
        outcome = "SL_HIT" if ema_break_date == "-" else "EMA_BREAK_EXIT"

    return {
        "exit_idx": int(exit_idx),
        "exit_price": float(exit_price),
        "outcome": outcome,
        "final_sl": float(active_sl),
        "ema_break_date": ema_break_date,
        "sl_move_date": sl_move_date,
        "ret_pct": ret_pct,
        "r_mult": r_mult,
        "mfe_pct": mfe_pct,
    }, int(exit_idx)


# --------------------------------------------------------------------------- #
#  Frame normalisation (accepts scanner-style Date column AND index-dated)
# --------------------------------------------------------------------------- #
def _norm_cols(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    lower = {str(c).lower(): c for c in d.columns}
    mapping: Dict[str, str] = {}
    for want, variants in [
        ("Date", ["datetime", "timestamp", "date"]),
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


def normalize_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Return a Date/Open/High/Low/Close/Volume frame, sorted, RangeIndex."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    d = _norm_cols(df)
    if "Date" not in d.columns:
        d = d.reset_index().rename(columns={"index": "Date"})
        if "Date" not in d.columns:  # index was named e.g. 'Datetime'
            d = d.rename(columns={d.columns[0]: "Date"})
    keep = [c for c in ["Date", "Open", "High", "Low", "Close", "Volume"] if c in d.columns]
    d = d[keep].copy()
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce")
    d = d.dropna(subset=["Date"])
    if "Volume" not in d.columns:
        d["Volume"] = 0.0
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    d["Volume"] = d["Volume"].fillna(0.0).astype(float)
    d = d[d["Close"] > 0].sort_values("Date")
    d = d[~d["Date"].duplicated(keep="last")].reset_index(drop=True)
    if getattr(d["Date"].dt, "tz", None) is not None:  # pragma: no cover - tz-aware inputs
        d["Date"] = d["Date"].dt.tz_localize(None)
    return d


_DOW_NUMS = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}

# Market-regime gate support: lazily loaded, cached index series + regime map.
# require_bull_regime rejects entries taken on days the market index is not
# bullish (close > EMA200 and 60-day return > +2%). Off by default.
_REGIME_CACHE: Dict[str, Dict[str, str]] = {}


def _load_regime_map(csv_path: str) -> Dict[str, str]:
    """{YYYY-MM-DD: regime} for a daily index CSV (Date,Close), cached."""
    if not csv_path:
        return {}
    if csv_path in _REGIME_CACHE:
        return _REGIME_CACHE[csv_path]
    try:
        idx = pd.read_csv(csv_path)
        idx["Date"] = pd.to_datetime(idx["Date"])
        idx = idx.sort_values("Date").reset_index(drop=True)
        close = idx["Close"].astype(float).to_numpy()
        dates = idx["Date"].dt.strftime("%Y-%m-%d").to_numpy()
        ema200 = pd.Series(close).ewm(span=200, adjust=False).mean().to_numpy()
        ret60 = pd.Series(close).pct_change(60).to_numpy() * 100.0
        out: Dict[str, str] = {}
        for i in range(len(idx)):
            if np.isnan(ema200[i]) or np.isnan(ret60[i]):
                out[str(dates[i])] = "NA"
                continue
            c, e, rr = float(close[i]), float(ema200[i]), float(ret60[i])
            if c > e and rr > 2.0:
                out[str(dates[i])] = "BULLISH"
            elif c < e and rr < -2.0:
                out[str(dates[i])] = "BEARISH"
            else:
                out[str(dates[i])] = "SIDEWAYS"
        _REGIME_CACHE[csv_path] = out
        return out
    except Exception as exc:
        logger.warning("regime index load failed (%s): %s", csv_path, exc)
        _REGIME_CACHE[csv_path] = {}
        return {}


def _dow_set(dows: Iterable[str] | None) -> Optional[set]:
    if not dows:
        return None
    out = {_DOW_NUMS[str(x)[:3].capitalize()] for x in dows if str(x)[:3].capitalize() in _DOW_NUMS}
    return out or None


def _bump(funnel: Optional[Dict[str, int]], key: str) -> None:
    if funnel is not None:
        funnel[key] = funnel.get(key, 0) + 1


# --------------------------------------------------------------------------- #
#  Core engine: one symbol
# --------------------------------------------------------------------------- #
def backtest_symbol_5phase_touch_pdc(
    symbol: str,
    company_name: str,
    df: pd.DataFrame,
    params: TouchPdcParams | None = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    funnel: Optional[Dict[str, int]] = None,
) -> List[FivePhaseTouchPdcTrade]:
    """Zero-look-ahead 5-phase breakout -> EMA touch -> PDC entry walk.

    One trade at a time per symbol (cooldown until exit), exactly like
    flag-and-pole's backtest_symbol_touch_pdc."""
    p = params or TouchPdcParams()
    norm = normalize_daily(df)
    if len(norm) < 200:  # Phase 1 needs i >= 180 plus Dry90/EMA50 warmup
        _bump(funnel, "too_short")
        return []

    prep = prepare_df(norm)
    n = len(prep)
    opens = prep["Open"].to_numpy(dtype=float)
    highs = prep["High"].to_numpy(dtype=float)
    lows = prep["Low"].to_numpy(dtype=float)
    closes = prep["Close"].to_numpy(dtype=float)
    vol_ratio = prep["VolRatio"].to_numpy(dtype=float)
    dates_ts = pd.to_datetime(prep["Date"]).to_numpy()
    dates_str = [_fmt_dt(ts) for ts in dates_ts]

    ema9, ema15 = compute_ema_pairs(closes, p.ema_fast, p.ema_slow)
    if p.trail_mode == "ema9":
        trail_arr = ema9
    elif p.trail_mode == "ema15":
        trail_arr = ema15
    elif p.trail_mode == "none":
        trail_arr = np.full(n, -np.inf)  # close < -inf never true: SL stays static
    else:
        raise ValueError(f"unknown trail_mode {p.trail_mode!r} (ema9|ema15|none)")
    touch_tol = float(p.ema_touch_tolerance_pct) / 100.0

    # Exact prefilter (same trick as pullback_5phase.enumerate_5phase_breakouts):
    # a breakout needs Close > Anchor > max(Close, last 90d), so a bar whose
    # Close does not exceed the prior-90 Close max can never be a breakout.
    last90_close_max = (
        pd.Series(closes).rolling(90, min_periods=90).max().shift(1).to_numpy(dtype=float)
    )

    start_ts = pd.Timestamp(start_date) if start_date else None
    end_ts = pd.Timestamp(end_date) if end_date else None
    allowed_dows = _dow_set(p.allowed_breakout_dows)

    trades: List[FivePhaseTouchPdcTrade] = []
    cooldown_until_idx = -1

    for g in range(180, n):
        if g <= cooldown_until_idx:
            continue
        bar_ts = pd.Timestamp(dates_ts[g])
        if start_ts is not None and bar_ts < start_ts:
            continue
        if end_ts is not None and bar_ts > end_ts:
            break
        if allowed_dows is not None and bar_ts.day_of_week not in allowed_dows:
            continue
        if not np.isnan(last90_close_max[g]) and closes[g] <= last90_close_max[g]:
            continue

        # --- Stage 1: 5-phase Phase1+2+3 breakout (scanner.py parity) ---
        bo = _is_phase3_breakout_bar(prep, g, dry_thresh=p.dry_thresh, vol_break=p.vol_break)
        if bo is None:
            continue
        _bump(funnel, "breakouts")

        if p.max_dry90 is not None:
            _dv = bo.get("dry90")
            if _dv is not None and int(_dv) > int(p.max_dry90):
                _bump(funnel, "dry90_above_max")
                continue
        if p.min_dry90 is not None:
            _dv = bo.get("dry90")
            if _dv is not None and int(_dv) < int(p.min_dry90):
                _bump(funnel, "dry90_below_min")
                continue
        if p.min_price > 0 and closes[g] < p.min_price:
            _bump(funnel, "signal_price_low")
            continue
        if p.max_price > 0 and closes[g] > p.max_price:
            _bump(funnel, "signal_price_high")
            continue
        if p.min_signal_price > 0 and closes[g] <= p.min_signal_price:
            _bump(funnel, "signal_le_min_price")
            continue

        prev_c = float(closes[g - 1])
        if prev_c <= 0 or opens[g] <= 0:
            continue

        # --- Rule 4: first touch of EMA9 and EMA15 (both by default) ---
        window_end = min(n - 1, g + max(1, int(p.max_wait_days)))
        touch_idx: Optional[int] = None
        touch_ema = ""
        for j in range(g + 1, window_end + 1):
            hit9 = bool(lows[j] <= ema9[j] * (1.0 + touch_tol))
            hit15 = bool(lows[j] <= ema15[j] * (1.0 + touch_tol))
            hit = (hit9 and hit15) if p.require_both_ema_touch else (hit9 or hit15)
            if hit:
                touch_idx = j
                touch_ema = "EMA9/EMA15" if (hit9 and hit15) else ("EMA9" if hit9 else "EMA15")
                break
        if touch_idx is None:
            _bump(funnel, "no_touch")
            continue
        _bump(funnel, "touch")

        # --- Rule 5 (PDC): NEXT candle closes above EMA9 and above PDC ---
        entry_idx = touch_idx + 1
        if entry_idx > window_end or entry_idx >= n:
            _bump(funnel, "touch_no_room_for_pdc")
            continue
        pdc = float(closes[touch_idx])
        if not (closes[entry_idx] > ema9[entry_idx] and closes[entry_idx] > pdc):
            _bump(funnel, "pdc_fail")
            continue
        _bump(funnel, "pdc_pass")

        # --- Entry-quality gate: entry-bar volume ratio (validated: >= 0.5) ---
        _entry_vr = float(vol_ratio[entry_idx]) if entry_idx < len(vol_ratio) else float("nan")
        entry_vol_ratio = round(_entry_vr, 3) if math.isfinite(_entry_vr) else None
        if p.min_entry_vol_ratio > 0.0 and (
            entry_vol_ratio is None or entry_vol_ratio < float(p.min_entry_vol_ratio)
        ):
            _bump(funnel, "entry_vol_below_min")
            continue

        # --- Optional market-regime gate (off by default; needs regime_index_csv) ---
        if p.require_bull_regime:
            _regime_map = _load_regime_map(str(p.regime_index_csv))
            _entry_date_str = dates_str[entry_idx]
            if _regime_map and _entry_date_str in _regime_map and _regime_map[_entry_date_str] != "BULLISH":
                _bump(funnel, "regime_not_bull")
                continue

        # Optional minimum-wait filter (edge preset: late touches only)
        if int(p.min_wait_days) > 0 and (entry_idx - g) < int(p.min_wait_days):
            _bump(funnel, "wait_below_min")
            continue

        # --- Optional causal Phase-4a rally gate ---
        rally_high_by_entry = float(np.max(highs[g + 1 : entry_idx + 1])) if entry_idx > g else 0.0
        rally_by_entry = bool(rally_high_by_entry > float(highs[g]) * float(p.rally_mult))
        if p.require_rally_by_entry and not rally_by_entry:
            _bump(funnel, "rally_fail")
            continue

        entry_price = float(closes[entry_idx])
        if entry_price <= 0:
            _bump(funnel, "bad_entry")
            continue
        if p.min_entry_price > 0 and entry_price < p.min_entry_price:
            _bump(funnel, "entry_price_low")
            continue
        if p.max_entry_price > 0 and entry_price > p.max_entry_price:
            _bump(funnel, "entry_price_high")
            continue

        swing_low = float(np.min(lows[g + 1 : entry_idx + 1]))
        sl_price = _floor_tick(swing_low * (1.0 - float(p.sl_buffer_pct) / 100.0))
        if sl_price <= 0 or sl_price >= entry_price:
            _bump(funnel, "bad_sl")
            continue

        risk_pct = (entry_price - sl_price) / entry_price * 100.0
        if p.min_risk_pct > 0 and risk_pct < p.min_risk_pct:
            _bump(funnel, "risk_below_min")
            continue
        if p.max_risk_pct > 0 and risk_pct > p.max_risk_pct:
            _bump(funnel, "risk_above_max")
            continue

        sim, exit_idx = _simulate_forward(
            opens=opens,
            highs=highs,
            lows=lows,
            closes=closes,
            dates_str=dates_str,
            entry_idx=entry_idx,
            entry_price=entry_price,
            sl_init=sl_price,
            ema_fast=trail_arr,
            sl_buffer_pct=float(p.sl_buffer_pct),
            max_hold_days=int(p.max_hold_days),
        )

        fwd = _forward_returns(closes, entry_idx, entry_price)
        fwd_page = _forward_returns(closes, entry_idx, entry_price, horizons=PAGE_HORIZONS)
        capped = _capped_returns(
            opens, lows, closes, entry_idx, entry_price, sl_price, trail_arr, float(p.sl_buffer_pct)
        )
        sl_date = (
            dates_str[exit_idx] if sim["outcome"] in ("SL_HIT", "EMA_BREAK_EXIT") else "-"
        )

        def _vr(idx: int) -> Optional[float]:
            v = float(vol_ratio[idx]) if idx < len(vol_ratio) else float("nan")
            return round(v, 3) if math.isfinite(v) else None

        trades.append(
            FivePhaseTouchPdcTrade(
                symbol=symbol,
                company_name=company_name,
                breakout_date=dates_str[g],
                anchor_date=_fmt_dt(bo["anchor_date"]),
                anchor_high=round(float(bo["anchor_high"]), 2),
                days_since=int(bo["days_since"]),
                dry90=int(bo["dry90"]),
                dry30=int(bo["dry30"]),
                vol_break=round(float(bo["vol_break"]), 2),
                breakout_close=round(float(closes[g]), 2),
                breakout_high=round(float(highs[g]), 2),
                breakout_low=round(float(lows[g]), 2),
                brk_day_open_pct=round((float(opens[g]) / prev_c - 1.0) * 100.0, 2),
                brk_day_close_pct=round((float(closes[g]) / prev_c - 1.0) * 100.0, 2),
                close_vs_anchor_pct=round(
                    (float(closes[g]) / float(bo["anchor_high"]) - 1.0) * 100.0, 2
                ),
                touch_date=dates_str[touch_idx],
                touch_ema=touch_ema,
                bounce_date=dates_str[entry_idx],
                wait_days=int(entry_idx - g),
                rally_by_entry=rally_by_entry,
                rally_high_by_entry=round(rally_high_by_entry, 2),
                touch_vol_ratio=_vr(touch_idx),
                entry_vol_ratio=_vr(entry_idx),
                entry_date=dates_str[entry_idx],
                entry_price=round(entry_price, 2),
                swing_low=round(swing_low, 2),
                sl_price=round(sl_price, 2),
                risk_pct=round(risk_pct, 2),
                ema_break_date=sim["ema_break_date"],
                sl_move_date=sim["sl_move_date"],
                final_sl_price=round(float(sim["final_sl"]), 2),
                sl_date=sl_date,
                exit_date=dates_str[exit_idx],
                exit_price=round(float(sim["exit_price"]), 2),
                outcome=str(sim["outcome"]),
                return_pct=float(sim["ret_pct"]),
                net_pct=round(float(sim["ret_pct"]) - float(p.round_trip_cost_pct), 2),
                r_multiple=float(sim["r_mult"]),
                max_gain_pct=float(sim["mfe_pct"]),
                hold_days=int(exit_idx - entry_idx),
                fwd_ret_3d=fwd_page.get("fwd_ret_3d"),
                fwd_ret_5d=fwd_page.get("fwd_ret_5d", fwd.get("fwd_ret_5d")),
                fwd_ret_10d=fwd_page.get("fwd_ret_10d"),
                fwd_ret_15d=fwd_page.get("fwd_ret_15d", fwd.get("fwd_ret_15d")),
                fwd_ret_30d=fwd.get("fwd_ret_30d"),
                fwd_ret_50d=fwd.get("fwd_ret_50d"),
                capped_ret_3d=capped.get("capped_ret_3d"),
                capped_ret_5d=capped.get("capped_ret_5d"),
                capped_ret_10d=capped.get("capped_ret_10d"),
                capped_ret_15d=capped.get("capped_ret_15d"),
                capped_ret_30d=capped.get("capped_ret_30d"),
                capped_ret_50d=capped.get("capped_ret_50d"),
                capped_ret_60d=capped.get("capped_ret_60d"),
            )
        )
        _bump(funnel, "trades")
        cooldown_until_idx = exit_idx  # one trade at a time per symbol

    return trades


# --------------------------------------------------------------------------- #
#  Summary (ported from flag-and-pole compute_gap_summary, adapted)
# --------------------------------------------------------------------------- #
def compute_summary(
    trades: List[FivePhaseTouchPdcTrade],
    round_trip_cost_pct: float = 0.25,
) -> Dict[str, Any]:
    total = len(trades)
    empty = {
        "total_trades": 0, "closed_trades": 0, "open_trades": 0,
        "sl_hits": 0, "ema_break_exits": 0, "time_exits": 0,
        "win_rate_pct": 0.0, "sl_rate_pct": 0.0, "ema_break_rate_pct": 0.0,
        "time_exit_rate_pct": 0.0, "avg_return_pct": 0.0, "median_return_pct": 0.0,
        "avg_r_multiple": 0.0, "avg_win_pct": 0.0, "avg_loss_pct": 0.0,
        "profit_factor": 0.0, "avg_mfe_pct": 0.0, "gapped_exits": 0, "gapped_pct": 0.0,
        "mfe10_touched": 0, "mfe10_kept": 0, "avg_hold_days": 0.0, "avg_wait_days": 0.0,
        "max_drawdown_pct": 0.0, "final_equity_1l": 100000.0, "net_compounded_pct": 0.0,
        "cost_pct_assumed": round_trip_cost_pct, "net_avg_return_pct": 0.0,
        "net_profit_factor": 0.0, "net_final_equity_1l": 100000.0,
        "net_after_cost_compounded_pct": 0.0, "net_max_drawdown_pct": 0.0,
        "risk_parity_equity_1l": 100000.0, "risk_parity_max_dd_pct": 0.0,
        "closed_win_rate_pct": 0.0, "closed_avg_return_pct": 0.0,
        "closed_net_avg_return_pct": 0.0, "closed_profit_factor": 0.0,
        "closed_net_profit_factor": 0.0,
        "by_year": {}, "by_month": {}, "equity_curve": [],
    }
    if total == 0:
        return empty

    ordered = sorted(trades, key=lambda x: (x.entry_date, x.symbol))
    rets = np.array([t.return_pct for t in ordered], dtype=float)
    net_rets = rets - float(round_trip_cost_pct)
    rs = np.array([t.r_multiple for t in ordered], dtype=float)
    mfes = np.array([t.max_gain_pct for t in ordered], dtype=float)
    holds = np.array([t.hold_days for t in ordered], dtype=float)
    waits = np.array([t.wait_days for t in ordered], dtype=float)

    gapped = sum(1 for t in ordered if t.exit_price < t.final_sl_price - 1e-9)
    mfe10_touched = int(np.sum(mfes >= 10.0))
    mfe10_kept = int(np.sum((mfes >= 10.0) & (rets >= 10.0)))

    sl_hits = sum(1 for t in ordered if t.outcome == "SL_HIT")
    ema_breaks = sum(1 for t in ordered if t.outcome == "EMA_BREAK_EXIT")
    time_exits = sum(1 for t in ordered if t.outcome == "TIME_EXIT")
    open_cnt = sum(1 for t in ordered if t.outcome == "OPEN")
    closed_cnt = total - open_cnt

    def _pf(arr: np.ndarray) -> float:
        return _profit_factor(arr)

    wins = rets[rets > 0]
    closed_mask = np.array([t.outcome != "OPEN" for t in ordered], dtype=bool)
    closed_rets = rets[closed_mask]
    closed_net = net_rets[closed_mask]

    equity = peak = 100000.0
    max_dd = 0.0
    net_eq = net_pk = 100000.0
    net_mdd = 0.0
    rp_eq = rp_pk = 100000.0
    rp_mdd = 0.0
    eq_curve: List[List[Any]] = []
    for t, nr in zip(ordered, net_rets):
        equity *= (1.0 + 0.10 * (t.return_pct / 100.0))  # fixed 10% allocation
        peak = max(peak, equity)
        dd = (equity / peak - 1.0) * 100.0
        max_dd = min(max_dd, dd)
        eq_curve.append([t.exit_date, round(equity, 2), round(dd, 2)])

        net_eq *= (1.0 + 0.10 * (float(nr) / 100.0))
        net_pk = max(net_pk, net_eq)
        net_mdd = min(net_mdd, (net_eq / net_pk - 1.0) * 100.0)

        risk_frac = max(t.risk_pct / 100.0, 0.01)  # 1% risk parity, 25% cap
        rp_alloc = min(0.25, 0.01 / risk_frac)
        rp_eq *= (1.0 + rp_alloc * (t.return_pct / 100.0))
        rp_pk = max(rp_pk, rp_eq)
        rp_mdd = min(rp_mdd, (rp_eq / rp_pk - 1.0) * 100.0)

    by_year: Dict[str, Dict[str, Any]] = {}
    for t in ordered:
        yr = t.entry_date[:4]
        by_year.setdefault(yr, {"rets": [], "wins": 0})
        by_year[yr]["rets"].append(t.return_pct)
        if t.return_pct > 0:
            by_year[yr]["wins"] += 1
    by_year_clean: Dict[str, Dict[str, Any]] = {}
    for yr in sorted(by_year):
        arr = np.array(by_year[yr]["rets"], dtype=float)
        by_year_clean[yr] = {
            "count": int(len(arr)),
            "win_rate_pct": round(float(np.mean(arr > 0) * 100.0), 1),
            "avg_return_pct": round(float(np.mean(arr)), 2),
            "profit_factor": _pf(arr),
        }

    by_month: Dict[str, Dict[str, Any]] = {}
    for t in ordered:
        ym = t.entry_date[:7]
        d = by_month.setdefault(ym, {"count": 0, "sum_ret": 0.0, "wins": 0})
        d["count"] += 1
        d["sum_ret"] += t.return_pct
        if t.return_pct > 0:
            d["wins"] += 1
    for ym, d in by_month.items():
        d["avg_return_pct"] = round(d["sum_ret"] / d["count"], 2)
        d["win_rate_pct"] = round(d["wins"] / d["count"] * 100.0, 1)

    return {
        "total_trades": total,
        "closed_trades": int(closed_cnt),
        "open_trades": int(open_cnt),
        "sl_hits": int(sl_hits),
        "ema_break_exits": int(ema_breaks),
        "time_exits": int(time_exits),
        "win_rate_pct": round(len(wins) / total * 100.0, 1),
        "sl_rate_pct": round(sl_hits / total * 100.0, 1),
        "ema_break_rate_pct": round(ema_breaks / total * 100.0, 1),
        "time_exit_rate_pct": round(time_exits / total * 100.0, 1),
        "avg_return_pct": round(float(np.mean(rets)), 2),
        "median_return_pct": round(float(np.median(rets)), 2),
        "avg_r_multiple": round(float(np.mean(rs)), 2),
        "avg_win_pct": round(float(np.mean(wins)), 2) if len(wins) else 0.0,
        "avg_loss_pct": round(float(np.mean(rets[rets <= 0])), 2) if (rets <= 0).any() else 0.0,
        "profit_factor": _pf(rets),
        "avg_mfe_pct": round(float(np.mean(mfes)), 2),
        "gapped_exits": int(gapped),
        "gapped_pct": round(gapped / total * 100.0, 1),
        "mfe10_touched": mfe10_touched,
        "mfe10_kept": mfe10_kept,
        "avg_hold_days": round(float(np.mean(holds)), 1),
        "avg_wait_days": round(float(np.mean(waits)), 1),
        "max_drawdown_pct": round(max_dd, 2),
        "final_equity_1l": round(equity, 2),
        "net_compounded_pct": round((equity / 100000.0 - 1.0) * 100.0, 2),
        "cost_pct_assumed": round_trip_cost_pct,
        "net_avg_return_pct": round(float(np.mean(net_rets)), 2),
        "net_profit_factor": _pf(net_rets),
        "net_final_equity_1l": round(net_eq, 2),
        "net_after_cost_compounded_pct": round((net_eq / 100000.0 - 1.0) * 100.0, 2),
        "net_max_drawdown_pct": round(net_mdd, 2),
        "risk_parity_equity_1l": round(rp_eq, 2),
        "risk_parity_max_dd_pct": round(rp_mdd, 2),
        "closed_win_rate_pct": round(float(np.mean(closed_rets > 0) * 100.0), 1) if len(closed_rets) else 0.0,
        "closed_avg_return_pct": round(float(np.mean(closed_rets)), 2) if len(closed_rets) else 0.0,
        "closed_net_avg_return_pct": round(float(np.mean(closed_net)), 2) if len(closed_net) else 0.0,
        "closed_profit_factor": _pf(closed_rets),
        "closed_net_profit_factor": _pf(closed_net),
        "by_year": by_year_clean,
        "by_month": dict(sorted(by_month.items())),
        "equity_curve": eq_curve,
    }


def _profit_factor(values: Any) -> float:
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if len(arr) == 0:
        return 0.0
    gp = float(np.sum(arr[arr > 0]))
    gl = float(abs(np.sum(arr[arr <= 0])))
    return round(gp / gl, 2) if gl > 0 else (99.9 if gp > 0 else 0.0)


def _closed(trades: List[FivePhaseTouchPdcTrade]) -> List[FivePhaseTouchPdcTrade]:
    return [t for t in trades if t.outcome != "OPEN"]


def is_oos_split(trades: List[FivePhaseTouchPdcTrade]) -> Tuple[List[FivePhaseTouchPdcTrade], List[FivePhaseTouchPdcTrade]]:
    """In-sample / out-of-sample halves: entries before 2024-01-01 vs from
    2024-01-01 (this repo's convention); falls back to a median-date split
    when the window does not cover both sides of the cutoff."""
    before = [t for t in trades if t.entry_date < "2024-01-01"]
    after = [t for t in trades if t.entry_date >= "2024-01-01"]
    if before and after:
        return before, after
    ordered = sorted(trades, key=lambda t: (t.entry_date, t.symbol))
    half = len(ordered) // 2
    if half == 0:
        return ordered, []
    return ordered[:half], ordered[half:]


def _avg_or_none(values: Iterable[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return round(float(np.mean(vals)), 4) if vals else None


def variant_summary(label: str, desc: str, trades: List[FivePhaseTouchPdcTrade],
                    funnel: Dict[str, int], cost_pct: float) -> Dict[str, Any]:
    """One row of the parameter sweep: headline KPIs + IS/OOS expectancy."""
    closed = _closed(trades)
    gross = [t.return_pct for t in closed]
    net = [round(g - float(cost_pct), 4) for g in gross]
    is_tr, oos_tr = is_oos_split(closed)
    return {
        "label": label,
        "desc": desc,
        "n_trades": len(trades),
        "n_closed": len(closed),
        "breakouts": int(funnel.get("breakouts", 0)),
        "win_rate_pct": round(float(np.mean(np.asarray(gross) > 0) * 100.0), 1) if gross else 0.0,
        "avg_gross_pct": _avg_or_none(gross),
        "avg_net_pct": _avg_or_none(net),
        "pf_gross": _profit_factor(gross),
        "pf_net": _profit_factor(net),
        "avg_r": _avg_or_none([t.r_multiple for t in closed]),
        "is_n": len(is_tr),
        "is_avg_net_pct": _avg_or_none([t.return_pct - float(cost_pct) for t in is_tr]),
        "oos_n": len(oos_tr),
        "oos_avg_net_pct": _avg_or_none([t.return_pct - float(cost_pct) for t in oos_tr]),
    }


def hold_cap_rows(trades: List[FivePhaseTouchPdcTrade], cost_pct: float) -> List[Dict[str, Any]]:
    """Hold-cap optimization table from the capped replays: for each forced
    time-exit horizon, the SAME trades' gross return (stop/trail identical),
    win rate, profit factor and IS/OOS expectancy."""
    is_tr, oos_tr = is_oos_split(trades)
    rows = []
    for h in HOLD_CAP_HORIZONS:
        key = f"capped_ret_{h}d"
        vals = [(t, getattr(t, key)) for t in trades if getattr(t, key) is not None]
        gross = [v for _, v in vals]
        rows.append({
            "horizon_d": h,
            "n": len(vals),
            "win_rate_pct": round(float(np.mean(np.asarray(gross) > 0) * 100.0), 1) if gross else 0.0,
            "avg_gross_pct": _avg_or_none(gross),
            "avg_net_pct": _avg_or_none([v - float(cost_pct) for v in gross]),
            "pf_gross": _profit_factor(gross),
            "is_avg_gross_pct": _avg_or_none([getattr(t, key) for t in is_tr if getattr(t, key) is not None]),
            "oos_avg_gross_pct": _avg_or_none([getattr(t, key) for t in oos_tr if getattr(t, key) is not None]),
        })
    return rows


# --------------------------------------------------------------------------- #
#  Horizon report (wait-days x 3d/5d/10d/15d, plus rally split when useful)
# --------------------------------------------------------------------------- #
def _horizon_stats(trades: List[FivePhaseTouchPdcTrade], key: str) -> Dict[str, Any]:
    vals = [getattr(t, key) for t in trades if getattr(t, key) is not None]
    if not vals:
        return {"n": 0, "win_rate": None, "pf": None, "avg": None, "median": None}
    wins = [v for v in vals if v > 0]
    losses = [v for v in vals if v <= 0]
    pf = (sum(wins) / abs(sum(losses))) if losses and sum(losses) != 0 else float("inf")
    return {
        "n": len(vals),
        "win_rate": len(wins) / len(vals) * 100.0,
        "pf": pf,
        "avg": float(np.mean(vals)),
        "median": float(np.median(vals)),
    }


def horizon_groups(trades: List[FivePhaseTouchPdcTrade]) -> List[Tuple[str, List[FivePhaseTouchPdcTrade]]]:
    groups: List[Tuple[str, List[FivePhaseTouchPdcTrade]]] = [
        ("ALL (any wait)", list(trades))
    ]
    for w in sorted({t.wait_days for t in trades}):
        groups.append((f"wait={w}d", [t for t in trades if t.wait_days == w]))
    # Rally split only when both sides exist (otherwise it is a one-row table).
    rallied = [t for t in trades if t.rally_by_entry]
    if 0 < len(rallied) < len(trades):
        groups.append(("rally-by-entry YES", rallied))
        groups.append(("rally-by-entry NO", [t for t in trades if not t.rally_by_entry]))
    return groups


def build_horizon_markdown(trades: List[FivePhaseTouchPdcTrade]) -> str:
    horizon_label = " / ".join(f"{h}d" for h in PAGE_HORIZONS)
    lines = [
        f"# 5-Phase Breakout Touch × Holding Period ({horizon_label}) Report",
        "",
        "Close-to-close forward returns from the PDC entry close (3d/5d/10d/15d), "
        "split by breakout→entry wait.",
        "",
        "| Group | Horizon | n | Win Rate | Profit Factor | Avg Return | Median Return |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, subset in horizon_groups(trades):
        for h in PAGE_HORIZONS:
            s = _horizon_stats(subset, f"fwd_ret_{h}d")
            if s["n"] == 0:
                lines.append(f"| {label} | {h}d | 0 | - | - | - | - |")
            else:
                pf = f"{s['pf']:.2f}" if np.isfinite(s["pf"]) else "inf"
                lines.append(
                    f"| {label} | {h}d | {s['n']} | {s['win_rate']:.1f}% | {pf} "
                    f"| {s['avg']:+.2f}% | {s['median']:+.2f}% |"
                )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
#  PDF report (matplotlib PdfPages — summary / horizon / tables / gallery)
# --------------------------------------------------------------------------- #
def _rules_text(meta: Dict[str, Any]) -> str:
    p = meta.get("params", {})
    rally = "ON (causal, by entry)" if p.get("require_rally_by_entry") else "OFF"
    both = "BOTH EMA9+EMA15" if p.get("require_both_ema_touch", True) else "EMA9 or EMA15"
    dry_txt = f"Dry90(prev)>={p.get('dry_thresh', 8)}" + (
        f",<={p['max_dry90']}" if p.get("max_dry90") is not None else "")
    min_wait = int(p.get("min_wait_days", 0) or 0)
    window = (f"only entries at wait {min_wait}-{p.get('max_wait_days', 10)}d" if min_wait
              else f"within {p.get('max_wait_days', 10)} session(s) of breakout")
    trail = {"ema9": "EMA9-break trail", "ema15": "EMA15-break trail",
             "none": "no trail (static SL only)"}.get(
                 str(p.get("trail_mode", "ema9")), "EMA9-break trail")
    dows = ",".join(p.get("allowed_breakout_dows") or []) or "all weekdays"
    return (
        "Signal : 5-phase Phase1 anchor (max High 90+d, no cap, unbroken by close 90d) "
        f"+ {dry_txt} + Close>Anchor, "
        f"VolRatio>{p.get('vol_break', 1.5)}, Close>EMA50 | rally-by-entry: {rally}\n"
        f"Touch  : Low pierces {both}; {window}\n"
        "Entry  : next candle closes > EMA9 and > prior close (PDC), filled at its close\n"
        f"Stops  : swing-low (signal+1..entry) -{p.get('sl_buffer_pct', 0.02)}% floored to 0.05 tick; "
        f"risk band {p.get('min_risk_pct', 5)}-{p.get('max_risk_pct', 12)}%; "
        f"{trail}; {p.get('max_hold_days', 5)}d hold cap; "
        f"cost {p.get('round_trip_cost_pct', 0.25)}% round-trip\n"
        f"Gates  : entry VolRatio >= {p.get('min_entry_vol_ratio', 0) or 0}; "
        f"market-regime gate: {'ON' if p.get('require_bull_regime') else 'OFF'}\n"
        f"Bands  : signal close > ₹{p.get('min_signal_price', 100)}, "
        f"entry ₹{p.get('min_entry_price', 100)}-{p.get('max_entry_price', 2000)}, "
        f"Dow gate: {dows}"
    )


def _render_summary_page(pdf, trades, summary, meta, total_pages):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor("white")
    fig.text(0.04, 0.94, "5-PHASE BREAKOUT — EMA9/EMA15 TOUCH + PDC BACKTEST",
             fontsize=15, fontweight="bold", color="#0f172a")
    fig.text(0.04, 0.905,
             f"{meta.get('period', '')}  |  universe {meta.get('universe_size', '-')}  |  "
             f"symbols fetched {meta.get('symbols_fetched', '-')}",
             fontsize=9, color="#475569")
    fig.text(0.96, 0.94, f"Page 1 / {total_pages}", fontsize=9, color="#64748b", ha="right")
    fig.text(0.04, 0.865, _rules_text(meta), fontsize=8.2, color="#334155",
             va="top", family="monospace")
    _fn = meta.get("funnel", {}) or {}
    fig.text(0.04, 0.495,
             f"Funnel: breakouts={_fn.get('breakouts', 0)} → touch={_fn.get('touch', 0)} "
             f"→ PDC-pass={_fn.get('pdc_pass', 0)} → trades={_fn.get('trades', 0)}"
             + (f" · sweep variants={len(meta.get('sweep') or [])}" if meta.get("sweep") else ""),
             fontsize=9, color="#475569")

    s = summary
    rows = [
        ["Trades (closed / open)", f"{s['closed_trades']} / {s['open_trades']}",
         "Win rate (closed)", f"{s.get('closed_win_rate_pct', 0):.1f}%"],
        ["Avg return — gross (closed)", f"{s.get('closed_avg_return_pct', 0):+.2f}%",
         "Avg return — net (closed)", f"{s.get('closed_net_avg_return_pct', 0):+.2f}%"],
        ["Profit factor — gross (closed)", f"{s.get('closed_profit_factor', 0):.2f}",
         "Profit factor — net (closed)", f"{s.get('closed_net_profit_factor', 0):.2f}"],
        ["Avg R multiple", f"{s['avg_r_multiple']:+.2f}R",
         "Avg win / avg loss", f"{s['avg_win_pct']:+.2f}% / {s['avg_loss_pct']:+.2f}%"],
        ["SL hits / EMA-break / time", f"{s['sl_hits']} / {s['ema_break_exits']} / {s['time_exits']}",
         "Avg hold / avg wait", f"{s['avg_hold_days']:.1f}d / {s['avg_wait_days']:.1f}d"],
        ["Gapped-through-stops", f"{s['gapped_exits']} ({s['gapped_pct']}%)",
         "MFE≥10% touched → kept ≥10%", f"{s['mfe10_touched']} → {s['mfe10_kept']}"],
        ["Equity 10% alloc (net final)", f"₹{s['net_final_equity_1l']:,.0f}",
         "Net max drawdown", f"{s['net_max_drawdown_pct']:.2f}%"],
        ["Risk-parity 1%R equity", f"₹{s['risk_parity_equity_1l']:,.0f}",
         "Risk-parity max DD", f"{s['risk_parity_max_dd_pct']:.2f}%"],
    ]
    ax = fig.add_axes([0.04, 0.52, 0.92, 0.30])
    ax.axis("off")
    tbl = ax.table(cellText=rows,
                   colLabels=["Metric", "Value", "Metric", "Value"],
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1.0, 1.7)
    for (ri, ci), cell in tbl.get_celld().items():
        cell.set_edgecolor("#e2e8f0")
        if ri == 0:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(color="white", fontweight="bold")
        elif ci in (0, 2):
            cell.set_facecolor("#f1f5f9")
            cell.set_text_props(fontweight="bold")

    # Yearly breakdown
    fig.text(0.04, 0.47, "By entry year", fontsize=11, fontweight="bold", color="#0f172a")
    ax2 = fig.add_axes([0.04, 0.08, 0.56, 0.36])
    ax2.axis("off")
    yrows = [[yr, str(v["count"]), f"{v['win_rate_pct']:.1f}%",
              f"{v['avg_return_pct']:+.2f}%", f"{v['profit_factor']:.2f}"]
             for yr, v in sorted(s.get("by_year", {}).items())]
    if yrows:
        t2 = ax2.table(cellText=yrows,
                       colLabels=["Year", "n", "Win%", "AvgRet%", "PF"],
                       loc="upper center", cellLoc="center")
        t2.auto_set_font_size(False)
        t2.set_fontsize(9)
        t2.scale(1.0, 1.5)
        for (ri, ci), cell in t2.get_celld().items():
            cell.set_edgecolor("#e2e8f0")
            if ri == 0:
                cell.set_facecolor("#0f172a")
                cell.set_text_props(color="white", fontweight="bold")

    # Equity curves (gross 10% alloc series stored in summary)
    ax3 = fig.add_axes([0.64, 0.08, 0.32, 0.36])
    curve = s.get("equity_curve") or []
    if curve:
        xs = range(len(curve))
        ys = [c[1] for c in curve]
        ax3.plot(xs, ys, color="#2563eb", linewidth=1.2)
        ax3.set_title("Equity (10% alloc, gross)", fontsize=10)
        ax3.grid(linestyle="--", alpha=0.35)
        ax3.ticklabel_format(useOffset=False, style="plain")
    else:
        ax3.text(0.5, 0.5, "no trades", ha="center", va="center", color="#64748b")
        ax3.axis("off")

    pdf.savefig(fig)
    plt.close(fig)


def _render_horizon_page(pdf, trades, page_num, total_pages):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor("white")
    _hl = " / ".join(f"{h}d" for h in PAGE_HORIZONS)
    fig.text(0.04, 0.94, f"WAIT × HOLDING PERIOD ({_hl}) — FORWARD RETURNS",
             fontsize=15, fontweight="bold", color="#0f172a")
    fig.text(0.04, 0.91, "Close-to-close forward returns from the PDC entry close (buy-and-hold marks)",
             fontsize=9, color="#475569")
    fig.text(0.96, 0.94, f"Page {page_num} / {total_pages}", fontsize=9, color="#64748b", ha="right")

    cols = ["Group", "Horizon", "n", "Win Rate", "Profit Factor", "Avg Return", "Median Return"]
    table_data, bar_labels, bar_avgs, bar_colors = [], [], [], []
    palette = ["#16a34a", "#2563eb", "#f59e0b", "#7c3aed", "#db2777", "#0891b2"]
    for gi, (label, subset) in enumerate(horizon_groups(trades)):
        color = palette[gi % len(palette)]
        for h in PAGE_HORIZONS:
            st = _horizon_stats(subset, f"fwd_ret_{h}d")
            if st["n"] == 0:
                table_data.append([label, f"{h}d", "0", "-", "-", "-", "-"])
                continue
            pf = f"{st['pf']:.2f}" if np.isfinite(st["pf"]) else "inf"
            table_data.append([label, f"{h}d", str(st["n"]), f"{st['win_rate']:.1f}%",
                               pf, f"{st['avg']:+.2f}%", f"{st['median']:+.2f}%"])
            bar_labels.append(f"{label.split(' ')[0]}\n{h}d")
            bar_avgs.append(st["avg"])
            bar_colors.append(color)

    ax_tbl = fig.add_axes([0.04, 0.48, 0.92, 0.40])
    ax_tbl.axis("off")
    tbl = ax_tbl.table(cellText=table_data, colLabels=cols, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.6)
    for (ri, ci), cell in tbl.get_celld().items():
        cell.set_edgecolor("#e2e8f0")
        if ri == 0:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(color="white", fontweight="bold")

    ax_bar = fig.add_axes([0.08, 0.08, 0.84, 0.32])
    if bar_avgs:
        x = np.arange(len(bar_labels))
        ax_bar.bar(x, bar_avgs, color=bar_colors, edgecolor="#0f172a", linewidth=0.4)
        ax_bar.axhline(0, color="#64748b", linewidth=0.8)
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(bar_labels, fontsize=8)
        ax_bar.set_ylabel("Avg Forward Return %", fontsize=9)
        ax_bar.set_title("Average Forward Return % by Group and Holding Period", fontsize=10, fontweight="bold")
        for i, v in enumerate(bar_avgs):
            ax_bar.text(i, v + (0.15 if v >= 0 else -0.35), f"{v:+.2f}%", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=7.5)
        ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)
    else:
        ax_bar.axis("off")

    pdf.savefig(fig)
    plt.close(fig)


_TABLE_COLS = ["Symbol", "Breakout", "Anchor", "Touch", "Entry", "Entry₹",
               "SL₹", "Risk%", "Wait", "Exit", "Ret%", "R", "Hold", "Outcome"]


def _trade_row(t: FivePhaseTouchPdcTrade) -> List[str]:
    return [t.symbol, t.breakout_date, f"{t.anchor_high:,.2f}", t.touch_date,
            t.entry_date, f"{t.entry_price:,.2f}", f"{t.sl_price:,.2f}",
            f"{t.risk_pct:.2f}", str(t.wait_days), t.exit_date,
            f"{t.return_pct:+.2f}", f"{t.r_multiple:+.2f}", str(t.hold_days), t.outcome]


def _render_trade_table_pages(pdf, trades, start_page_num, total_pages, rows_per_page=22):
    import matplotlib.pyplot as plt

    ordered = sorted(trades, key=lambda t: (t.entry_date, t.symbol))
    if not ordered:
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.04, 0.92, "TRADE REGISTER", fontsize=15, fontweight="bold", color="#0f172a")
        fig.text(0.04, 0.85, "No qualifying 5-phase touch+PDC trades in this window.",
                 fontsize=10, color="#475569")
        fig.text(0.96, 0.94, f"Page {start_page_num} / {total_pages}", fontsize=9,
                 color="#64748b", ha="right")
        pdf.savefig(fig)
        plt.close(fig)
        return start_page_num + 1

    page = start_page_num
    for s in range(0, len(ordered), rows_per_page):
        chunk = ordered[s:s + rows_per_page]
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        fig.text(0.04, 0.94, "TRADE R {s + 1}–{s + len(chunk)} of {len(ordered)} (gross returns)",
                 fontsize=9, color="#475569")
        ax = fig.add_axes([0.02, 0.06, 0.96, 0.82])
        ax.axis("off")
        tbl = ax.table(cellText=[_trade_row(t) for t in chunk], colLabels=_TABLE_COLS,
                       loc="center", cellLoc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8)
        tbl.scale(1.0, 1.55)
        for (ri, ci), cell in tbl.get_celld().items():
            cell.set_edgecolor("#e2e8f0")
            if ri == 0:
                cell.set_facecolor("#0f172a")
                cell.set_text_props(color="white", fontweight="bold", fontsize=8)
            elif ci == 10:
                try:
                    v = float(cell.get_text().get_text())
                    cell.set_facecolor("#f0fdf4" if v > 0 else "#fef2f2")
                except Exception:
                    pass
        pdf.savefig(fig)
        plt.close(fig)
        page += 1
    return page


def _render_gallery_page(pdf, trades, data_by_symbol, page_num, total_pages, max_charts=6):
    import matplotlib.pyplot as plt

    closed_ranked = sorted([t for t in trades if t.outcome != "OPEN"],
                             key=lambda t: t.return_pct, reverse=True)
    half = max(1, max_charts // 2)
    winners = closed_ranked[:half] + list(reversed(closed_ranked[-half:])) if closed_ranked else []
    winners = [t for t in winners if t.symbol in data_by_symbol]
    if not winners:
        return page_num

    fig, axes = plt.subplots(len(winners), 1, figsize=(11.69, 8.27), squeeze=False)
    fig.patch.set_facecolor("white")
    fig.suptitle("TOP WINNERS & LOSERS — breakout / touch / PDC entry / SL context",
                 fontsize=13, fontweight="bold", color="#0f172a", x=0.04, ha="left")
    for ax, t in zip(axes[:, 0], winners):
        df = normalize_daily(data_by_symbol[t.symbol])
        dates = pd.to_datetime(df["Date"])
        lo = max(0, int(np.searchsorted(dates.to_numpy(), np.datetime64(t.breakout_date))) - 15)
        hi = min(len(df), int(np.searchsorted(dates.to_numpy(), np.datetime64(t.exit_date))) + 6)
        sub = df.iloc[lo:hi]
        if sub.empty:
            ax.axis("off")
            continue
        closes = sub["Close"].to_numpy(dtype=float)
        ema9, ema15 = compute_ema_pairs(normalize_daily(data_by_symbol[t.symbol])["Close"].to_numpy(dtype=float),
                                        9, 15)
        ema9, ema15 = ema9[lo:hi], ema15[lo:hi]
        x = np.arange(len(sub))
        ax.plot(x, closes, color="#0f172a", linewidth=1.1, label="Close")
        ax.plot(x, ema9, color="#16a34a", linewidth=0.9, label="EMA9")
        ax.plot(x, ema15, color="#f59e0b", linewidth=0.9, label="EMA15")
        dstrs = [_fmt_dt(d) for d in pd.to_datetime(sub["Date"])]
        pos = {d: i for i, d in enumerate(dstrs)}
        for label, d, color in [("breakout", t.breakout_date, "#2563eb"),
                                ("touch", t.touch_date, "#9333ea"),
                                ("entry", t.entry_date, "#16a34a"),
                                ("exit", t.exit_date, "#dc2626")]:
            if d in pos:
                ax.axvline(pos[d], color=color, linestyle="--", linewidth=0.8)
                ax.text(pos[d], ax.get_ylim()[1], f" {label}", color=color, fontsize=7, va="top")
        ax.hlines(t.sl_price, 0, len(sub) - 1, colors="#dc2626", linestyles=":", linewidth=1)
        ax.set_title(f"{t.symbol}  {t.return_pct:+.2f}%  ({t.r_multiple:+.2f}R)  "
                     f"brk {t.breakout_date} → entry {t.entry_date} @ {t.entry_price:,.2f}  "
                     f"SL {t.sl_price:,.2f}  {t.outcome}", fontsize=9, loc="left")
        ax.grid(linestyle="--", alpha=0.3)
        ax.tick_params(labelsize=7)
    fig.text(0.96, 0.965, f"Page {page_num} / {total_pages}", fontsize=9, color="#64748b", ha="right")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    pdf.savefig(fig)
    plt.close(fig)
    return page_num + 1


def _page_header(fig, title, subtitle, page_num, total_pages):
    fig.text(0.04, 0.94, title, fontsize=15, fontweight="bold", color="#0f172a")
    if subtitle:
        fig.text(0.04, 0.905, subtitle, fontsize=9, color="#475569")
    fig.text(0.96, 0.94, f"Page {page_num} / {total_pages}", fontsize=9, color="#64748b", ha="right")


def _styled_table(ax, rows, cols, fontsize=9):
    tbl = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    tbl.scale(1.0, 1.5)
    for (ri, ci), cell in tbl.get_celld().items():
        cell.set_edgecolor("#e2e8f0")
        if ri == 0:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(color="white", fontweight="bold")
    return tbl


def _render_funnel_page(pdf, meta, page_num, total_pages):
    import matplotlib.pyplot as plt

    f = meta.get("funnel", {}) or {}
    p = meta.get("params", {})
    wait = p.get("max_wait_days", 10)
    sig_rej = (f.get("signal_le_min_price", 0) + f.get("signal_price_low", 0)
               + f.get("signal_price_high", 0) + f.get("dry90_above_max", 0))
    entry_rej = f.get("entry_price_low", 0) + f.get("entry_price_high", 0) + f.get("bad_entry", 0)
    vol_rej = f.get("entry_vol_below_min", 0)
    regime_rej = f.get("regime_not_bull", 0)
    risk_rej = f.get("risk_below_min", 0) + f.get("risk_above_max", 0) + f.get("bad_sl", 0)
    rally_rej = f.get("rally_fail", 0)
    after_wait = f.get("pdc_pass", 0) - f.get("wait_below_min", 0)
    stages = [
        ("Phase-3 breakouts (Stage-1)", f.get("breakouts", 0)),
        (f"After signal-price/Dry90 gates (rejected {sig_rej})", f.get("breakouts", 0) - sig_rej),
        (f"{'Both-EMA' if p.get('require_both_ema_touch', True) else 'Either-EMA'} touch within {wait}d (rejected no-touch {f.get('no_touch', 0)})", f.get("touch", 0)),
        (f"Touch with a PDC candle left (rejected edge-touch {f.get('touch_no_room_for_pdc', 0)})",
         f.get("touch", 0) - f.get("touch_no_room_for_pdc", 0)),
        (f"PDC pass: next close >EMA9 & >PDC (rejected {f.get('pdc_fail', 0)})", f.get("pdc_pass", 0)),
        (f"After min-wait>={p.get('min_wait_days', 0)}d (rejected {f.get('wait_below_min', 0)})",
         after_wait),
        (f"After rally-by-entry gate ({'ON' if p.get('require_rally_by_entry') else 'OFF'}; rejected {rally_rej})",
         after_wait - rally_rej),
        (f"After entry-volume gate (>={p.get('min_entry_vol_ratio', 0)}; rejected {vol_rej})",
         after_wait - rally_rej - vol_rej),
        (f"After market-regime gate ({'ON' if p.get('require_bull_regime') else 'OFF'}; rejected {regime_rej})",
         after_wait - rally_rej - vol_rej - regime_rej),
        (f"After entry-price band (rejected {entry_rej})",
         after_wait - rally_rej - vol_rej - regime_rej - entry_rej),
        (f"Trades taken after risk band (rejected {risk_rej})", f.get("trades", 0)),
    ]
    base = stages[0][1] or 0
    rows, prev = [], None
    for label, cnt in stages:
        pct_base = f"{cnt / base * 100:.1f}%" if base else "-"
        pct_prev = f"{cnt / prev * 100:.1f}%" if prev else "-"
        rows.append([label, f"{cnt:,}", pct_base, pct_prev])
        prev = cnt if cnt else prev

    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor("white")
    _page_header(fig, "SIGNAL FUNNEL — WHERE BREAKOUTS DIE",
                 f"Signal window {meta.get('period', '')} · touch window {wait}d · "
                 "counts are surviving setups at each stage", page_num, total_pages)
    ax = fig.add_axes([0.04, 0.30, 0.92, 0.55])
    ax.axis("off")
    _styled_table(ax, rows, ["Stage", "Surviving", "% of breakouts", "% of previous stage"])
    fig.text(0.04, 0.16,
             "Reading: the dominant leak is usually 'no EMA touch' — after a strong "
             "5-phase impulse the\nLow rarely reaches the EMA(s) within the window. Widen with "
             "--max-wait-days or --no-require-both-ema-touch\n(see the parameter-sweep page), "
             "or require the causal rally gate to raise touch quality.",
             fontsize=9, color="#475569", va="top")
    pdf.savefig(fig)
    plt.close(fig)


def _render_holdcap_page(pdf, trades, cost_pct, page_num, total_pages):
    import matplotlib.pyplot as plt

    rows_data = hold_cap_rows(trades, cost_pct)
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor("white")
    _page_header(fig, "HOLD-CAP OPTIMIZATION — CAPPED REPLAYS (3/5/10/15d focus)",
                 "Same trades, same SL/trail; only the forced time exit moves. "
                 "Net ≈ gross − cost. IS = entries <2024, OOS = entries ≥2024.",
                 page_num, total_pages)
    rows = []
    for r in rows_data:
        def _f(v, fmt="{:+.2f}%"):
            return "-" if v is None else fmt.format(v)
        rows.append([f"{r['horizon_d']}d", str(r["n"]), f"{r['win_rate_pct']:.1f}%",
                     _f(r["avg_gross_pct"]), _f(r["avg_net_pct"]), f"{r['pf_gross']:.2f}",
                     _f(r["is_avg_gross_pct"]), _f(r["oos_avg_gross_pct"])])
    ax = fig.add_axes([0.04, 0.52, 0.92, 0.34])
    ax.axis("off")
    _styled_table(ax, rows, ["Hold cap", "n", "Win%", "Avg gross%", "Avg net%≈", "PF gross",
                             "IS avg gross%", "OOS avg gross%"])
    with_vals = [r for r in rows_data if r["avg_gross_pct"] is not None]
    if with_vals:
        best = max(with_vals, key=lambda r: (r["pf_gross"], r["avg_gross_pct"]))
        fig.text(0.04, 0.47,
                 f"Best horizon by PF: {best['horizon_d']}d (PF {best['pf_gross']:.2f}, "
                 f"avg {best['avg_gross_pct']:+.2f}%). Check IS and OOS agree in sign before "
                 "trusting it — a cap that only wins in-sample is curve-fitting.",
                 fontsize=9, color="#334155", va="top")
    ax2 = fig.add_axes([0.10, 0.08, 0.80, 0.32])
    if with_vals:
        xs = [r["horizon_d"] for r in with_vals]
        ax2.plot(xs, [r["avg_gross_pct"] for r in with_vals], "o-", color="#2563eb", label="Avg gross%")
        ax2.plot(xs, [r["avg_net_pct"] for r in with_vals], "o--", color="#16a34a", label="Avg net%≈")
        ax2.axhline(0, color="#64748b", linewidth=0.8)
        ax2.set_xticks(xs)
        ax2.set_xlabel("Hold cap (sessions)")
        ax2.set_ylabel("Avg return % per trade")
        ax2.set_title("Expectancy vs hold cap", fontsize=10, fontweight="bold")
        ax2.grid(linestyle="--", alpha=0.35)
        ax2.legend(fontsize=8)
    else:
        ax2.axis("off")
    pdf.savefig(fig)
    plt.close(fig)


def _bucket(value: Any, edges: List[float]) -> int:
    """Index of the bucket [edges[i-1], edges[i]) containing value (-1 if None)."""
    if value is None:
        return -1
    try:
        v = float(value)
    except (TypeError, ValueError):
        return -1
    if not math.isfinite(v):
        return -1
    for i, e in enumerate(edges):
        if v < e:
            return i
    return len(edges)


def _bucket_labels(edges: List[float]) -> List[str]:
    labs, lo = [], "-inf"
    for e in edges:
        labs.append(f"{lo}..{e:g}")
        lo = f"{e:g}"
    labs.append(f"{lo}+")
    return labs


def _slice_table_rows(closed, factor, buckets):
    """buckets: list[(label, predicate)] -> table rows [factor,bucket,n,win,avgNet,PF]."""
    rows = []
    for label, pred in buckets:
        sub = [t for t in closed if pred(t)]
        if not sub:
            rows.append([factor, label, "0", "-", "-", "-"])
            continue
        gross = np.array([t.return_pct for t in sub], dtype=float)
        net_vals = np.array([t.net_pct for t in sub], dtype=float)  # already cost-deducted
        rows.append([factor, label, str(len(sub)),
                     f"{float(np.mean(gross > 0) * 100.0):.1f}%",
                     f"{float(np.mean(net_vals)):+.2f}%",
                     f"{_profit_factor(gross):.2f}"])
    return rows


def _factor_definitions(closed):
    def _b(attr, edges):
        labs = _bucket_labels(edges)
        return [(labs[i], (lambda t, i=i, a=attr, e=edges: _bucket(getattr(t, a), e) == i))
                for i in range(len(labs))]

    page_a = [
        ("wait_days", [("2", lambda t: t.wait_days == 2), ("3", lambda t: t.wait_days == 3),
                       ("4", lambda t: t.wait_days == 4), ("5", lambda t: t.wait_days == 5),
                       ("6-7", lambda t: 6 <= t.wait_days <= 7), ("8-10", lambda t: 8 <= t.wait_days <= 10)]),
        ("rally_by_entry", [("YES", lambda t: t.rally_by_entry), ("NO", lambda t: not t.rally_by_entry)]),
        ("touch_ema", [(v, (lambda t, v=v: t.touch_ema == v))
                       for v in sorted({t.touch_ema for t in closed})]),
        ("entry_vol", _b("entry_vol_ratio", [0.6, 1.0, 1.5])),
    ]
    page_b = [
        ("risk_pct", _b("risk_pct", [6.0, 8.0, 10.0])),
        ("vol_break", _b("vol_break", [2.0, 3.0, 5.0])),
        ("dry90", _b("dry90", [15.0, 30.0])),
        ("close_vs_anchor%", _b("close_vs_anchor_pct", [2.0, 5.0, 10.0])),
        ("entry_price₹", _b("entry_price", [200.0, 500.0, 1000.0])),
        ("brk_day_close%", _b("brk_day_close_pct", [0.0, 5.0, 10.0])),
    ]
    return page_a, page_b


def _render_factor_pages(pdf, trades, start_page, total_pages):
    import matplotlib.pyplot as plt

    closed = _closed(trades)
    page_a, page_b = _factor_definitions(closed)
    page = start_page
    for title, groups, chart_factor in [
        ("FACTOR SLICES — ENTRY QUALITY (closed trades)", page_a, "wait_days"),
        ("FACTOR SLICES — STRUCTURE (closed trades)", page_b, "risk_pct"),
    ]:
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        _page_header(fig, title,
                     "AvgNet deducts the run's round-trip cost; PF is on gross returns. "
                     "Small-n slices are noise — trust only buckets that agree IS/OOS.",
                     page, total_pages)
        rows = []
        for factor, buckets in groups:
            rows.extend(_slice_table_rows(closed, factor, buckets))
        ax = fig.add_axes([0.04, 0.42, 0.92, 0.44])
        ax.axis("off")
        _styled_table(ax, rows, ["Factor", "Bucket", "n", "Win%", "AvgNet%", "PF"], fontsize=8.5)
        # Avg-net bar chart for the headline factor of this page.
        ax2 = fig.add_axes([0.10, 0.08, 0.80, 0.26])
        chart_buckets = dict(groups)[chart_factor]
        labels, avgs, ns = [], [], []
        for label, pred in chart_buckets:
            sub = [t for t in closed if pred(t)]
            labels.append(label)
            ns.append(len(sub))
            avgs.append(float(np.mean([t.net_pct for t in sub])) if sub else 0.0)
        if any(ns):
            x = np.arange(len(labels))
            colors = ["#16a34a" if v >= 0 else "#dc2626" for v in avgs]
            ax2.bar(x, avgs, color=colors, edgecolor="#0f172a", linewidth=0.4)
            ax2.axhline(0, color="#64748b", linewidth=0.8)
            ax2.set_xticks(x)
            ax2.set_xticklabels([f"{l}\n(n={n})" for l, n in zip(labels, ns)], fontsize=8)
            ax2.set_ylabel("Avg net %")
            ax2.set_title(f"Avg net % by {chart_factor}", fontsize=10, fontweight="bold")
            ax2.grid(axis="y", linestyle="--", alpha=0.35)
        else:
            ax2.axis("off")
        pdf.savefig(fig)
        plt.close(fig)
        page += 1
    return page


def _render_sweep_page(pdf, meta, page_num, total_pages):
    import matplotlib.pyplot as plt

    rows_data = meta.get("sweep") or []
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor("white")
    _page_header(fig, "PARAMETER SWEEP — TRUE RE-RUNS (factors to optimize)",
                 "Each row re-runs the full engine with one factor changed (headline hold/risk "
                 "bands kept). Prefer variants positive on BOTH IS and OOS net expectancy.",
                 page_num, total_pages)
    if not rows_data:
        fig.text(0.04, 0.80,
                 "Sweep disabled for this run (--no-sweep). Re-run with --sweep to populate "
                 "wait-window / rally-gate / both-EMA variants.",
                 fontsize=10, color="#475569")
        pdf.savefig(fig)
        plt.close(fig)
        return
    rows = []
    for r in rows_data:
        def _f(v, fmt="{:+.2f}%"):
            return "-" if v is None else fmt.format(v)
        rows.append([r["label"], r.get("desc", ""), str(r["n_closed"]),
                     f"{r['win_rate_pct']:.1f}%", _f(r["avg_net_pct"]),
                     f"{r['pf_net']:.2f}", _f(r["is_avg_net_pct"]), _f(r["oos_avg_net_pct"])])
    ax = fig.add_axes([0.04, 0.55, 0.92, 0.32])
    ax.axis("off")
    _styled_table(ax, rows, ["Variant", "Change vs headline", "n closed", "Win%",
                             "AvgNet%", "PFnet", "IS AvgNet%", "OOS AvgNet%"], fontsize=8.5)
    ax2 = fig.add_axes([0.10, 0.08, 0.80, 0.40])
    labels = [r["label"] for r in rows_data]
    vals = [float(r["avg_net_pct"]) if r["avg_net_pct"] is not None else 0.0 for r in rows_data]
    x = np.arange(len(labels))
    colors = ["#16a34a" if v >= 0 else "#dc2626" for v in vals]
    ax2.bar(x, vals, color=colors, edgecolor="#0f172a", linewidth=0.4)
    ax2.axhline(0, color="#64748b", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Avg net % per closed trade")
    ax2.set_title("Expectancy by variant (net of round-trip cost)", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for i, v in enumerate(vals):
        ax2.text(i, v + (0.08 if v >= 0 else -0.30), f"{v:+.2f}%", ha="center", fontsize=8)
    pdf.savefig(fig)
    plt.close(fig)


def _render_equity_page(pdf, trades, summary, page_num, total_pages):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor("white")
    _page_header(fig, "EQUITY & DRAWDOWN (10% FIXED ALLOCATION)",
                 "Compounding in entry-date order, matching the summary KPIs. "
                 "Risk-parity (1%R, 25% cap) finals are on the summary page.",
                 page_num, total_pages)
    ordered = sorted(trades, key=lambda t: (t.entry_date, t.symbol))
    fig.text(0.04, 0.85,
             f"Gross final ₹{summary['final_equity_1l']:,.0f} (maxDD {summary['max_drawdown_pct']:.2f}%) · "
             f"Net final ₹{summary['net_final_equity_1l']:,.0f} (maxDD {summary['net_max_drawdown_pct']:.2f}%) · "
             f"Risk-parity ₹{summary['risk_parity_equity_1l']:,.0f} (maxDD {summary['risk_parity_max_dd_pct']:.2f}%)",
             fontsize=9.5, color="#334155")
    ax = fig.add_axes([0.08, 0.42, 0.88, 0.38])
    ax2 = fig.add_axes([0.08, 0.08, 0.88, 0.26])
    if ordered:
        g_eq = n_eq = 100000.0
        peaks_g = 100000.0
        gs, ns, dds = [g_eq], [n_eq], [0.0]
        for t in ordered:
            g_eq *= (1.0 + 0.10 * (t.return_pct / 100.0))
            n_eq *= (1.0 + 0.10 * (t.net_pct / 100.0))
            peaks_g = max(peaks_g, g_eq)
            gs.append(g_eq); ns.append(n_eq); dds.append((g_eq / peaks_g - 1.0) * 100.0)
        xs = np.arange(len(gs))
        ax.plot(xs, gs, color="#2563eb", linewidth=1.4, label="Gross")
        ax.plot(xs, ns, color="#16a34a", linewidth=1.4, linestyle="--", label="Net of cost")
        ax.set_ylabel("Equity ₹")
        ax.set_title("Equity curve (₹100,000 start, 10% per trade)", fontsize=10, fontweight="bold")
        ax.grid(linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)
        ax2.fill_between(xs, dds, 0, color="#dc2626", alpha=0.35)
        ax2.plot(xs, dds, color="#dc2626", linewidth=1.0)
        ax2.set_ylabel("Drawdown %")
        ax2.set_title("Underwater (gross)", fontsize=10, fontweight="bold")
        ax2.grid(linestyle="--", alpha=0.35)
    pdf.savefig(fig)
    plt.close(fig)


def build_pdf(trades, summary, meta, data_by_symbol, out_path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows_per_page = 22
    n_table_pages = (len(trades) + rows_per_page - 1) // rows_per_page if trades else 1
    has_gallery = any(t.symbol in (data_by_symbol or {}) and t.outcome != "OPEN" for t in trades)
    # Fixed study pages: summary, funnel, forward horizons, hold-cap sweep,
    # factor slices x2, parameter sweep, equity/DD = 8 pages before the register.
    total_pages = 8 + n_table_pages + (1 if has_gallery else 0)

    with PdfPages(out_path) as pdf:
        _render_summary_page(pdf, trades, summary, meta, total_pages=total_pages)
        _render_funnel_page(pdf, meta, page_num=2, total_pages=total_pages)
        _render_horizon_page(pdf, trades, page_num=3, total_pages=total_pages)
        _render_holdcap_page(pdf, trades, float(meta.get("params", {}).get("round_trip_cost_pct", 0.25)),
                             page_num=4, total_pages=total_pages)
        nxt = _render_factor_pages(pdf, trades, start_page=5, total_pages=total_pages)  # pages 5-6
        _render_sweep_page(pdf, meta, page_num=nxt, total_pages=total_pages)            # page 7
        _render_equity_page(pdf, trades, summary, page_num=nxt + 1, total_pages=total_pages)  # page 8
        nxt = _render_trade_table_pages(pdf, trades, start_page_num=nxt + 2,
                                        total_pages=total_pages, rows_per_page=rows_per_page)
        if has_gallery:
            _render_gallery_page(pdf, trades, data_by_symbol or {},
                                 page_num=nxt, total_pages=total_pages)
        d = pdf.infodict()
        d["Title"] = "5-Phase Breakout EMA9/EMA15 Touch + PDC Backtest Report"
        d["Author"] = "5-Phase Pattern Scanner"
    return out_path


# --------------------------------------------------------------------------- #
#  Data loading: eod2 dir / dual-API symbols / yfinance full-universe batch
# --------------------------------------------------------------------------- #
def norm_key(sym: str) -> str:
    return re.sub(r"[^a-z0-9]", "", sym.lower())


def load_daily_csv(path: Path, since: str | None = None, until: str | None = None) -> pd.DataFrame | None:
    try:
        raw = pd.read_csv(path)
    except Exception:
        return None
    if raw.empty:
        return None
    d = normalize_daily(raw)
    if d.empty:
        return None
    if since:
        d = d[d["Date"] >= pd.Timestamp(since)]
    if until:
        d = d[d["Date"] <= pd.Timestamp(until)]
    return d.reset_index(drop=True) if not d.empty else None


def fetch_yfinance_daily(symbol: str, start: str, end: str | None = None) -> pd.DataFrame | None:
    """Via daily_scanner dual API (Dhan primary, yfinance fallback) — same
    path pullback_5phase uses, so local runs share its credentials/fallbacks."""
    try:
        from daily_scanner import get_history_dual_api
        s = pd.Timestamp(start).to_pydatetime()
        e = pd.Timestamp(end).to_pydatetime() if end else pd.Timestamp.now()
        df = get_history_dual_api(symbol.upper().removesuffix(".NS"), s, e)
        if df is None or df.empty:
            return None
        return normalize_daily(df)
    except Exception as exc:
        logger.warning("fetch %s failed: %s", symbol, exc)
        return None


def _normalize_yf_batch_df(sub: pd.DataFrame) -> pd.DataFrame:
    if sub is None or sub.empty:
        return pd.DataFrame()
    sub = sub.copy()
    if isinstance(sub.columns, pd.MultiIndex):
        sub.columns = sub.columns.get_level_values(-1)
    return normalize_daily(sub)


def fetch_daily_batch(symbols: Iterable[str], start: str, end: str | None = None,
                        batch_size: int = 100) -> Dict[str, pd.DataFrame]:
    """Batched yfinance download (ported from flag-and-pole src/data_fetcher.py,
    start/end form) for the full-universe --years mode."""
    import time
    import yfinance as yf

    sym_list = [s.upper().removesuffix(".NS") for s in symbols]
    results: Dict[str, pd.DataFrame] = {}
    for b in range(0, len(sym_list), batch_size):
        chunk = sym_list[b:b + batch_size]
        tickers = [f"{s}.NS" for s in chunk]
        raw = None
        for attempt in range(3):
            try:
                raw = yf.download(tickers, start=start, end=end, interval="1d",
                                  group_by="ticker", auto_adjust=False, threads=True,
                                  progress=False)
                if raw is not None and not raw.empty:
                    break
            except Exception as exc:
                logger.warning("batch %d/%d attempt %d failed: %s",
                               b // batch_size + 1, (len(sym_list) + batch_size - 1) // batch_size,
                               attempt + 1, exc)
                time.sleep(2.0 * (attempt + 1))
        if raw is None or raw.empty:
            continue
        if len(tickers) == 1:
            cleaned = _normalize_yf_batch_df(raw)
            if not cleaned.empty:
                results[chunk[0]] = cleaned
        else:
            lvl0 = set(raw.columns.get_level_values(0))
            for sym, tk in zip(chunk, tickers):
                if tk not in lvl0:
                    continue
                cleaned = _normalize_yf_batch_df(raw[tk])
                if not cleaned.empty:
                    results[sym] = cleaned
        logger.info("fetched %d/%d symbols", min(b + batch_size, len(sym_list)), len(sym_list))
    return results


def load_universe(kind: str) -> Dict[str, str]:
    """{symbol: symbol}. fulleq (default) = the SAME universe as the live
    scanners: full_scanner.load_full_eq_symbols() (live EQUITY_L EQ list ->
    local cache -> dhan_security_map.json keys -> Nifty500 last resort).
    nifty500 = NSE index list via daily_scanner."""
    if kind == "nifty500":
        from daily_scanner import load_nifty500_symbols
        return {s.upper(): s.upper() for s in load_nifty500_symbols()}
    try:
        from full_scanner import load_full_eq_symbols
        syms = load_full_eq_symbols()
        if syms:
            return {str(s).upper().removesuffix(".NS"): str(s).upper().removesuffix(".NS")
                    for s in syms}
    except Exception as exc:
        logger.warning("full EQ universe load failed (%s); trying security map", exc)
    map_path = ROOT / "dhan_security_map.json"
    if map_path.exists():
        try:
            syms = json.loads(map_path.read_text(encoding="utf-8")).keys()
            return {str(s).upper(): str(s).upper() for s in syms}
        except Exception as exc:
            logger.warning("security map unreadable (%s); falling back to Nifty500", exc)
    from daily_scanner import load_nifty500_symbols
    logger.warning("fulleq requested but no security map; using Nifty500")
    return {s.upper(): s.upper() for s in load_nifty500_symbols()}


# --------------------------------------------------------------------------- #
#  Console report
# --------------------------------------------------------------------------- #
def print_console_summary(params, n_symbols, trades, funnel, summary) -> None:
    s = summary
    print("\n" + "=" * 78)
    print("5-Phase Breakout + EMA9/EMA15 Touch + PDC — backtest summary")
    print("=" * 78)
    print(f"Symbols scanned        : {n_symbols}")
    print(f"Funnel                 : {funnel}")
    print(f"Trades closed / open   : {s['closed_trades']} / {s['open_trades']}")
    if s["closed_trades"]:
        print(f"Win rate (closed)      : {s['closed_win_rate_pct']:.1f}%")
        print(f"Avg return gross/net   : {s['closed_avg_return_pct']:+.2f}% / {s['closed_net_avg_return_pct']:+.2f}%")
        print(f"Profit factor gr/net   : {s['closed_profit_factor']:.2f} / {s['closed_net_profit_factor']:.2f}")
        print(f"Avg R                  : {s['avg_r_multiple']:+.2f}R   avg wait {s['avg_wait_days']:.1f}d   avg hold {s['avg_hold_days']:.1f}d")
        print(f"Outcomes SL/EMA/time   : {s['sl_hits']} / {s['ema_break_exits']} / {s['time_exits']}")
        print(f"Equity 10% net / RP 1%R: ₹{s['net_final_equity_1l']:,.0f} / ₹{s['risk_parity_equity_1l']:,.0f} "
              f"(net DD {s['net_max_drawdown_pct']:.2f}%)")
    else:
        print("No closed trades in this window (see funnel above).")
    print("=" * 78)


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
def _parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="5-Phase Breakout + EMA9/EMA15 Touch + PDC Pullback Backtest "
                    "(flag-and-pole gap_touch_pdc with the gap signal swapped for "
                    "the 5-phase Phase1-3 breakout)")
    ap.add_argument("--years", type=int, default=5,
                    help="Signal lookback years (default 5). Ignored when --start is given. "
                         "Warmup history (550 calendar days) is loaded before the window.")
    ap.add_argument("--start", type=str, default="", help="First breakout session YYYY-MM-DD")
    ap.add_argument("--end", type=str, default="", help="Cutoff session YYYY-MM-DD (default latest)")
    ap.add_argument("--data-dir", type=str, default="",
                    help="Directory of per-symbol daily CSVs (eod2 format). Without --symbols, "
                         "scans only files whose symbol is in the --universe set "
                         "(default fulleq = full NSE EQ, same universe as the live scanner).")
    ap.add_argument("--symbols", type=str, default="",
                    help="Comma-separated symbols (overrides --universe). With --data-dir: "
                         "file filter. Without: fetched via Dhan/yfinance dual API.")
    ap.add_argument("--universe", type=str, default="fulleq", choices=["fulleq", "nifty500"],
                    help="Universe used with --data-dir (no --symbols) and for the yfinance "
                         "batch otherwise. Default fulleq = full NSE EQ via "
                         "full_scanner.load_full_eq_symbols (same universe as live).")
    ap.add_argument("--max-symbols", type=int, default=0, help="Cap symbols scanned (0 = all; debug)")

    # All rule knobs default to None = "keep the preset's value"; explicit flags override.
    ap.add_argument("--preset", type=str, default="edge", choices=list(PRESET_CHOICES),
                    help="Parameter preset (default: edge = optimization-study winner; "
                         "default = flag-and-pole touch_pdc parity; "
                         "see params_from_preset / optimize_5phase_touch_pdc.py)")
    ap.add_argument("--dry-thresh", type=int, default=None)
    ap.add_argument("--max-dry90", type=int, default=None,
                    help="Reject breakouts with Dry90 above this (edge preset: 30)")
    ap.add_argument("--min-dry90", type=int, default=None,
                    help="Reject breakouts with Dry90 below this (edge preset: 10)")
    ap.add_argument("--vol-break", type=float, default=None)
    ap.add_argument("--require-rally-by-entry", dest="require_rally_by_entry",
                    action=argparse.BooleanOptionalAction, default=None,
                    help="Causal Phase-4a gate: rally high (breakout+1..entry) must exceed "
                         "breakout high x1.01 by the entry bar")
    ap.add_argument("--allowed-breakout-dows", type=str, default="",
                    help="Optional weekday gate for the breakout day, e.g. Mon,Wed (blank = all)")
    ap.add_argument("--ema-fast", type=int, default=None)
    ap.add_argument("--ema-slow", type=int, default=None)
    ap.add_argument("--max-wait-days", type=int, default=None,
                    help="Sessions after the breakout in which the EMA touch + PDC entry must occur")
    ap.add_argument("--min-wait-days", type=int, default=None,
                    help="Reject entries whose breakout->entry wait is below this many sessions")
    ap.add_argument("--ema-touch-tolerance-pct", type=float, default=None)
    ap.add_argument("--require-both-ema-touch", dest="require_both_ema_touch",
                    action=argparse.BooleanOptionalAction, default=None,
                    help="Touch must pierce BOTH EMAs (parity preset) vs EMA9-or-EMA15 (edge)")
    ap.add_argument("--trail-mode", type=str, default=None, choices=["ema9", "ema15", "none"],
                    help="Trail re-anchor EMA (edge preset: none = static SL only)")
    ap.add_argument("--min-entry-price", type=float, default=None)
    ap.add_argument("--max-entry-price", type=float, default=None)
    ap.add_argument("--min-signal-price", type=float, default=None)
    ap.add_argument("--sl-buffer-pct", type=float, default=None)
    ap.add_argument("--min-risk-pct", type=float, default=None)
    ap.add_argument("--max-risk-pct", type=float, default=None)
    ap.add_argument("--max-hold-days", type=int, default=None)
    ap.add_argument("--round-trip-cost-pct", type=float, default=None)
    ap.add_argument("--min-entry-vol-ratio", type=float, default=None,
                    help="Reject entries whose entry-bar VolRatio is below this (0 = off; edge preset: 0.5)")
    ap.add_argument("--require-bull-regime", dest="require_bull_regime",
                    action=argparse.BooleanOptionalAction, default=None,
                    help="Reject entries taken when the market index is not bullish "
                         "(needs --regime-index-csv; off by default)")
    ap.add_argument("--regime-index-csv", type=str, default=None,
                    help="Path to a daily index CSV (Date,Close) for --require-bull-regime")

    ap.add_argument("--out-csv", type=str, default="output/backtest/5phase_touch_pdc_trades.csv")
    ap.add_argument("--out-pdf", type=str, default="output/backtest/5phase_touch_pdc_report.pdf")
    ap.add_argument("--out-md", type=str, default="output/backtest/5phase_touch_pdc_horizon_report.md")
    ap.add_argument("--meta-out", type=str, default="",
                    help="Meta JSON path (default: <out-csv stem>.meta.json)")
    ap.add_argument("--sweep", dest="sweep", action=argparse.BooleanOptionalAction, default=True,
                    help="Re-run the engine with one-factor variants (legacy wait=4, rally gate, "
                         "single-EMA touch) for the PDF/meta optimization sweep (default on)")
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--show-trades", type=int, default=20)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    end_ts = pd.Timestamp(args.end) if args.end else pd.Timestamp(date.today())
    if args.start:
        start_ts = pd.Timestamp(args.start)
    else:
        start_ts = end_ts - pd.Timedelta(days=int(args.years) * 365)
    load_since = ANCHOR_HISTORY_FLOOR  # shared floor: identical anchor depth in every backtest
    start_str, end_str = start_ts.strftime("%Y-%m-%d"), end_ts.strftime("%Y-%m-%d")

    params = params_from_preset(args.preset)
    _overrides: Dict[str, Any] = {}
    for _attr, _cast in [
        ("dry_thresh", int), ("max_dry90", int), ("min_dry90", int), ("vol_break", float), ("ema_fast", int), ("ema_slow", int),
        ("max_wait_days", int), ("min_wait_days", int), ("ema_touch_tolerance_pct", float),
        ("min_entry_price", float), ("max_entry_price", float), ("min_signal_price", float),
        ("sl_buffer_pct", float), ("min_risk_pct", float), ("max_risk_pct", float),
        ("max_hold_days", int), ("round_trip_cost_pct", float),
        ("min_entry_vol_ratio", float), ("regime_index_csv", str),
    ]:
        _v = getattr(args, _attr)
        if _v is not None:
            _overrides[_attr] = _cast(_v)
    if args.require_rally_by_entry is not None:
        _overrides["require_rally_by_entry"] = bool(args.require_rally_by_entry)
    if args.require_bull_regime is not None:
        _overrides["require_bull_regime"] = bool(args.require_bull_regime)
    if args.require_both_ema_touch is not None:
        _overrides["require_both_ema_touch"] = bool(args.require_both_ema_touch)
    if args.trail_mode is not None:
        _overrides["trail_mode"] = str(args.trail_mode)
    _dows = tuple(d.strip() for d in str(args.allowed_breakout_dows).split(",") if d.strip())
    if _dows:
        _overrides["allowed_breakout_dows"] = _dows
    if _overrides:
        params = replace(params, **_overrides)

    symbols_arg = [s.strip().upper().removesuffix(".NS") for s in str(args.symbols).split(",") if s.strip()]

    # ---- gather (symbol, name_map, df-or-loader) -------------------------- #
    name_map: Dict[str, str] = {}
    frames: Dict[str, pd.DataFrame] = {}
    universe_info: Dict[str, Any] = (
        {"kind": "explicit", "size": len(symbols_arg)} if symbols_arg
        else {"kind": args.universe})

    if args.data_dir:
        data_dir = Path(args.data_dir)
        paths = sorted(data_dir.glob("*.csv"))
        if symbols_arg:
            want = {norm_key(s) for s in symbols_arg}
            paths = [p for p in paths if norm_key(p.stem) in want]
        else:
            # Default: same universe as the live scanner (fulleq = full NSE
            # EQ) - only CSVs whose symbol belongs to the universe are scanned.
            universe = load_universe(args.universe)
            want = {norm_key(sym) for sym in universe}
            paths = [p for p in paths if norm_key(p.stem) in want]
            universe_info = {"kind": args.universe, "size": len(universe),
                             "matched_files": len(paths)}
        if args.max_symbols > 0:
            paths = paths[: int(args.max_symbols)]
        print(f"Scanning {len(paths)} files in {data_dir} "
              f"(universe={universe_info.get('kind')}, warmup from {load_since}) ...")
        for p in paths:
            sym = p.stem.upper().replace(".NS", "")
            name_map[sym] = sym
            df = load_daily_csv(p, since=load_since, until=end_str)
            if df is not None and len(df) >= 200:
                frames[sym] = df
    elif symbols_arg:
        print(f"Fetching {len(symbols_arg)} symbols via Dhan/yfinance ...")
        for sym in symbols_arg:
            name_map[sym] = sym
            df = fetch_yfinance_daily(sym, load_since, end_str)
            if df is not None and len(df) >= 200:
                frames[sym] = df
    else:
        universe = load_universe(args.universe)
        universe_info = {"kind": args.universe, "size": len(universe)}
        syms = list(universe)
        if args.max_symbols > 0:
            syms = syms[: int(args.max_symbols)]
        name_map = {s: universe.get(s, s) for s in syms}
        print(f"Fetching {len(syms)} symbols ({args.universe}) via yfinance batch "
              f"from {load_since} ...")
        frames = fetch_daily_batch(syms, start=load_since, end=end_str)

    print(f"Loaded {len(frames)} symbols with >=200 bars; signalling {start_str}..{end_str}")

    # ---- scan -------------------------------------------------------------- #
    funnel: Dict[str, int] = {}
    all_trades: List[FivePhaseTouchPdcTrade] = []
    data_by_symbol: Dict[str, pd.DataFrame] = {}  # retained only for traded symbols (PDF gallery)
    for i, (sym, df) in enumerate(frames.items(), start=1):
        trades = backtest_symbol_5phase_touch_pdc(
            sym, name_map.get(sym, sym), df, params,
            start_date=start_str, end_date=end_str, funnel=funnel,
        )
        if trades:
            all_trades.extend(trades)
            data_by_symbol[sym] = df
        if i % 250 == 0:
            logger.info("scanned %d/%d symbols, %d trades so far", i, len(frames), len(all_trades))

    all_trades.sort(key=lambda t: (t.entry_date, t.symbol))
    summary = compute_summary(all_trades, round_trip_cost_pct=params.round_trip_cost_pct)
    print_console_summary(params, len(frames), all_trades, funnel, summary)

    # ---- parameter sweep: true re-runs with one factor changed ------------- #
    sweep_rows: List[Dict[str, Any]] = []
    if args.sweep and frames:
        from dataclasses import replace as _dc_replace
        _base_desc = (f"headline: wait≤{params.max_wait_days}d, "
                      f"{'both EMA9+15' if params.require_both_ema_touch else 'single-EMA'} touch, "
                      f"rally-by-entry={'ON' if params.require_rally_by_entry else 'OFF'}")
        sweep_rows.append(variant_summary("headline", _base_desc, all_trades, funnel,
                                          params.round_trip_cost_pct))
        _variants = [
            ("wait4_legacy", "max_wait_days=4 (pre-10bar default)",
             {"max_wait_days": 4}),
            ("rally_gate", "require_rally_by_entry=True",
             {"require_rally_by_entry": True}),
            ("single_ema_touch", "require_both_ema_touch=False (EMA9 or EMA15)",
             {"require_both_ema_touch": False}),
        ]
        for label, desc, overrides in _variants:
            if all(getattr(params, k) == v for k, v in overrides.items()):
                continue  # no-op vs headline (e.g. edge preset already has it)
            vp = _dc_replace(params, **overrides)
            v_funnel: Dict[str, int] = {}
            v_trades: List[FivePhaseTouchPdcTrade] = []
            for sym, df in frames.items():
                v_trades.extend(backtest_symbol_5phase_touch_pdc(
                    sym, name_map.get(sym, sym), df, vp,
                    start_date=start_str, end_date=end_str, funnel=v_funnel,
                ))
            sweep_rows.append(variant_summary(label, desc, v_trades, v_funnel,
                                              params.round_trip_cost_pct))
            logger.info("sweep %s: %d trades", label, len(v_trades))
        print("\nParameter sweep (true re-runs, net of round-trip cost):")
        def _fmt_pct(v: Any) -> str:
            return f"{v:+.2f}%" if v is not None else "-"
        for r in sweep_rows:
            if r["avg_net_pct"] is None:
                print(f"  {r['label']:<18s} n={r['n_closed']:<5d} (no closed trades)")
            else:
                print(f"  {r['label']:<18s} n={r['n_closed']:<5d} win={r['win_rate_pct']:.1f}% "
                      f"avgNet={_fmt_pct(r['avg_net_pct'])} PFnet={r['pf_net']:.2f} "
                      f"IS n={r['is_n']} ({_fmt_pct(r['is_avg_net_pct'])}) "
                      f"OOS n={r['oos_n']} ({_fmt_pct(r['oos_avg_net_pct'])})")

    if args.show_trades > 0 and all_trades:
        print(f"\nLatest {min(args.show_trades, len(all_trades))} trades:")
        for t in all_trades[-int(args.show_trades):]:
            print(f"  {t.symbol:<14s} brk {t.breakout_date} touch {t.touch_date} "
                  f"entry {t.entry_date} @{t.entry_price:,.2f} SL {t.sl_price:,.2f} "
                  f"risk {t.risk_pct:.1f}% wait {t.wait_days}d → {t.outcome} "
                  f"{t.exit_date} @{t.exit_price:,.2f} ({t.return_pct:+.2f}%)")

    # ---- artifacts --------------------------------------------------------- #
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [f.name for f in fields(FivePhaseTouchPdcTrade)]
    rows = [t.to_dict() for t in all_trades]
    pd.DataFrame(rows, columns=fieldnames).to_csv(out_csv, index=False)
    print(f"Wrote {len(rows)} trades -> {out_csv}")

    meta_path = Path(args.meta_out) if args.meta_out else out_csv.with_name(out_csv.stem + ".meta.json")
    meta: Dict[str, Any] = {
        "title": "5-Phase Breakout EMA9/EMA15 Touch + PDC Pullback Backtest Report",
        "period": f"{start_str}..{end_str}",
        "start": start_str,
        "end": end_str,
        "load_since": load_since,
        "universe": universe_info,
        "universe_size": len(name_map),
        "symbols_fetched": len(frames),
        "funnel": funnel,
        "params": asdict(params),
        "summary": summary,
        "horizons": {"forward_d": list(PAGE_HORIZONS), "capped_d": list(HOLD_CAP_HORIZONS)},
        "hold_cap_sweep": hold_cap_rows(all_trades, params.round_trip_cost_pct),
        "sweep": sweep_rows,
    }
    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(f"Wrote meta -> {meta_path}")

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    md_text = build_horizon_markdown(all_trades)
    out_md.write_text(md_text, encoding="utf-8")
    print(md_text)

    if not args.no_pdf:
        try:
            pdf_path = build_pdf(all_trades, summary, meta, data_by_symbol, Path(args.out_pdf))
            print(f"Generated PDF report -> {pdf_path}")
        except Exception as exc:  # a PDF failure must not sink the research run
            logger.warning("PDF generation failed: %s", exc)

    return 0


if __name__ == "__main__":
    sys.exit(main())
