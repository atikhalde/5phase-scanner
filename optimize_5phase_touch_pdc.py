#!/usr/bin/env python3
"""
Optimization study for the 5-Phase Breakout + EMA9/EMA15 Touch + PDC engine.

One candidate-generation pass over the universe (signal logic mirrors
``backtest_5phase_touch_pdc`` exactly — the study validates its base variant
trade-for-trade against the engine), then combinatorial evaluation of:

  ENTRY   touch definition (both EMAs / EMA9 / either), wait window
          (4/7/10/15 bars, min-wait>=8), PDC definition (next-bar strict,
          next-bar PDC-only, within-2-bars, touch-day), rally-by-entry gate,
          entry-price band, risk band, and feature filters (breakout volume,
          Dry90, anchor extension, breakout-day gain, entry volume).
  SL      swing low (+buffer variants), breakout-low, anchor level,
          ATR multiples (1.5/2.0/2.5), fixed -8%, tight-struct, EMA9 level.
  TRAIL   EMA9 (engine default), EMA15, none.
  HOLD    3/5/10/15/20/30 sessions.

Selection discipline (anti-overfit): a configuration only qualifies as an
"edge" if it is positive on BOTH the in-sample half (entries < 2024-01-01)
and the out-of-sample half (>= 2024-01-01) net of the 0.25% round-trip cost,
with >= 60 closed trades. Among qualifiers we rank by
min(IS, OOS) expectancy — the worst half decides. The winner gets a
bootstrap 95% CI and a t-stat. The number of configurations tried is printed
in the report so the multiple-testing burden is visible.

Usage:
    python optimize_5phase_touch_pdc.py --data-dir /tmp/eod2_data/daily --years 5
    python optimize_5phase_touch_pdc.py --data-dir ./daily --symbols RELIANCE,TCS
    python optimize_5phase_touch_pdc.py --data-dir ./daily --max-symbols 200  # smoke
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest_5phase_touch_pdc import (  # noqa: E402
    TouchPdcParams,
    _floor_tick,
    _fmt_dt,
    _simulate_forward,
    backtest_symbol_5phase_touch_pdc,
    compute_ema_pairs,
    is_oos_split,
    load_daily_csv,
    normalize_daily,
)
from scanner import ANCHOR_HISTORY_FLOOR, _is_phase3_breakout_bar, prepare_df  # noqa: E402

logger = logging.getLogger("optimize_5phase_touch_pdc")
COST_PCT = 0.25
GEN_MAX_WAIT = 15  # candidates generated with the widest window; filters narrow it


# --------------------------------------------------------------------------- #
#  Candidate generation (mirrors the engine's signal loop)
# --------------------------------------------------------------------------- #
@dataclass
class Candidate:
    symbol: str
    breakout_idx: int
    breakout_date: str
    anchor_high: float
    days_since: int
    dry90: int
    vol_break: float
    breakout_close: float
    breakout_high: float
    breakout_low: float
    brk_day_close_pct: float
    close_vs_anchor_pct: float
    touch_def: str            # both | ema9 | either
    entry_def: str            # pdc1 | pdc_nema | pdc_any2 | touchday
    touch_idx: int
    touch_ema: str
    entry_idx: int
    entry_date: str
    entry_price: float
    wait_days: int
    rally_by_entry: bool
    swing_low: float
    atr_entry: float
    ema9_entry: float
    entry_vol_ratio: Optional[float]
    touch_vol_ratio: Optional[float]


def _atr14(highs, lows, closes) -> np.ndarray:
    n = len(closes)
    tr = np.empty(n, dtype=float)
    if n:
        tr[0] = highs[0] - lows[0]
        if n > 1:
            tr[1:] = np.maximum(highs[1:] - lows[1:],
                                 np.maximum(np.abs(highs[1:] - closes[:-1]),
                                            np.abs(lows[1:] - closes[:-1])))
    return pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy(dtype=float)


def collect_candidates(symbol: str, df: pd.DataFrame, start_ts, end_ts):
    """Returns (candidates, arrays) — arrays kept for exit simulation."""
    norm = normalize_daily(df)
    if len(norm) < 200:
        return [], None
    prep = prepare_df(norm)
    n = len(prep)
    o = prep["Open"].to_numpy(dtype=float)
    h = prep["High"].to_numpy(dtype=float)
    l = prep["Low"].to_numpy(dtype=float)
    c = prep["Close"].to_numpy(dtype=float)
    vr = prep["VolRatio"].to_numpy(dtype=float)
    dates_ts = pd.to_datetime(prep["Date"]).to_numpy()
    dates_str = [_fmt_dt(ts) for ts in dates_ts]
    ema9, ema15 = compute_ema_pairs(c, 9, 15)
    atr = _atr14(h, l, c)
    last90_max = pd.Series(c).rolling(90, min_periods=90).max().shift(1).to_numpy(dtype=float)
    arrays = {"o": o, "h": h, "l": l, "c": c, "ema9": ema9, "ema15": ema15,
              "dates_str": dates_str}

    out: List[Candidate] = []
    for g in range(180, n):
        bar_ts = pd.Timestamp(dates_ts[g])
        if start_ts is not None and bar_ts < start_ts:
            continue
        if end_ts is not None and bar_ts > end_ts:
            break
        if not np.isnan(last90_max[g]) and c[g] <= last90_max[g]:
            continue
        bo = _is_phase3_breakout_bar(prep, g, dry_thresh=8, vol_break=1.5)
        if bo is None:
            continue
        if c[g] <= 100.0:  # engine min_signal_price default
            continue
        prev_c = float(c[g - 1])
        if prev_c <= 0:
            continue
        win_end = min(n - 1, g + GEN_MAX_WAIT)

        # First touch under each definition.
        touches: Dict[str, Optional[Tuple[int, str]]] = {"both": None, "ema9": None, "either": None}
        for j in range(g + 1, win_end + 1):
            hit9 = bool(l[j] <= ema9[j])
            hit15 = bool(l[j] <= ema15[j])
            lbl = "EMA9/EMA15" if (hit9 and hit15) else ("EMA9" if hit9 else "EMA15")
            if touches["ema9"] is None and hit9:
                touches["ema9"] = (j, lbl)
            if touches["either"] is None and (hit9 or hit15):
                touches["either"] = (j, lbl)
            if touches["both"] is None and hit9 and hit15:
                touches["both"] = (j, lbl)
            if all(v is not None for v in touches.values()):
                break

        for touch_def, found in touches.items():
            if found is None:
                continue
            t_idx, t_lbl = found
            entries: Dict[str, Optional[int]] = {"pdc1": None, "pdc_nema": None,
                                                 "pdc_any2": None, "touchday": None}
            j1 = t_idx + 1
            if j1 <= win_end and j1 < n:
                if c[j1] > ema9[j1] and c[j1] > c[t_idx]:
                    entries["pdc1"] = j1
                if c[j1] > c[t_idx]:
                    entries["pdc_nema"] = j1
            for j in (t_idx + 1, t_idx + 2):
                if j <= win_end and j < n and c[j] > ema9[j] and c[j] > c[j - 1]:
                    entries["pdc_any2"] = j
                    break
            if c[t_idx] > ema9[t_idx] and c[t_idx] > c[t_idx - 1]:
                entries["touchday"] = t_idx

            rally_high = float(np.max(h[g + 1: t_idx + 1])) if t_idx > g else 0.0
            for entry_def, e_idx in entries.items():
                if e_idx is None:
                    continue
                rh = float(np.max(h[g + 1: e_idx + 1])) if e_idx > g else float(h[g])
                out.append(Candidate(
                    symbol=symbol, breakout_idx=g, breakout_date=dates_str[g],
                    anchor_high=float(bo["anchor_high"]), days_since=int(bo["days_since"]),
                    dry90=int(bo["dry90"]), vol_break=float(bo["vol_break"]),
                    breakout_close=float(c[g]), breakout_high=float(h[g]),
                    breakout_low=float(l[g]),
                    brk_day_close_pct=round((float(c[g]) / prev_c - 1.0) * 100.0, 2),
                    close_vs_anchor_pct=round((float(c[g]) / float(bo["anchor_high"]) - 1.0) * 100.0, 2),
                    touch_def=touch_def, entry_def=entry_def,
                    touch_idx=t_idx, touch_ema=t_lbl, entry_idx=int(e_idx),
                    entry_date=dates_str[e_idx], entry_price=float(c[e_idx]),
                    wait_days=int(e_idx - g),
                    rally_by_entry=bool(rh > float(h[g]) * 1.01),
                    swing_low=float(np.min(l[g + 1: e_idx + 1])),
                    atr_entry=float(atr[e_idx]), ema9_entry=float(ema9[e_idx]),
                    entry_vol_ratio=(round(float(vr[e_idx]), 3) if math.isfinite(float(vr[e_idx])) else None),
                    touch_vol_ratio=(round(float(vr[t_idx]), 3) if math.isfinite(float(vr[t_idx])) else None),
                ))
    return out, arrays


# --------------------------------------------------------------------------- #
#  Exit simulation variants
# --------------------------------------------------------------------------- #
def sl_init_for(cand: Candidate, kind: str, buffer_pct: float, atr_mult: float) -> float:
    e = cand.entry_price
    if kind == "swing":
        return _floor_tick(cand.swing_low * (1.0 - buffer_pct / 100.0))
    if kind == "swing_wide":
        return _floor_tick(cand.swing_low * (1.0 - 0.5 / 100.0))
    if kind == "brk_low":
        return _floor_tick(cand.breakout_low * (1.0 - 0.02 / 100.0))
    if kind == "anchor":
        return _floor_tick(cand.anchor_high * (1.0 - 0.02 / 100.0))
    if kind == "atr":
        return e - atr_mult * cand.atr_entry
    if kind == "pct8":
        return e * 0.92
    if kind == "ema9":
        return _floor_tick(cand.ema9_entry * (1.0 - 0.02 / 100.0))
    if kind == "tight_struct":
        s_atr = e - 1.75 * cand.atr_entry
        s_pb = cand.swing_low - 0.35 * cand.atr_entry
        sl = max(s_atr, s_pb)
        floor_sl = e - 0.90 * cand.atr_entry
        return min(sl, floor_sl)
    raise ValueError(f"unknown sl kind {kind!r}")


@dataclass
class Spec:
    label: str
    touch_def: str = "both"
    entry_def: str = "pdc1"
    max_wait: int = 10
    min_wait: int = 0
    rally: bool = False
    entry_min: float = 100.0
    entry_max: float = 2000.0
    risk_lo: float = 5.0
    risk_hi: float = 12.0
    sl_kind: str = "swing"
    sl_buffer: float = 0.02
    atr_mult: float = 2.0
    trail: str = "ema9"      # ema9 | ema15 | none
    hold: int = 5
    feat: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    # feat keys: vol_break, dry90, close_vs_anchor, brk_day_close, entry_vol, entry_price


def _passes_feat(cand: Candidate, feat: Dict[str, Tuple[float, float]]) -> bool:
    vals = {
        "vol_break": cand.vol_break, "dry90": cand.dry90,
        "close_vs_anchor": cand.close_vs_anchor_pct,
        "brk_day_close": cand.brk_day_close_pct,
        "entry_vol": cand.entry_vol_ratio, "entry_price": cand.entry_price,
        "wait": cand.wait_days, "risk_fixed": None,
    }
    for k, (lo, hi) in feat.items():
        v = vals.get(k)
        if v is None or v < lo or v > hi:
            return False
    return True


def evaluate(spec: Spec, cands_by_sym: Dict[str, List[Candidate]],
             arrays_by_sym: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Apply spec to candidates with engine-identical cooldown semantics."""
    trades: List[Dict[str, Any]] = []
    for sym, cands in cands_by_sym.items():
        arr = arrays_by_sym.get(sym)
        if arr is None:
            continue
        pool = [cd for cd in cands
                if cd.touch_def == spec.touch_def and cd.entry_def == spec.entry_def
                and spec.min_wait <= cd.wait_days <= spec.max_wait
                and (cd.rally_by_entry or not spec.rally)
                and spec.entry_min <= cd.entry_price <= (spec.entry_max or float("inf"))]
        pool.sort(key=lambda cd: (cd.breakout_idx, cd.entry_idx))
        if spec.trail == "ema9":
            trail_arr = arr["ema9"]
        elif spec.trail == "ema15":
            trail_arr = arr["ema15"]
        else:
            trail_arr = np.full(len(arr["c"]), -np.inf)
        cooldown = -1
        for cd in pool:
            if cd.breakout_idx <= cooldown:
                continue
            if not _passes_feat(cd, spec.feat):
                continue
            sl = sl_init_for(cd, spec.sl_kind, spec.sl_buffer, spec.atr_mult)
            if sl <= 0 or sl >= cd.entry_price:
                continue
            risk_pct = (cd.entry_price - sl) / cd.entry_price * 100.0
            if risk_pct < spec.risk_lo or risk_pct > spec.risk_hi:
                continue
            sim, exit_idx = _simulate_forward(
                arr["o"], arr["h"], arr["l"], arr["c"], arr["dates_str"],
                cd.entry_idx, cd.entry_price, sl, trail_arr, 0.02, spec.hold,
            )
            risk_ps = max(cd.entry_price - sl, cd.entry_price * 0.005)
            trades.append({
                "symbol": sym, "breakout_date": cd.breakout_date,
                "entry_date": cd.entry_date, "exit_date": arr["dates_str"][exit_idx],
                "entry_price": cd.entry_price, "sl_price": round(sl, 2),
                "risk_pct": round(risk_pct, 2), "wait_days": cd.wait_days,
                "outcome": sim["outcome"], "return_pct": float(sim["ret_pct"]),
                "net_pct": round(float(sim["ret_pct"]) - COST_PCT, 4),
                "r_multiple": round((sim["exit_price"] - cd.entry_price) / risk_ps, 3),
                "hold_days": int(exit_idx - cd.entry_idx),
                "cand": cd,
            })
            cooldown = exit_idx
    trades.sort(key=lambda t: (t["entry_date"], t["symbol"]))
    return trades


# --------------------------------------------------------------------------- #
#  Stats
# --------------------------------------------------------------------------- #
def _pf(vals: Iterable[float]) -> float:
    arr = np.asarray(list(vals), dtype=float)
    if len(arr) == 0:
        return 0.0
    gp = float(np.sum(arr[arr > 0])); gl = float(abs(np.sum(arr[arr <= 0])))
    return round(gp / gl, 2) if gl > 0 else (99.9 if gp > 0 else 0.0)


def _stats(trades: List[Dict[str, Any]], spec: Spec) -> Dict[str, Any]:
    closed = [t for t in trades if t["outcome"] != "OPEN"]
    gross = np.array([t["return_pct"] for t in closed], dtype=float)
    net = np.array([t["net_pct"] for t in closed], dtype=float)

    class _Shim:  # adapt dicts to engine's is_oos_split (uses .entry_date)
        pass
    shims = []
    for t in closed:
        s = _Shim(); s.entry_date = t["entry_date"]; s.symbol = t["symbol"]; s.net = t["net_pct"]; s.gross = t["return_pct"]
        shims.append(s)
    is_s, oos_s = is_oos_split(shims)  # type: ignore[arg-type]
    def _avg(rows, attr):
        return round(float(np.mean([getattr(r, attr) for r in rows])), 4) if rows else None
    n = len(closed)
    tstat = None
    if n > 1 and float(np.std(net, ddof=1)) > 0:
        tstat = round(float(np.mean(net) / (np.std(net, ddof=1) / math.sqrt(n))), 2)
    return {
        "label": spec.label, "spec": asdict(spec),
        "n_trades": len(trades), "n_closed": n,
        "open": len(trades) - n,
        "win_pct": round(float(np.mean(gross > 0) * 100.0), 1) if n else 0.0,
        "avg_gross_pct": round(float(np.mean(gross)), 4) if n else None,
        "avg_net_pct": round(float(np.mean(net)), 4) if n else None,
        "pf_gross": _pf(gross), "pf_net": _pf(net),
        "avg_r": round(float(np.mean([t["r_multiple"] for t in closed])), 3) if n else None,
        "is_n": len(is_s), "oos_n": len(oos_s),
        "is_avg_net_pct": _avg(is_s, "net"), "oos_avg_net_pct": _avg(oos_s, "net"),
        "t_stat_net": tstat,
    }


def _qualifies(row: Dict[str, Any], min_n: int = 60) -> bool:
    return (row["n_closed"] >= min_n and row["is_avg_net_pct"] is not None
            and row["oos_avg_net_pct"] is not None
            and row["is_avg_net_pct"] > 0 and row["oos_avg_net_pct"] > 0)


def _rank_key(row: Dict[str, Any]):
    worst = min(row["is_avg_net_pct"] or -99.0, row["oos_avg_net_pct"] or -99.0)
    return (1 if _qualifies(row) else 0, worst, row["pf_net"], row["n_closed"])


def bootstrap_ci(trades: List[Dict[str, Any]], seed: int = 7, reps: int = 2000) -> Tuple[Optional[float], Optional[float]]:
    net = np.array([t["net_pct"] for t in trades if t["outcome"] != "OPEN"], dtype=float)
    if len(net) < 10:
        return None, None
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(net, size=len(net), replace=True))) for _ in range(reps)]
    return round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)


# --------------------------------------------------------------------------- #
#  Grids
# --------------------------------------------------------------------------- #
def base_spec() -> Spec:
    return Spec(label="base")


def ofat_specs() -> List[Spec]:
    b = base_spec()
    specs = [b]
    def add(label, **kw):
        specs.append(Spec(**{**asdict(b), **kw, "label": label}))
    # entry definition
    for td in ("ema9", "either"):
        add(f"touch_{td}", touch_def=td)
    for ed in ("pdc_nema", "pdc_any2", "touchday"):
        add(f"entry_{ed}", entry_def=ed)
    for w in (4, 7, 15):
        add(f"wait{w}", max_wait=w)
    add("minwait8", min_wait=8)
    add("rally_on", rally=True)
    add("entry_ge500", entry_min=500.0)
    add("entry_ge1000", entry_min=1000.0)
    add("entry_no_max", entry_max=0.0)
    # risk band (on base SL)
    add("risk_3_25", risk_lo=3.0, risk_hi=25.0)
    add("risk_8_25", risk_lo=8.0, risk_hi=25.0)
    add("risk_8_12", risk_lo=8.0, risk_hi=12.0)
    add("risk_none", risk_lo=0.0, risk_hi=100.0)
    # feature filters
    add("feat_volbreak_le2", feat={"vol_break": (0.0, 2.0)})
    add("feat_dry90_lt15", feat={"dry90": (0.0, 14.0)})
    add("feat_anchor_ext_le2", feat={"close_vs_anchor": (-99.0, 2.0)})
    add("feat_brkday_le5", feat={"brk_day_close": (-99.0, 5.0)})
    add("feat_entryvol_1_15", feat={"entry_vol": (1.0, 1.5)})
    add("feat_entryprice_ge1000", feat={"entry_price": (1000.0, 1e9)})
    # SL variants (risk band re-applied on each variant's own risk)
    for kind, kw in [("swing_wide", {}), ("brk_low", {}), ("anchor", {}),
                     ("atr", {"atr_mult": 1.5}), ("atr", {"atr_mult": 2.5}),
                     ("pct8", {}), ("ema9", {}), ("tight_struct", {})]:
        lbl = f"sl_{kind}" + (f"_{kw['atr_mult']}" if kw else "")
        add(lbl, sl_kind=kind, **kw)
    # trail + hold
    add("trail_ema15", trail="ema15")
    add("trail_none", trail="none")
    for hd in (3, 10, 15, 20, 30):
        add(f"hold{hd}", hold=hd)
    return specs


def combo_specs(ofat_rows: List[Dict[str, Any]]) -> List[Spec]:
    def _top(group_labels, kinds, k):
        rows = [r for r in ofat_rows if r["label"] in group_labels]
        rows.sort(key=_rank_key, reverse=True)
        picked = []
        for r in rows:
            v = r["spec"].get(kinds)
            if v not in picked:
                picked.append(v)
            if len(picked) >= k:
                break
        return picked
    sl_labels = [l for l in (r["label"] for r in ofat_rows) if l.startswith("sl_")]
    hold_labels = [l for l in (r["label"] for r in ofat_rows) if l.startswith("hold")]
    top_sl = _top(sl_labels, "sl_kind", 3) or ["swing"]
    top_sl_mult = {}
    for r in ofat_rows:
        if r["label"].startswith("sl_atr"):
            top_sl_mult.setdefault(r["spec"]["sl_kind"], r["spec"]["atr_mult"])
    top_hold = _top(hold_labels, "hold", 2) or [10]
    specs = []
    for touch_def in ("both", "either"):
        for rally in (False, True):
            for max_wait, min_wait in ((10, 0), (15, 0), (10, 8)):
                for sl_kind in top_sl:
                    for hold in top_hold:
                        for trail in ("ema9", "none"):
                            specs.append(Spec(
                                label=f"combo_{touch_def}_{'rally' if rally else 'norally'}_w{max_wait}m{min_wait}_{sl_kind}_h{hold}_{trail}",
                                touch_def=touch_def, rally=rally, max_wait=max_wait,
                                min_wait=min_wait, sl_kind=sl_kind,
                                atr_mult=float(top_sl_mult.get(sl_kind, 2.0)) if sl_kind == "atr" else 2.0,
                                hold=int(hold), trail=trail,
                            ))
    return specs


# --------------------------------------------------------------------------- #
#  Report
# --------------------------------------------------------------------------- #
def _fmt_pct(v: Any) -> str:
    return "-" if v is None else f"{v:+.2f}%"


def build_markdown(results: Dict[str, Any]) -> str:
    w = results.get("winner")
    lines = [
        "# 5-Phase Touch + PDC — Optimization Study",
        "",
        f"Window {results['period']} · symbols {results['symbols']} · "
        f"candidates {results['n_candidates']} · parity mismatches vs engine: {results['parity_mismatches']} "
        f"(first {results['parity_symbols']} symbols)",
        "",
        "Selection rule: qualifies only if net expectancy > 0 on BOTH halves "
        "(IS entries <2024-01-01, OOS >=2024-01-01) with >=60 closed trades; "
        "ranked by min(IS, OOS).",
        "",
    ]
    if w:
        ci = w.get("bootstrap_ci_net_pct") or [None, None]
        lines += [
            "## Winner",
            "",
            f"**{w['label']}** — {w.get('desc', '')}",
            "",
            f"- Closed n={w['n_closed']} (open {w['open']}), win {w['win_pct']:.1f}%, "
            f"avg net {w['avg_net_pct']:+.2f}%, PFnet {w['pf_net']:.2f}, avgR {w['avg_r']}",
            f"- IS n={w['is_n']} avgNet {_fmt_pct(w['is_avg_net_pct'])} · "
            f"OOS n={w['oos_n']} avgNet {_fmt_pct(w['oos_avg_net_pct'])}",
            f"- Bootstrap 95% CI (mean net): [{ci[0]}, {ci[1]}] · t={w['t_stat_net']}",
            "",
            "Spec: `" + json.dumps({k: v for k, v in w["spec"].items() if k != "label"}) + "`",
            "",
            "Yearly (closed):",
            "",
            "| Year | n | Win% | AvgNet% | PF |",
            "|---|---:|---:|---:|---:|",
        ]
        for yr, s in sorted(w.get("by_year", {}).items()):
            lines.append(f"| {yr} | {s['n']} | {s['win_pct']:.1f}% | {s['avg_net_pct']:+.2f}% | {s['pf']:.2f} |")
        lines.append("")
    else:
        lines += ["## Winner\n\n**No configuration qualified** (positive IS and OOS with n>=60). "
                  "Best-effort rows are in the tables below — treat any positive slice as unproven.\n"]
    for title, key in [("One-factor-at-a-time (vs base)", "ofat"), ("Combo grid (top 20 by selection rule)", "combo_top")]:
        lines += [f"## {title}", "",
                  "| Variant | n | Win% | AvgNet% | PFnet | IS avgNet% | OOS avgNet% | Qualifies |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for r in results.get(key, []):
            lines.append(f"| {r['label']} | {r['n_closed']} | {r['win_pct']:.1f}% | {_fmt_pct(r['avg_net_pct'])} "
                         f"| {r['pf_net']:.2f} | {_fmt_pct(r['is_avg_net_pct'])} (n={r['is_n']}) "
                         f"| {_fmt_pct(r['oos_avg_net_pct'])} (n={r['oos_n']}) | {'YES' if r.get('qualifies') else ''} |")
        lines.append("")
    lines += [
        "## Caveats",
        "",
        f"- Configurations evaluated: {results['n_evaluated']} (multiple-testing burden is real; "
        "the winner was selected on this same data — expect shrinkage out-of-sample).",
        "- Entry/SL/hold/filter winners were selected on 2021–2026 data; require fresh-data "
        "confirmation before live use. Cooldown in combo evaluation matches the engine; "
        "SL-variant exits reuse existing entry sets (same-candidate resimulation).",
        "- Costs: flat 0.25% round-trip; slippage on gapped-through stops modelled at the open.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="5-Phase Touch+PDC optimization study")
    ap.add_argument("--data-dir", type=str, default="")
    ap.add_argument("--symbols", type=str, default="")
    ap.add_argument("--years", type=int, default=5)
    ap.add_argument("--start", type=str, default="")
    ap.add_argument("--end", type=str, default="")
    ap.add_argument("--max-symbols", type=int, default=0)
    ap.add_argument("--no-combos", action="store_true", help="Skip the combo grid (OFAT only)")
    ap.add_argument("--validate-symbols", type=int, default=300)
    ap.add_argument("--out-md", type=str, default="output/backtest/5phase_touch_pdc_optimization.md")
    ap.add_argument("--out-json", type=str, default="output/backtest/5phase_touch_pdc_optimization.json")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    end_ts = pd.Timestamp(args.end) if args.end else pd.Timestamp(date.today())
    start_ts = pd.Timestamp(args.start) if args.start else end_ts - pd.Timedelta(days=int(args.years) * 365)
    load_since = ANCHOR_HISTORY_FLOOR  # shared floor: identical anchor depth in every backtest
    start_str, end_str = start_ts.strftime("%Y-%m-%d"), end_ts.strftime("%Y-%m-%d")

    frames: Dict[str, pd.DataFrame] = {}
    if args.data_dir:
        paths = sorted(Path(args.data_dir).glob("*.csv"))
        if args.symbols:
            want = {s.strip().lower() for s in args.symbols.split(",") if s.strip()}
            paths = [p for p in paths if p.stem.lower().removesuffix(".ns") in want]
        if args.max_symbols > 0:
            paths = paths[: int(args.max_symbols)]
        for p in paths:
            df = load_daily_csv(p, since=load_since, until=end_str)
            if df is not None and len(df) >= 200:
                frames[p.stem.upper().replace(".NS", "")] = df
    elif args.symbols:
        from backtest_5phase_touch_pdc import fetch_yfinance_daily
        for s in args.symbols.split(","):
            s = s.strip().upper().removesuffix(".NS")
            if not s:
                continue
            df = fetch_yfinance_daily(s, load_since, end_str)
            if df is not None and len(df) >= 200:
                frames[s] = df
    else:
        ap.error("Provide --data-dir or --symbols")
    print(f"Loaded {len(frames)} symbols; signalling {start_str}..{end_str}")

    cands_by_sym: Dict[str, List[Candidate]] = {}
    arrays_by_sym: Dict[str, Dict[str, Any]] = {}
    for i, (sym, df) in enumerate(frames.items(), start=1):
        cands, arrays = collect_candidates(sym, df, start_ts, end_ts)
        if arrays is not None:
            cands_by_sym[sym] = cands
            arrays_by_sym[sym] = arrays
        if i % 500 == 0:
            logger.info("collected %d/%d symbols", i, len(frames))
    n_cands = sum(len(v) for v in cands_by_sym.values())
    print(f"Candidates: {n_cands}")

    # Parity: study base spec vs engine on the first N symbols.
    parity_mismatches = -1
    val_syms = list(frames)[: int(args.validate_symbols)] if args.validate_symbols > 0 else []
    if val_syms:
        sub_c = {s: cands_by_sym[s] for s in val_syms if s in cands_by_sym}
        sub_a = {s: arrays_by_sym[s] for s in val_syms if s in arrays_by_sym}
        mine = evaluate(base_spec(), sub_c, sub_a)
        theirs = []
        for s in val_syms:
            theirs.extend(backtest_symbol_5phase_touch_pdc(
                s, s, frames[s], TouchPdcParams(), start_date=start_str, end_date=end_str))
        def _key_m(t):
            return (t["symbol"], t["breakout_date"], t["entry_date"], t["exit_date"], t["outcome"])
        def _key_t(t):
            return (t.symbol, t.breakout_date, t.entry_date, t.exit_date, t.outcome)
        parity_mismatches = len(set(map(_key_m, mine)) ^ set(map(_key_t, theirs)))
        print(f"Parity vs engine on {len(val_syms)} symbols: study trades={len(mine)} "
              f"engine trades={len(theirs)} mismatches={parity_mismatches}")

    # OFAT
    ofat_rows, ofat_trades = [], {}
    for spec in ofat_specs():
        tr = evaluate(spec, cands_by_sym, arrays_by_sym)
        row = _stats(tr, spec)
        row["qualifies"] = _qualifies(row)
        ofat_rows.append(row); ofat_trades[spec.label] = tr
    all_rows = list(ofat_rows)

    combo_rows = []
    if not args.no_combos:
        for spec in combo_specs(ofat_rows):
            tr = evaluate(spec, cands_by_sym, arrays_by_sym)
            row = _stats(tr, spec)
            row["qualifies"] = _qualifies(row)
            combo_rows.append(row); all_rows.append(row)
    combo_rows_sorted = sorted(combo_rows, key=_rank_key, reverse=True)

    qualified = [r for r in all_rows if r.get("qualifies")]
    winner_spec_label = None
    winner_payload = None
    if qualified:
        best = max(qualified, key=_rank_key)
        winner_spec_label = best["label"]
        # rebuild winner trades (from OFAT cache or re-evaluate combo)
        if winner_spec_label in ofat_trades:
            wtr = ofat_trades[winner_spec_label]
        else:
            spec = next(s for s in combo_specs(ofat_rows) if s.label == winner_spec_label)
            wtr = evaluate(spec, cands_by_sym, arrays_by_sym)
        by_year: Dict[str, Dict[str, Any]] = {}
        for t in [x for x in wtr if x["outcome"] != "OPEN"]:
            yr = t["entry_date"][:4]
            d = by_year.setdefault(yr, {"rets": []})
            d["rets"].append(t["net_pct"])
        by_year_clean = {}
        for yr, d in sorted(by_year.items()):
            arr = np.array(d["rets"], dtype=float)
            by_year_clean[yr] = {"n": int(len(arr)),
                                 "win_pct": round(float(np.mean(arr > 0) * 100.0), 1),
                                 "avg_net_pct": round(float(np.mean(arr)), 4),
                                 "pf": _pf(arr)}
        lo, hi = bootstrap_ci(wtr)
        winner_payload = dict(best)
        winner_payload["bootstrap_ci_net_pct"] = [lo, hi]
        winner_payload["by_year"] = by_year_clean
        winner_payload["desc"] = "selected by min(IS,OOS) net expectancy among qualifiers"

    results = {
        "period": f"{start_str}..{end_str}", "symbols": len(frames),
        "n_candidates": n_cands, "n_evaluated": len(all_rows),
        "parity_mismatches": parity_mismatches, "parity_symbols": len(val_syms),
        "winner": winner_payload,
        "ofat": ofat_rows,
        "combo_top": combo_rows_sorted[:20],
    }
    md = build_markdown(results)
    out_md = Path(args.out_md); out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    out_json = Path(args.out_json)
    out_json.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(md)
    print(f"Wrote {out_md} and {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
