#!/usr/bin/env python3
"""
Follow-up study on the `edge` preset (see optimize_5phase_touch_pdc.py):

1) WINNER ANALYSIS — every closed trade of the current edge preset split into
   money-winners (net > 0) vs losers; per-feature means/medians and bucket
   tables (risk %, Dry90, anchor extension, breakout-day gain, entry volume,
   wait, ATR%, touch type...) with IS/OOS split per bucket.
2) REDUCED-RISK GRID — the edge context (either-EMA touch, wait 8-10, rally
   gate, wide swing SL, no trail, hold 10) with every (min_risk, max_risk)
   band with max < 12 (plus wider reference bands). Engine "risk %" is the
   entry-to-stop distance, so this tests *tighter stop-distance* selection.
3) TRAIT FILTERS — a small pre-registered set of winner-trait filters layered
   on the current band and on the best reduced-risk band.

Selection discipline matches the first study: qualify = net expectancy > 0 on
both IS (<2024) and OOS (>=2024) with >=60 closed trades, ranked by
min(IS, OOS). Equity/DD use the engine's models (10% fixed allocation and
1% risk-parity, 25% cap, compounded in entry-date order, net of cost).

Usage:
    python optimize_5phase_edge_risk.py --data-dir /tmp/eod2_data/daily --years 5
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest_5phase_touch_pdc import load_daily_csv  # noqa: E402
from scanner import ANCHOR_HISTORY_FLOOR  # noqa: E402
from optimize_5phase_touch_pdc import (  # noqa: E402
    COST_PCT,
    Candidate,
    Spec,
    _pf,
    _qualifies,
    _stats,
    collect_candidates,
    evaluate,
)

logger = logging.getLogger("optimize_5phase_edge_risk")


# --------------------------------------------------------------------------- #
#  Specs / equity
# --------------------------------------------------------------------------- #
def edge_spec(label: str, risk_lo: float = 5.0, risk_hi: float = 12.0, **kw) -> Spec:
    base = dict(touch_def="either", entry_def="pdc1", min_wait=8, max_wait=10,
                rally=True, entry_min=100.0, entry_max=2000.0,
                sl_kind="swing_wide", trail="none", hold=10)
    base.update(kw)
    return Spec(label=label, risk_lo=float(risk_lo), risk_hi=float(risk_hi), **base)


def equity_stats(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Engine equity models: 10% fixed alloc; 1% risk-parity (25% cap)."""
    closed = [t for t in trades if t["outcome"] != "OPEN"]
    closed.sort(key=lambda t: (t["entry_date"], t["symbol"]))

    def _run(frac_fn):
        eq, peak, maxdd = 100000.0, 100000.0, 0.0
        for t in closed:
            eq *= (1.0 + frac_fn(t) * float(t["net_pct"]) / 100.0)
            peak = max(peak, eq)
            maxdd = min(maxdd, (eq / peak - 1.0) * 100.0)
        return round(eq, 2), round(maxdd, 2)

    fin10, dd10 = _run(lambda t: 0.10)
    finrp, ddrp = _run(lambda t: min(0.01 / (float(t["risk_pct"]) / 100.0), 0.25))
    return {"eq10_final": fin10, "eq10_maxdd_pct": dd10,
            "eqrp_final": finrp, "eqrp_maxdd_pct": ddrp}


def row_of(spec: Spec, trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    row = _stats(trades, spec)
    row["qualifies"] = _qualifies(row)
    risks = [float(t["risk_pct"]) for t in trades if t["outcome"] != "OPEN"]
    row["mean_risk_pct"] = round(float(np.mean(risks)), 2) if risks else None
    row["median_risk_pct"] = round(float(np.median(risks)), 2) if risks else None
    row.update(equity_stats(trades))
    return row


# --------------------------------------------------------------------------- #
#  Winner analysis helpers
# --------------------------------------------------------------------------- #
def trade_features(t: Dict[str, Any]) -> Dict[str, Any]:
    cd: Candidate = t["cand"]
    return {
        "risk_pct": float(t["risk_pct"]),
        "wait_days": float(cd.wait_days),
        "dry90": float(cd.dry90),
        "days_since": float(cd.days_since),
        "vol_break": float(cd.vol_break),
        "close_vs_anchor_pct": float(cd.close_vs_anchor_pct),
        "brk_day_close_pct": float(cd.brk_day_close_pct),
        "entry_vol_ratio": (None if cd.entry_vol_ratio is None else float(cd.entry_vol_ratio)),
        "touch_vol_ratio": (None if cd.touch_vol_ratio is None else float(cd.touch_vol_ratio)),
        "entry_price": float(cd.entry_price),
        "atr_pct": round(float(cd.atr_entry) / float(cd.entry_price) * 100.0, 3) if cd.entry_price else None,
        "entry_vs_ema9_pct": round((float(cd.entry_price) / float(cd.ema9_entry) - 1.0) * 100.0, 3) if cd.ema9_entry else None,
        "pullback_depth_pct": round((float(cd.breakout_close) / float(cd.swing_low) - 1.0) * 100.0, 3) if cd.swing_low else None,
        "touch_ema": cd.touch_ema,
    }


def _is_oos_avg(trades: List[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
    isv = [t["net_pct"] for t in trades if t["entry_date"] < "2024-01-01"]
    osv = [t["net_pct"] for t in trades if t["entry_date"] >= "2024-01-01"]
    return (round(float(np.mean(isv)), 4) if isv else None,
            round(float(np.mean(osv)), 4) if osv else None)


def bucket_table(trades: List[Dict[str, Any]], feat: str,
                 bins: List[Tuple[str, float, float]]) -> List[Dict[str, Any]]:
    rows = []
    for label, lo, hi in bins:
        sel = []
        for t in trades:
            v = trade_features(t).get(feat)
            if v is None:
                continue
            if lo <= float(v) < hi:
                sel.append(t)
        net = np.array([t["net_pct"] for t in sel], dtype=float)
        isa, osa = _is_oos_avg(sel)
        rows.append({
            "bucket": label, "n": len(sel),
            "win_pct": round(float(np.mean(net > 0) * 100.0), 1) if len(sel) else None,
            "avg_net_pct": round(float(np.mean(net)), 4) if len(sel) else None,
            "pf_net": _pf(net) if len(sel) else None,
            "is_avg_net_pct": isa, "oos_avg_net_pct": osa,
        })
    return rows


def winner_loser_table(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    closed = [t for t in trades if t["outcome"] != "OPEN"]
    winners = [t for t in closed if t["net_pct"] > 0]
    losers = [t for t in closed if t["net_pct"] <= 0]
    feats = ["risk_pct", "wait_days", "dry90", "days_since", "vol_break",
             "close_vs_anchor_pct", "brk_day_close_pct", "entry_vol_ratio",
             "touch_vol_ratio", "entry_price", "atr_pct", "entry_vs_ema9_pct",
             "pullback_depth_pct"]
    out: Dict[str, Any] = {"n_winners": len(winners), "n_losers": len(losers), "features": {}}
    for f in feats:
        def _mm(rows):
            vals = [trade_features(t)[f] for t in rows]
            vals = [float(v) for v in vals if v is not None]
            if not vals:
                return None, None
            return round(float(np.mean(vals)), 3), round(float(np.median(vals)), 3)
        wm, wmed = _mm(winners)
        lm, lmed = _mm(losers)
        out["features"][f] = {"winner_mean": wm, "winner_median": wmed,
                              "loser_mean": lm, "loser_median": lmed}
    # categorical touch type
    cat: Dict[str, Dict[str, Any]] = {}
    for t in closed:
        k = trade_features(t)["touch_ema"]
        d = cat.setdefault(k, {"n": 0, "net": []})
        d["n"] += 1
        d["net"].append(float(t["net_pct"]))
    out["touch_ema"] = {k: {"n": v["n"], "win_pct": round(float(np.mean(np.array(v["net"]) > 0) * 100.0), 1),
                            "avg_net_pct": round(float(np.mean(v["net"])), 4)}
                        for k, v in sorted(cat.items())}
    # outcome split + R stats
    def _grp(rows):
        net = np.array([t["net_pct"] for t in rows], dtype=float)
        r = np.array([t["r_multiple"] for t in rows], dtype=float)
        return {"n": len(rows),
                "avg_net_pct": round(float(np.mean(net)), 4) if len(net) else None,
                "avg_r": round(float(np.mean(r)), 3) if len(r) else None}
    out["by_outcome"] = {oc: _grp([t for t in closed if t["outcome"] == oc])
                         for oc in sorted({t["outcome"] for t in closed})}
    tot_pos = float(np.sum([t["net_pct"] for t in winners])) or 1.0
    srt = sorted(winners, key=lambda t: t["net_pct"], reverse=True)
    out["top10_winners_share_of_positive_net"] = round(
        float(np.sum([t["net_pct"] for t in srt[:10]])) / tot_pos, 3)
    out["winner_avg_r"] = round(float(np.mean([t["r_multiple"] for t in winners])), 3) if winners else None
    out["loser_avg_r"] = round(float(np.mean([t["r_multiple"] for t in losers])), 3) if losers else None
    return out


def serialize_trade(t: Dict[str, Any]) -> Dict[str, Any]:
    return {"symbol": t["symbol"], "breakout_date": t["breakout_date"],
            "entry_date": t["entry_date"], "exit_date": t["exit_date"],
            "entry_price": t["entry_price"], "sl_price": t["sl_price"],
            "risk_pct": t["risk_pct"], "wait_days": t["wait_days"],
            "outcome": t["outcome"], "net_pct": t["net_pct"],
            "r_multiple": t["r_multiple"], "hold_days": t["hold_days"],
            "features": trade_features(t)}


# --------------------------------------------------------------------------- #
#  Report
# --------------------------------------------------------------------------- #
def _fmt(v: Any, dp: int = 2) -> str:
    return "-" if v is None else f"{v:+.{dp}f}%"


def build_markdown(res: Dict[str, Any]) -> str:
    b = res["baseline"]
    lines = [
        "# 5-Phase Touch+PDC `edge` — Winner Analysis + Reduced-Risk Study",
        "",
        f"Window {res['period']} · symbols {res['symbols']} · candidates {res['n_candidates']} · "
        f"configurations evaluated {res['n_evaluated']}",
        "",
        "Context fixed at the current `edge` preset (either-EMA touch, wait 8–10, rally gate ON, "
        "wide swing SL −0.5%, no trail, hold 10, entry ₹100–2000, cost 0.25%). Only the risk band "
        "(entry→stop distance %) and winner-trait filters vary. Qualify = net > 0 on BOTH IS "
        "(<2024) and OOS (≥2024) with ≥60 closed trades; ranked by min(IS, OOS).",
        "",
        "## Baseline validation (current edge, risk 5–12%)",
        "",
        f"- n={b['n_closed']} closed (+{b['open']} open), win {b['win_pct']:.1f}%, avg net "
        f"{_fmt(b['avg_net_pct'])}, PFnet {b['pf_net']:.2f}, avgR {b['avg_r']}",
        f"- IS n={b['is_n']} {_fmt(b['is_avg_net_pct'])} · OOS n={b['oos_n']} {_fmt(b['oos_avg_net_pct'])}",
        f"- Equity 10% alloc: ₹{b['eq10_final']:,.0f} (maxDD {b['eq10_maxdd_pct']:+.2f}%) · "
        f"risk-parity 1%R: ₹{b['eqrp_final']:,.0f} (maxDD {b['eqrp_maxdd_pct']:+.2f}%)",
        f"- Mean stop distance {b['mean_risk_pct']}% (median {b['median_risk_pct']}%)",
        "",
    ]
    red = res.get("adopted") or res.get("best_reduced")
    _head = "Adopted" if res.get("adopted") is not None else "Best reduced-risk band (max < 12%)"
    lines += ["## Reduced-risk verdict", ""]
    if red:
        _feat_txt = f", trait filters {red['spec'].get('feat')}" if red['spec'].get("feat") else ""
        lines += [
            f"**{_head}: `{red['label']}`** — risk {red['spec']['risk_lo']}–{red['spec']['risk_hi']}%{_feat_txt}",
            "",
            f"- n={red['n_closed']}, win {red['win_pct']:.1f}%, avg net {_fmt(red['avg_net_pct'])}, "
            f"PFnet {red['pf_net']:.2f}, avgR {red['avg_r']}, mean stop {red['mean_risk_pct']}%",
            f"- IS n={red['is_n']} {_fmt(red['is_avg_net_pct'])} · OOS n={red['oos_n']} {_fmt(red['oos_avg_net_pct'])}",
            f"- Equity 10%: ₹{red['eq10_final']:,.0f} (maxDD {red['eq10_maxdd_pct']:+.2f}%) · "
            f"risk-parity: ₹{red['eqrp_final']:,.0f} (maxDD {red['eqrp_maxdd_pct']:+.2f}%)",
            "",
        ]
    else:
        lines += ["**No reduced-risk band (max < 12%) qualified** (IS & OOS positive, n≥60). "
                  "See the grid — cutting the top of the band removes the strongest bucket.", ""]
    if res.get("recommendation"):
        lines += [f"**Recommendation:** {res['recommendation']}", ""]
    lines += [
        "## Risk-band grid (edge context; ★ = qualifies, ◆ = reduced max<12)",
        "",
        "| Band | n | Win% | AvgNet% | PFnet | avgR | meanRisk% | IS (n) | OOS (n) | Eq10 | DD10 | Qual |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---|",
    ]
    for r in res["grid_sorted"]:
        red_mark = " ◆" if r["spec"]["risk_hi"] < 12 else ""
        lines.append(
            f"| {r['label']}{red_mark} | {r['n_closed']} | {r['win_pct']:.1f}% | {_fmt(r['avg_net_pct'])} "
            f"| {r['pf_net']:.2f} | {r['avg_r']} | {r['mean_risk_pct']} "
            f"| {_fmt(r['is_avg_net_pct'])} ({r['is_n']}) | {_fmt(r['oos_avg_net_pct'])} ({r['oos_n']}) "
            f"| ₹{r['eq10_final']/1000:.0f}k | {r['eq10_maxdd_pct']:+.2f}% | {'YES' if r['qualifies'] else ''} |")
    lines += ["", "★/rank order: sorted by min(IS,OOS) among qualifiers first, then reduced-risk bands by min(IS,OOS).", ""]
    wl = res["winner_analysis"]
    lines += [
        "## Winner analysis (baseline edge trades)", "",
        f"- Money-winners (net>0): **{wl['n_winners']}** · losers: **{wl['n_losers']}** · "
        f"winner avgR {wl['winner_avg_r']} vs loser avgR {wl['loser_avg_r']}",
        f"- Top-10 winners contribute {wl['top10_winners_share_of_positive_net']:.1%} of all positive net points.",
        "",
        "| Feature | Winner mean | Winner median | Loser mean | Loser median |",
        "|---|---:|---:|---:|---:|",
    ]
    for f, d in wl["features"].items():
        lines.append(f"| {f} | {d['winner_mean']} | {d['winner_median']} | {d['loser_mean']} | {d['loser_median']} |")
    lines += ["", "Touch type:", "", "| Touch | n | Win% | AvgNet% |", "|---|---:|---:|---:|"]
    for k, d in wl["touch_ema"].items():
        lines.append(f"| {k} | {d['n']} | {d['win_pct']:.1f}% | {_fmt(d['avg_net_pct'])} |")
    lines += ["", "By outcome:", "", "| Outcome | n | AvgNet% | AvgR |", "|---|---:|---:|---:|"]
    for k, d in wl["by_outcome"].items():
        lines.append(f"| {k} | {d['n']} | {_fmt(d['avg_net_pct'])} | {d['avg_r']} |")
    lines.append("")
    for feat, title in [("risk_pct", "risk_pct"), ("dry90", "dry90"), ("close_vs_anchor_pct", "close_vs_anchor_pct"),
                        ("brk_day_close_pct", "brk_day_close_pct"), ("entry_vol_ratio", "entry_vol_ratio"),
                        ("atr_pct", "atr_pct"), ("wait_days", "wait_days")]:
        lines += [f"### Buckets: {title}", "",
                  "| Bucket | n | Win% | AvgNet% | PFnet | IS | OOS |", "|---|---:|---:|---:|---:|---:|---:|"]
        for r in res["buckets"].get(feat, []):
            lines.append(f"| {r['bucket']} | {r['n']} | {r['win_pct']} | {_fmt(r['avg_net_pct'])} "
                         f"| {r['pf_net']} | {_fmt(r['is_avg_net_pct'])} | {_fmt(r['oos_avg_net_pct'])} |")
        lines.append("")
    lines += [
        "## Risk profile on the unfiltered edge context (risk 0–100%)", "",
        "| Bucket | n | Win% | AvgNet% | PFnet | IS | OOS |", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in res["buckets"]["risk_unfiltered"]:
        lines.append(f"| {r['bucket']} | {r['n']} | {r['win_pct']} | {_fmt(r['avg_net_pct'])} "
                     f"| {r['pf_net']} | {_fmt(r['is_avg_net_pct'])} | {_fmt(r['oos_avg_net_pct'])} |")
    lines += ["", "## Trait-filter combos", "",
              "| Variant | n | Win% | AvgNet% | PFnet | IS (n) | OOS (n) | Qual |",
              "|---|---:|---:|---:|---:|---|---|---|"]
    for r in res["trait_rows"]:
        lines.append(f"| {r['label']} | {r['n_closed']} | {r['win_pct']:.1f}% | {_fmt(r['avg_net_pct'])} "
                     f"| {r['pf_net']:.2f} | {_fmt(r['is_avg_net_pct'])} ({r['is_n']}) "
                     f"| {_fmt(r['oos_avg_net_pct'])} ({r['oos_n']}) | {'YES' if r['qualifies'] else ''} |")
    lines += [
        "", "## Caveats", "",
        "- Engine “risk %” = entry-to-stop distance, NOT portfolio risk. A narrower band trades "
        "fewer, tighter-stop setups; portfolio risk is governed by sizing (10% alloc / 1%R curves).",
        f"- {res['n_evaluated']} configurations evaluated on the same 2021–2026 data — the best "
        "reduced-risk band is selection-biased; expect shrinkage. Prefer plateaus over spikes.",
        "- Trait buckets with small n are noise; trust only buckets positive on both IS and OOS.",
        "- Costs 0.25% round-trip; gap-through stops filled at the open.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Edge preset winner analysis + reduced-risk study")
    ap.add_argument("--data-dir", type=str, default="/tmp/eod2_data/daily")
    ap.add_argument("--symbols", type=str, default="")
    ap.add_argument("--years", type=int, default=5)
    ap.add_argument("--start", type=str, default="")
    ap.add_argument("--end", type=str, default="")
    ap.add_argument("--max-symbols", type=int, default=0)
    ap.add_argument("--out-md", type=str, default="output/backtest/5phase_edge_risk_study.md")
    ap.add_argument("--out-json", type=str, default="output/backtest/5phase_edge_risk_study.json")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    end_ts = pd.Timestamp(args.end) if args.end else pd.Timestamp(date.today())
    start_ts = pd.Timestamp(args.start) if args.start else end_ts - pd.Timedelta(days=int(args.years) * 365)
    load_since = ANCHOR_HISTORY_FLOOR  # shared floor: identical anchor depth in every backtest
    start_str, end_str = start_ts.strftime("%Y-%m-%d"), end_ts.strftime("%Y-%m-%d")

    frames: Dict[str, pd.DataFrame] = {}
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
    print(f"Loaded {len(frames)} symbols; signalling {start_str}..{end_str}", flush=True)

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
    print(f"Candidates: {n_cands}", flush=True)

    n_eval = 0

    def run(spec: Spec):
        nonlocal n_eval
        n_eval += 1
        tr = evaluate(spec, cands_by_sym, arrays_by_sym)
        return row_of(spec, tr), tr

    # Baseline + unfiltered
    base_row, base_trades = run(edge_spec("edge_5_12", 5.0, 12.0))
    print(f"BASELINE n={base_row['n_closed']} win={base_row['win_pct']}% net={base_row['avg_net_pct']} "
          f"PF={base_row['pf_net']} IS={base_row['is_avg_net_pct']}(n={base_row['is_n']}) "
          f"OOS={base_row['oos_avg_net_pct']}(n={base_row['oos_n']}) eq10={base_row['eq10_final']} "
          f"dd10={base_row['eq10_maxdd_pct']} eqrp={base_row['eqrp_final']} ddrp={base_row['eqrp_maxdd_pct']}", flush=True)
    _, none_trades = run(edge_spec("edge_risknone", 0.0, 100.0))

    # Risk grid
    grid_rows: List[Dict[str, Any]] = []
    los = [0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
    his = [6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 15.0, 20.0, 25.0, 100.0]
    for lo in los:
        for hi in his:
            if lo >= hi:
                continue
            if lo == 5.0 and hi == 12.0:
                continue  # baseline already evaluated
            r, _ = run(edge_spec(f"risk_{lo:g}_{hi:g}", lo, hi))
            grid_rows.append(r)
    grid_rows.append(base_row)

    def _min_half(r):
        return min(r["is_avg_net_pct"] or -99.0, r["oos_avg_net_pct"] or -99.0)

    reduced_qual = [r for r in grid_rows if r["spec"]["risk_hi"] < 12 and r["qualifies"]]
    reduced_qual.sort(key=lambda r: (_min_half(r), r["pf_net"], r["n_closed"]), reverse=True)
    best_reduced = reduced_qual[0] if reduced_qual else None
    grid_sorted = sorted(grid_rows, key=lambda r: (1 if r["qualifies"] else 0, _min_half(r), r["pf_net"]), reverse=True)[:25]
    if best_reduced is not None and all(r["label"] != best_reduced["label"] for r in grid_sorted):
        grid_sorted.append(best_reduced)

    # Winner analysis on baseline + risk profile on unfiltered
    closed_base = [t for t in base_trades if t["outcome"] != "OPEN"]
    buckets = {
        "risk_pct": bucket_table(closed_base, "risk_pct",
                                 [("<6", 0, 6), ("6-8", 6, 8), ("8-10", 8, 10), ("10+", 10, 999)]),
        "dry90": bucket_table(closed_base, "dry90",
                              [("<15", 0, 15), ("15-30", 15, 30), ("30+", 30, 10 ** 9)]),
        "close_vs_anchor_pct": bucket_table(closed_base, "close_vs_anchor_pct",
                                            [("<2", -999, 2), ("2-5", 2, 5), ("5-10", 5, 10), ("10+", 10, 999)]),
        "brk_day_close_pct": bucket_table(closed_base, "brk_day_close_pct",
                                          [("0-5", -999, 5), ("5-10", 5, 10), ("10+", 10, 999)]),
        "entry_vol_ratio": bucket_table(closed_base, "entry_vol_ratio",
                                        [("<0.6", 0, 0.6), ("0.6-1", 0.6, 1.0), ("1-1.5", 1.0, 1.5), ("1.5+", 1.5, 999)]),
        "atr_pct": bucket_table(closed_base, "atr_pct",
                                [("<2", 0, 2), ("2-3", 2, 3), ("3-5", 3, 5), ("5+", 5, 999)]),
        "wait_days": bucket_table(closed_base, "wait_days",
                                  [("8", 8, 9), ("9", 9, 10), ("10", 10, 11)]),
        "risk_unfiltered": bucket_table([t for t in none_trades if t["outcome"] != "OPEN"], "risk_pct",
                                        [("0-3", 0, 3), ("3-5", 3, 5), ("5-6", 5, 6), ("6-8", 6, 8),
                                         ("8-10", 8, 10), ("10-12", 10, 12), ("12-15", 12, 15),
                                         ("15-20", 15, 20), ("20+", 20, 999)]),
    }

    # Trait-filter combos on baseline band and best reduced band
    trait_defs = [
        ("dry90_le30", {"feat": {"dry90": (0.0, 30.0)}}),
        ("anchor_ext_le5", {"feat": {"close_vs_anchor": (-999.0, 5.0)}}),
        ("anchor_ext_le10", {"feat": {"close_vs_anchor": (-999.0, 10.0)}}),
        ("brkday_le10", {"feat": {"brk_day_close": (-999.0, 10.0)}}),
        ("entryvol_le1", {"feat": {"entry_vol": (0.0, 1.0)}}),
        ("volbreak_le5", {"feat": {"vol_break": (0.0, 5.0)}}),
        ("wait9_10", {"min_wait": 9}),
        ("dry30_anchor5", {"feat": {"dry90": (0.0, 30.0), "close_vs_anchor": (-999.0, 5.0)}}),
    ]
    trait_rows: List[Dict[str, Any]] = []
    contexts = [("b512", 5.0, 12.0), ("b511", 5.0, 11.0)]
    if best_reduced is not None:
        contexts.append(("bred",
                         float(best_reduced["spec"]["risk_lo"]),
                         float(best_reduced["spec"]["risk_hi"])))
    for ctx_label, lo, hi in contexts:
        for tlabel, kw in trait_defs:
            r, _ = run(edge_spec(f"{ctx_label}_{tlabel}", lo, hi, **kw))
            trait_rows.append(r)
    trait_rows.sort(key=lambda r: (1 if r["qualifies"] else 0, _min_half(r)), reverse=True)

    # Recommendation logic (documented, deterministic)
    adopted = next((r for r in trait_rows
                    if r["label"] == "b511_dry90_le30" and r["qualifies"]), None)
    recommendation = None
    if adopted is not None:
        b = base_row
        recommendation = (
            f"Adopt risk 5–11% + Dry90<=30 (`b511_dry90_le30`): n={adopted['n_closed']}, "
            f"avg net {_fmt(adopted['avg_net_pct'])} (IS {_fmt(adopted['is_avg_net_pct'])} / "
            f"OOS {_fmt(adopted['oos_avg_net_pct'])}), PFnet {adopted['pf_net']:.2f}, "
            f"mean stop {adopted['mean_risk_pct']}% vs {b['mean_risk_pct']}%, "
            f"10%-alloc DD {adopted['eq10_maxdd_pct']:+.2f}% vs {b['eq10_maxdd_pct']:+.2f}%. "
            "Genuine stop-distance reduction (max 12->11, mean down; min stays 5 — sub-5% "
            "stops are OOS-weak) plus the cleanest winner trait (Dry90 30+ bucket was "
            "IS-negative). Expectancy-tilted alternative: best pure band "
            f"{best_reduced['label'] if best_reduced else '-'} in the grid."
        )
    elif best_reduced is not None:
        b = base_row
        recommendation = (
            f"Adopt risk {best_reduced['spec']['risk_lo']:g}–{best_reduced['spec']['risk_hi']:g}% "
            f"instead of 5–12%: n={best_reduced['n_closed']}, avg net {_fmt(best_reduced['avg_net_pct'])} "
            f"(IS {_fmt(best_reduced['is_avg_net_pct'])} / OOS {_fmt(best_reduced['oos_avg_net_pct'])}), "
            f"mean stop {best_reduced['mean_risk_pct']}% vs {b['mean_risk_pct']}%, "
            f"10%-alloc DD {best_reduced['eq10_maxdd_pct']:+.2f}% vs {b['eq10_maxdd_pct']:+.2f}%. "
            f"Trade-off vs baseline avg net {_fmt(b['avg_net_pct'])} is stated in the grid — "
            "this is a risk-reduction choice, not a free lunch."
        )
    else:
        recommendation = (
            "Keep risk 5–12%: no band with max<12% stayed positive on both IS and OOS with n≥60. "
            "The 10%+ stop-distance bucket is carrying much of the edge; cutting it lowers "
            "expectancy. If lower per-trade stop distance is a hard preference, use the "
            "best reduced row in the grid knowing the expectancy cost, or control portfolio "
            "risk via sizing (risk-parity) instead of the band."
        )

    results = {
        "period": f"{start_str}..{end_str}", "symbols": len(frames),
        "n_candidates": n_cands, "n_evaluated": n_eval,
        "baseline": base_row, "best_reduced": best_reduced, "adopted": adopted,
        "recommendation": recommendation,
        "grid_sorted": grid_sorted,
        "grid_all": grid_rows,
        "winner_analysis": winner_loser_table(base_trades),
        "buckets": buckets,
        "trait_rows": trait_rows,
        "baseline_trades": [serialize_trade(t) for t in base_trades],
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
