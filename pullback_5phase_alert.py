#!/usr/bin/env python3
"""
5-Phase Breakout + 2-3 Candle Pullback Turn — Live Scanner (weekly V2 parity).

Live companion to pullback_5phase.py. This is the weekly repo's
`pullback_entry_alert.py` (V2 Precision, 15:16/16:15 IST) with exactly one
strategy change — the Stage-1 anchor:

    weekly Stage-1 : fresh 26W weekly breakout (strategy.py 13-condition gate)
    here  Stage-1 : fresh 5-Phase Phase1+2+3 breakout (scanner.py parity:
                     anchor = deepest 90d+ high cleared by close & unbroken by
                     CLOSE 90d -- EVERY 90d+ level breakout fires, Dry90>=8,
                     Close>Anchor + VolRatio>1.5 + Close>EMA50),
                     via enumerate_5phase_breakouts()

Every Stage-2 rule is weekly V2 verbatim (default preset `v2_opt` =
`v2_exact` + the two anchor-agnostic pillars v2_exact had dropped):
  * Timing      : turn candle strictly on candle +2/+3 after the breakout bar
  * 52W pillar  : breakout close > prior-252-session high, or anchor within
                  1.5% of it (weekly: level_26w >= 0.985*level_52w)
  * Breadth     : entry-session % of scanned universe Close>EMA50 >= 42%
                  (causal, from the frames already fetched for discovery;
                  fails open when <30 symbols were scanned, e.g. --symbols)
  * Pullback    : 1-2 dry candles, depth <=1.8xATR, low holds breakout-bar
                  low, undercut <=4% vs the anchor (the 5-phase analogue of
                  weekly's undercut vs the 26W level), PB_Vol<=0.85x Brk_Vol
  * Turn        : green Close>Open, CLV>=0.60, Turn_Vol>=0.85x avg PB_Vol,
                  chase <=+3% above peak high, ATR% in [2.3%, 5.5%]
  * Stop        : TightStruct max(Entry-1.75xATR, PB_Low-0.35xATR), floored
                  0.90xATR, max risk 6.5% + Close<PB_Low / 12d stall exits
  * Exit        : 35% @ +1.40R (runner SL -> -0.50R, never breakeven) +
                  65% uncapped Chandelier High-3.8xATR after +2.0R, 120d cap

Book walking is a causal port of weekly's `step_open_trade`: each postclose
pass replays an open trade bar-by-bar from entry through the last completed
session (ATR/EMA are that bar's causal values), emitting TP1 / Chandelier-lock
/ Exit events in session order — never a whole-period hindsight MFE.

Modes:
  --mode intraday   >=14:45 IST (FORMING_AFTER_IST, default "14:45"):
                    ⚡ PULLBACK TURN FORMING for today's +2/+3 turn while the
                    close is still fillable, plus 🎯/🛑 live TP1/SL-touch
                    heads-ups for the open book (book unchanged; postclose
                    confirms). Before 14:45 only the open-book heads-ups run.
  --mode postclose  ~16:15 IST: ✅ CONFIRMED entries into
                    pullback_5phase_state.json (3-session catch-up) + walks
                    the book for 🎯 TP1 / 🔒 RISK-FREE / 🏁🛑 EXIT alerts.
  --mode explain    bar-by-bar gate funnel for --symbols (no alerts/mutations)
  --mode digest     open book + closed scorecard + breadth cache (0 API calls)

Isolation: reads universe + history via daily_scanner helpers (Dhan primary,
yfinance fallback). Writes ONLY pullback_5phase_state.json plus an optional
.alert-state alert outbox; the shared dedup registry is owned by the
notification job (or the local direct-send registry).

Preset: `--preset` / env PULLBACK_PRESET, default `v2_opt` (2026-12-28
union-anchor optimization). Use
`--preset v2_exact` for the backtest-measured anchor-only variant (73 trades,
+2.45%, PF 1.99 on the 2021-26 full-NSE archive — see README) or `v2_edge`
for the sweep winner on this anchor. `v2_live` itself is NOT yet measured on
the 5-phase anchor: run the backtest workflow with --preset v2_live first.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from alert_state import (
    load_state as load_alert_state,
    save_state as save_alert_state,
    event_key,
    is_new as alert_is_new,
    mark_sent as mark_alert_sent,
    enqueue_alert,
    outbox_enabled,
)
from daily_scanner import (
    LOOKBACK_YEARS,
    get_history_dual_api,
    load_nifty500_symbols,
    is_fresh,
    ist_now,
    ist_today,
)
from pullback_5phase import (
    DEFAULT_LIVE_PRESET,
    PullbackParams,
    causal_daily_features,
    compute_universe_breadth_from_feats,
    enumerate_5phase_breakouts,
    evaluate_pullback_event,
)
from telegram_helper import (
    send_telegram_message,
    format_pullback_forming,
    format_pullback_confirm,
    format_pullback_exit,
)

ROOT = Path(__file__).resolve().parent
# Book of live/closed pullback trades. Committed by the alert workflow; override
# with PULLBACK_5PHASE_STATE for local dry runs (keeps the repo tree clean).
STATE_OWN = Path(os.environ.get("PULLBACK_5PHASE_STATE") or (ROOT / "pullback_5phase_state.json"))
IST = ZoneInfo("Asia/Kolkata")
CLOSE_IST_MIN = 15 * 60 + 30
OPEN_IST_MIN = 9 * 60 + 15

log = logging.getLogger("pullback_5phase_alert")


# --------------------------------------------------------------------------- #
#  State helpers
# --------------------------------------------------------------------------- #
def load_own_state() -> dict:
    try:
        with open(STATE_OWN) as f:
            d = json.load(f)
        if isinstance(d, dict):
            d.setdefault("open", [])
            d.setdefault("closed", [])
            return d
    except (OSError, json.JSONDecodeError):
        pass
    return {"version": 1, "open": [], "closed": [], "last_run": None, "last_run_at": None}


def save_own_state(st: dict) -> None:
    tmp = STATE_OWN.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1, sort_keys=True)
    os.replace(tmp, STATE_OWN)


def _cycle_key(symbol: str, breakout_session: str) -> str:
    return f"{symbol}|{str(breakout_session)[:10]}"


def _book_cycle_keys(st: dict) -> set[str]:
    keys = set()
    for r in (st.get("open") or []) + (st.get("closed") or []):
        keys.add(_cycle_key(r.get("symbol", ""), r.get("breakout_session", "")))
    return keys


def _session_date(now: datetime | None = None) -> date:
    now = now or datetime.now(IST)
    d = now.date()
    if now.hour * 60 + now.minute < CLOSE_IST_MIN:
        d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def _recent_sessions(n: int) -> list[str]:
    """Last n completed sessions (YYYY-MM-DD strings), most recent last."""
    d = _session_date()
    out = []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d -= timedelta(days=1)
    return list(reversed(out))


def _find_idx(feats: dict, session: str) -> int | None:
    dates = feats["dates"]
    for i, ds in enumerate(dates):
        if ds == str(session)[:10]:
            return i
    return None


def _parse_hhmm_min(hhmm: str, default_min: int = 14 * 60 + 45) -> int:
    try:
        h_s, m_s = str(hhmm or "").strip().split(":", 1)
        return int(h_s) * 60 + int(m_s)
    except (ValueError, TypeError):
        return default_min


def _forming_after_min() -> int:
    """Earliest IST minute for forming-turn alerts (env FORMING_AFTER_IST)."""
    return _parse_hhmm_min(os.getenv("FORMING_AFTER_IST", "14:45"))


def _hhmm(now: datetime | None = None) -> int:
    now = now or ist_now()
    return now.hour * 60 + now.minute


def _trade_to_book(tr, min_pb_low: float, params: PullbackParams) -> dict:
    r_dist = max(float(tr.entry - tr.stop), 1e-9)
    tp1 = float(tr.entry + params.scale_out_r * r_dist)
    qty = int(tr.qty) if tr.qty else max(1, int(params_capital() // max(float(tr.entry), 1e-9)))
    risk_rs = qty * r_dist
    return {
        "symbol": tr.symbol,
        "breakout_session": tr.breakout_session,
        "entry_session": tr.entry_session,
        "candle_num": tr.candle_num,
        "anchor_high": tr.anchor_high,
        "anchor_date": tr.anchor_date,
        "days_since": tr.days_since,
        "dry90": tr.dry90,
        "brk_close": round(float(tr.brk_close), 2),
        "level_52w": round(float(getattr(tr, "level_52w", 0.0) or 0.0), 2),
        "is_52w": bool(getattr(tr, "is_52w", False)),
        "market_breadth_pct": (round(float(tr.market_breadth_pct), 2)
                               if getattr(tr, "market_breadth_pct", None) is not None else None),
        "entry": round(float(tr.entry), 2),
        "stop": round(float(tr.stop), 2),
        "initial_stop": round(float(tr.stop), 2),
        "tp1_price": round(tp1, 2),
        "min_pb_low": round(float(min_pb_low), 2),
        "atr14": round(float(tr.atr14), 4),
        "atr_pct": round(float(tr.atr_pct), 2),
        "risk_pct": round(float(tr.risk_pct), 2),
        "turn_clv": round(float(tr.turn_clv), 3),
        "pb_vol_ratio": round(float(tr.pb_vol_ratio), 3),
        "turn_vol_ratio": round(float(tr.turn_vol_ratio), 3),
        "qty": qty,
        "risk_rs": round(float(risk_rs), 2),
        "cur_stop": round(float(tr.stop), 2),
        "leg1_hit": False,
        "leg1_notified": False,
        "leg1_price": None,
        "leg1_session": None,
        "risk_free_notified": False,
        "highest_high": round(float(tr.entry), 2),
        "mfe_pct": 0.0,
        "mae_pct": 0.0,
        "last_checked": str(tr.entry_session)[:10],
        "sessions_held": 0,
    }


def params_capital() -> float:
    try:
        return float(os.getenv("STRATEGY_CAPITAL", "100000"))
    except ValueError:
        return 100000.0


# --------------------------------------------------------------------------- #
#  Causal book walker (port of weekly step_open_trade)
# --------------------------------------------------------------------------- #
def step_open_trade(rec: dict, feats: dict, params: PullbackParams,
                    through_session: str | None = None) -> dict:
    """
    Replay an open book record from entry through `through_session`
    (inclusive; default = last bar in feats) bar-by-bar.

    Returns {"status": "open"|"closed", "updated": rec, "events": [...]}.
    Events (tp1_hit / chandelier_lock) carry the session they first occurred,
    so a catch-up pass after a missed day still alerts with the true date.
    Stop/target fills are gap-aware and same-bar stop+TP1 resolves as stop,
    exactly like the backtest walker (walk_pullback_trade).
    """
    dates = feats["dates"]
    o, h, l, c = feats["o"], feats["h"], feats["l"], feats["c"]
    atr14 = feats["atr14"]
    ema20 = feats.get("ema20", feats["ema10"])
    ema10 = feats["ema10"]
    ema30 = feats.get("ema30", ema10)

    ent_s = str(rec.get("entry_session", ""))[:10]
    entry_idx = _find_idx(feats, ent_s)
    if entry_idx is None:
        return {"status": "open", "updated": dict(rec), "events": []}
    through_s = str(through_session)[:10] if through_session else dates[-1]

    entry_px = float(rec["entry"])
    stop_px = float(rec.get("initial_stop") or rec.get("stop"))
    min_pb_low = rec.get("min_pb_low")
    min_pb_low_f = float(min_pb_low) if min_pb_low is not None else None
    risk_pct = float(rec.get("risk_pct") or ((entry_px - stop_px) / max(entry_px, 1e-9) * 100.0))
    invested = float(rec.get("qty", 1) or 1) * entry_px
    r_dist = max(entry_px - stop_px, 1e-9)

    w1 = float(params.scale_out_weight) if 0.0 < float(params.scale_out_weight) < 1.0 else 0.0
    tp1_px = entry_px + float(params.scale_out_r) * r_dist
    target_px = (entry_px + float(params.target_rr) * r_dist
                 if params.target_mode == "rr" else None)

    prev_leg1_notified = bool(rec.get("leg1_notified") or rec.get("leg1_hit"))
    prev_rf_notified = bool(rec.get("risk_free_notified"))
    prev_checked = str(rec.get("last_checked") or ent_s)[:10]

    cur_stop = stop_px
    highest_h = entry_px
    mfe = mae = 0.0
    leg1_done = (w1 <= 0.0)
    leg1_px: float | None = None
    leg1_session: str | None = None
    rf_session: str | None = None
    step_count = 0

    def _close_payload(exit_i: int, held: int, leg2_px: float, reason: str) -> dict:
        if w1 > 0.0 and leg1_px is not None:
            l1_ret = (leg1_px / entry_px - 1.0) * 100.0
            l2_ret = (leg2_px / entry_px - 1.0) * 100.0
            gross_pct = w1 * l1_ret + (1.0 - w1) * l2_ret
            eff_px = entry_px * (1.0 + gross_pct / 100.0)
            run_net = l2_ret - params.round_trip_cost_pct
        else:
            gross_pct = (leg2_px / entry_px - 1.0) * 100.0
            eff_px = leg2_px
            run_net = gross_pct - params.round_trip_cost_pct
        net_pct = gross_pct - params.round_trip_cost_pct
        return {
            "exit_session": dates[exit_i],
            "exit_price": round(eff_px, 4),
            "runner_exit_price": round(leg2_px, 4),
            "exit_reason": reason,
            "sessions_held": held,
            "gross_pct": round(gross_pct, 4),
            "net_pct": round(net_pct, 4),
            "runner_net_pct": round(run_net, 4),
            "r_multiple": round(net_pct / risk_pct if risk_pct > 0 else 0.0, 4),
            "net_pnl": round(invested * net_pct / 100.0, 2),
            "mfe_pct": round(mfe, 4),
            "mae_pct": round(mae, 4),
            "leg1_hit": bool(w1 > 0.0 and leg1_px is not None),
            "leg1_price": round(leg1_px, 4) if leg1_px is not None else None,
            "leg1_session": leg1_session,
        }

    def _closed(exit_i: int, held: int, leg2_px: float, reason: str) -> dict:
        outcome = _close_payload(exit_i, held, leg2_px, reason)
        closed_rec = dict(rec)
        closed_rec.update({
            "status": "closed",
            "last_checked": dates[exit_i],
            "cur_stop": round(cur_stop, 2),
            "highest_high": round(highest_h, 2),
            "leg1_hit": outcome["leg1_hit"],
            "leg1_notified": prev_leg1_notified or outcome["leg1_hit"],
            "leg1_price": outcome["leg1_price"],
            "leg1_session": outcome["leg1_session"],
            # Flattened for digest / workflow-summary consumers + nested copy.
            "exit_session": outcome["exit_session"],
            "exit_price": outcome["exit_price"],
            "runner_exit_price": outcome["runner_exit_price"],
            "exit_reason": outcome["exit_reason"],
            "sessions_held": outcome["sessions_held"],
            "net_pct": outcome["net_pct"],
            "r_multiple": outcome["r_multiple"],
            "mfe_pct": outcome["mfe_pct"],
            "mae_pct": outcome["mae_pct"],
            "exit": outcome,
        })
        ev_list = ([{"kind": "closed", "session": dates[exit_i], "outcome": outcome}]
                   if dates[exit_i] > prev_checked or ent_s == prev_checked else [])
        return {"status": "closed", "updated": closed_rec, "events": ev_list}

    max_i = min(len(c), entry_idx + 1 + params.time_stop_sessions)
    for step, i in enumerate(range(entry_idx + 1, max_i), start=1):
        if dates[i] > through_s:
            break
        step_count = step
        oi, hi, li, ci = float(o[i]), float(h[i]), float(l[i]), float(c[i])
        mfe = max(mfe, (hi / entry_px - 1.0) * 100.0)
        mae = min(mae, (li / entry_px - 1.0) * 100.0)
        trailed = (cur_stop > entry_px + 1e-9) or (w1 > 0.0 and leg1_done)

        if not leg1_done:
            if oi <= cur_stop:
                return _closed(i, step, oi, "stop_gap")
            hit_stop = li <= cur_stop
            hit_tp1 = hi >= tp1_px
            if hit_stop and hit_tp1:
                return _closed(i, step, cur_stop, "both_stop")
            if hit_stop:
                return _closed(i, step, cur_stop, "stop")
            if hit_tp1:
                leg1_px = oi if oi >= tp1_px else tp1_px
                leg1_done = True
                leg1_session = dates[i]
                new_stop = max(cur_stop, entry_px + float(params.post_scale_stop_r) * r_dist)
                if target_px is not None and oi >= target_px:
                    return _closed(i, step, oi, "target_gap")
                if ci <= new_stop:
                    return _closed(i, step, ci, "trail_stop")
                cur_stop = new_stop
        else:
            if oi <= cur_stop:
                return _closed(i, step, oi, "trail_stop" if trailed else "stop_gap")
            if target_px is not None and oi >= target_px:
                return _closed(i, step, oi, "target_gap")
            hit_stop = li <= cur_stop
            hit_tgt = target_px is not None and hi >= target_px
            if hit_stop and hit_tgt:
                return _closed(i, step, cur_stop, "trail_stop" if trailed else "both_stop")
            if hit_stop:
                return _closed(i, step, cur_stop, "trail_stop" if trailed else "stop")
            if hit_tgt:
                return _closed(i, step, float(target_px), "target")

        highest_h = max(highest_h, hi)
        max_mfe_r = (highest_h - entry_px) / r_dist

        if params.close_below_pb_low_exit and min_pb_low_f is not None and max_mfe_r < 1.25 and ci < min_pb_low_f:
            return _closed(i, step, ci, "pb_low_close")
        if (params.stall_bars > 0 and step >= params.stall_bars
                and max_mfe_r < params.stall_min_r and ci < entry_px and ci < float(ema20[i])):
            return _closed(i, step, ci, "stall_exit")
        if params.target_mode == "trail_ema10" and step >= 2 and ci < float(ema10[i]):
            return _closed(i, step, ci, "trail_close")
        if params.target_mode == "trail_ema30" and max_mfe_r >= params.trail_activate_r and ci < float(ema30[i]):
            return _closed(i, step, ci, "trail_close")

        if params.target_mode == "chandelier" and max_mfe_r >= params.trail_activate_r:
            cand_stop = highest_h - float(params.chandelier_atr_mult) * float(atr14[i])
            if cand_stop > cur_stop:
                cur_stop = cand_stop
            if cur_stop > entry_px + 1e-6 and rf_session is None:
                rf_session = dates[i]

        if params.breakeven_at_r > 0.0 and hi >= entry_px + params.breakeven_at_r * r_dist:
            cur_stop = max(cur_stop, entry_px)

        if step == params.time_stop_sessions:
            return _closed(i, step, ci, "time")

    has_leg1 = bool(w1 > 0.0 and leg1_px is not None)
    # Runner is "risk-free" once TP1 has banked and the stop sits at/above the
    # post-scale level (-0.50R is still below entry, so also accept an actual
    # chandelier lock above entry as weekly does).
    has_rf = bool(cur_stop > entry_px + 1e-6 and rf_session is not None)
    last_bar_s = dates[min(entry_idx + step_count, len(dates) - 1)]
    events: list[dict] = []
    if has_leg1 and not prev_leg1_notified:
        events.append({"kind": "tp1_hit", "session": leg1_session or last_bar_s})
    if has_rf and not prev_rf_notified:
        events.append({"kind": "chandelier_lock", "session": rf_session or last_bar_s})

    updated = dict(rec)
    updated.update({
        "status": "open",
        "initial_stop": round(stop_px, 2),
        "cur_stop": round(cur_stop, 2),
        "highest_high": round(highest_h, 2),
        "mfe_pct": round(mfe, 4),
        "mae_pct": round(mae, 4),
        "sessions_held": step_count,
        "leg1_hit": has_leg1,
        "leg1_price": round(leg1_px, 4) if leg1_px is not None else rec.get("leg1_price"),
        "leg1_session": leg1_session or rec.get("leg1_session"),
        "leg1_notified": prev_leg1_notified or has_leg1,
        "risk_free_notified": prev_rf_notified or has_rf,
        "last_checked": last_bar_s,
    })
    return {"status": "open", "updated": updated, "events": events}


# --------------------------------------------------------------------------- #
#  Discovery: fresh breakouts + pullback evaluation per symbol
# --------------------------------------------------------------------------- #
def _fetch_frame(symbol: str, from_date, to_date) -> pd.DataFrame | None:
    try:
        return get_history_dual_api(symbol, from_date, to_date)
    except Exception as e:
        log.warning("fetch %s failed: %s", symbol, e)
        return None


def discover_trades(symbols: list[str], params: PullbackParams,
                    lookback_days: int = 45,
                    from_date=None, to_date=None) -> tuple[list[dict], dict[str, pd.DataFrame], dict[str, float]]:
    """
    Two-pass discovery (weekly breadth parity without extra API calls):
      pass 1 fetches + features + enumerates 5-phase breakouts per symbol;
      pass 2 builds the causal breadth map from those same frames and
             evaluates each recent breakout against it.
    Returns (candidate_trades, frames, breadth_map). Each candidate is
    {"trade", "min_pb_low", "feats", "event"}.
    Breadth fails open (empty map) when fewer than 30 symbols were scanned.
    """
    from_date = from_date or (datetime.now() - timedelta(days=LOOKBACK_YEARS * 365))
    to_date = to_date or datetime.now()
    cutoff = (datetime.now() - timedelta(days=lookback_days)).date()

    prepared: dict[str, dict] = {}
    frames: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        try:
            df = _fetch_frame(sym, from_date, to_date)
            if df is None or df.empty or len(df) < 220:
                continue
            if not is_fresh(df):
                continue
            frames[sym] = df
            d = df.copy()
            d["Date"] = pd.to_datetime(d["Date"])
            d = d.sort_values("Date").reset_index(drop=True)
            events = enumerate_5phase_breakouts(sym, d, None, params.dry_thresh, params.vol_break)
            recent = [e for e in events if date.fromisoformat(e.session) >= cutoff]
            if recent:
                prepared[sym] = {"feats": causal_daily_features(d), "events": recent}
        except Exception as e:
            log.warning("discover %s failed: %s", sym, e)
            continue

    # Breadth over the whole fetched universe (not just breakout symbols,
    # which are selected to be above EMA50 and would inflate the reading).
    breadth_map: dict[str, float] = {}
    if len(frames) >= 30:
        all_feats: dict[str, dict] = {}
        for sym, df in frames.items():
            if sym in prepared:
                all_feats[sym] = prepared[sym]["feats"]
            else:
                d = df.copy()
                d["Date"] = pd.to_datetime(d["Date"])
                all_feats[sym] = causal_daily_features(d.sort_values("Date").reset_index(drop=True))
        breadth_map = compute_universe_breadth_from_feats(all_feats)

    candidates: list[dict] = []
    for sym, prep in prepared.items():
        feats = prep["feats"]
        for ev in prep["events"]:
            try:
                tr = evaluate_pullback_event(ev, feats, params,
                                             market_breadth_map=breadth_map or None)
            except Exception as e:
                log.warning("evaluate %s %s failed: %s", sym, ev.session, e)
                continue
            if tr is None:
                continue
            k = _find_idx(feats, tr.entry_session)
            peak_i = ev.idx + int(getattr(tr, "peak_offset", 0) or 0)
            if k is not None and k > peak_i:
                min_pb_low = float(min(float(feats["l"][j]) for j in range(peak_i + 1, k + 1)))
            elif k is not None:
                min_pb_low = float(feats["l"][k])
            else:
                min_pb_low = float(tr.stop)
            candidates.append({"trade": tr, "min_pb_low": min_pb_low, "feats": feats, "event": ev})
    return candidates, frames, breadth_map


def _send(bot_token, chat_id, msg: str, dry_run: bool, alert_key: str | None = None) -> bool:
    if dry_run:
        print("[DRY-RUN] " + msg)
        return True
    if outbox_enabled():
        if not alert_key:
            raise ValueError("an alert key is required when queueing pullback alerts")
        return enqueue_alert(alert_key, msg)
    return send_telegram_message(bot_token, chat_id, msg)


def _frame_feats(symbol: str, frames: dict[str, pd.DataFrame]) -> dict | None:
    df = frames.get(symbol)
    if df is None:
        df = _fetch_frame(symbol, datetime.now() - timedelta(days=LOOKBACK_YEARS * 365), datetime.now())
    if df is None or df.empty:
        return None
    d = df.copy()
    d["Date"] = pd.to_datetime(d["Date"])
    d = d.sort_values("Date").reset_index(drop=True)
    return causal_daily_features(d)


# --------------------------------------------------------------------------- #
#  Modes
# --------------------------------------------------------------------------- #
def run_intraday(params: PullbackParams, symbols: list[str], dry_run: bool,
                 bot_token: str | None, chat_id: str | None,
                 force: bool = False, now: datetime | None = None) -> int:
    registry = load_alert_state()
    st = load_own_state()
    today = ist_today().isoformat()
    forming_min = _forming_after_min()
    in_forming = force or _hhmm(now) >= forming_min
    candidates, frames, breadth_map = discover_trades(symbols, params)
    book_keys = _book_cycle_keys(st)
    sent = 0

    def _alert(key: str, msg: str) -> None:
        nonlocal sent
        if not alert_is_new(registry, key):
            print(f"DEDUP: already sent {key}")
            return
        if _send(bot_token, chat_id, msg, dry_run, alert_key=key):
            mark_alert_sent(registry, key)
            sent += 1

    # --- Live heads-ups for the open book on today's forming bar (weekly
    # parity: alerts only, the book is confirmed/updated at postclose) ---
    for rec in (st.get("open") or []):
        sym = str(rec.get("symbol", ""))
        feats = _frame_feats(sym, frames)
        if feats is None or not feats["dates"] or feats["dates"][-1] != today:
            continue
        hi, lo = float(feats["h"][-1]), float(feats["l"][-1])
        tp1_px = rec.get("tp1_price")
        if (tp1_px and not rec.get("leg1_hit") and not rec.get("leg1_notified")
                and hi >= float(tp1_px)):
            key = event_key("pullback_exit", {"entry_session": rec["entry_session"],
                                              "exit_reason": "tp1_live",
                                              "exit_session": today}, sym)
            _alert(key, format_pullback_exit({**rec, "exit_reason": "tp1_live"}, sym))
        cur_stop = float(rec.get("cur_stop") or rec.get("stop") or 0.0)
        if cur_stop > 0 and lo <= cur_stop:
            key = event_key("pullback_exit", {"entry_session": rec["entry_session"],
                                              "exit_reason": "sl_live",
                                              "exit_session": today}, sym)
            _alert(key, format_pullback_exit({**rec, "exit_reason": "sl_live"}, sym))

    if not in_forming:
        queued = sum(1 for c in candidates if c["trade"].entry_session == today)
        print(f"Intraday pass: before forming window (now {_hhmm(now)//60:02d}:{_hhmm(now)%60:02d} IST "
              f"< {forming_min//60:02d}:{forming_min%60:02d} IST) - {sent} open-book alert(s) sent, "
              f"{queued} forming turn(s) queued until the window opens (or --force)")
        save_alert_state(registry)
        return 0

    # --- Forming turn entries for today (still fillable before 15:30) ---
    for cand in candidates:
        tr = cand["trade"]
        if tr.entry_session != today:
            continue
        if _cycle_key(tr.symbol, tr.breakout_session) in book_keys:
            continue
        msg_trade = {
            "breakout_session": tr.breakout_session,
            "entry_session": tr.entry_session,
            "candle_num": tr.candle_num,
            "anchor_high": tr.anchor_high,
            "anchor_date": tr.anchor_date,
            "days_since": tr.days_since,
            "dry90": tr.dry90,
            "brk_close": round(float(tr.brk_close), 2),
            "level_52w": round(float(getattr(tr, "level_52w", 0.0) or 0.0), 2),
            "is_52w": bool(getattr(tr, "is_52w", False)),
            "market_breadth_pct": tr.market_breadth_pct,
            "rally_confirmed": getattr(tr, "rally_confirmed", "n/a"),
            "entry": round(float(tr.entry), 2),
            "stop": round(float(tr.stop), 2),
            "tp1_price": round(float(tr.entry + params.scale_out_r * max(float(tr.entry - tr.stop), 1e-9)), 2),
            "risk_pct": round(float(tr.risk_pct), 2),
            "turn_clv": round(float(tr.turn_clv), 2),
            "pb_vol_ratio": round(float(tr.pb_vol_ratio), 2),
            "turn_vol_ratio": round(float(tr.turn_vol_ratio), 2),
            "atr_pct": round(float(tr.atr_pct), 2),
        }
        key = event_key("pullback_forming", {"breakout_session": tr.breakout_session,
                                             "entry_session": tr.entry_session}, tr.symbol)
        _alert(key, format_pullback_forming(msg_trade, tr.symbol))
    save_alert_state(registry)
    print(f"Intraday pass done: {sent} alert(s) sent ({len(candidates)} candidates, "
          f"breadth sessions={len(breadth_map)})")
    return 0


def run_postclose(params: PullbackParams, symbols: list[str], dry_run: bool,
                  bot_token: str | None, chat_id: str | None,
                  catchup_sessions: int = 3) -> int:
    registry = load_alert_state()
    st = load_own_state()
    valid_sessions = set(_recent_sessions(catchup_sessions))
    candidates, frames, breadth_map = discover_trades(symbols, params)
    book_keys = _book_cycle_keys(st)
    sent = 0

    if breadth_map:
        latest = max(breadth_map)
        st["breadth_cache"] = {
            "session": latest,
            "pct_above_ema50": breadth_map[latest],
            "n_symbols": len(frames),
            "by_session": {k: breadth_map[k] for k in sorted(breadth_map)[-15:]},
        }

    def _alert(key: str, msg: str) -> None:
        nonlocal sent
        if not alert_is_new(registry, key):
            print(f"DEDUP: already sent {key}")
            return
        if _send(bot_token, chat_id, msg, dry_run, alert_key=key):
            mark_alert_sent(registry, key)
            sent += 1

    def _exit_key(rec: dict, reason: str, session: str) -> str:
        return event_key("pullback_exit", {"entry_session": rec["entry_session"],
                                           "exit_reason": reason,
                                           "exit_session": session}, rec.get("symbol", ""))

    # --- Confirm new entries (catch-up window), then walk the whole book ---
    for cand in candidates:
        tr = cand["trade"]
        if tr.entry_session not in valid_sessions:
            continue
        ckey = _cycle_key(tr.symbol, tr.breakout_session)
        if ckey in book_keys:
            continue
        rec = _trade_to_book(tr, cand["min_pb_low"], params)
        st.setdefault("open", []).append(rec)
        book_keys.add(ckey)
        key = event_key("pullback_confirm", {"breakout_session": tr.breakout_session,
                                             "entry_session": tr.entry_session}, tr.symbol)
        _alert(key, format_pullback_confirm(rec, tr.symbol))

    still_open: list[dict] = []
    for rec in list(st.get("open") or []):
        sym = str(rec.get("symbol", ""))
        feats = _frame_feats(sym, frames)
        if feats is None or not feats["dates"]:
            still_open.append(rec)
            continue
        res = step_open_trade(rec, feats, params, through_session=feats["dates"][-1])
        updated = res["updated"]
        if res["status"] == "closed":
            outcome = updated.get("exit") or {}
            # Banked TP1 en route but never notified -> alert it before the exit.
            if outcome.get("leg1_hit") and not (rec.get("leg1_notified") or rec.get("leg1_hit")):
                tp1_rec = {**updated, "cur_stop": round(float(rec["entry"]) + params.post_scale_stop_r * max(float(rec["entry"]) - float(rec.get("initial_stop") or rec["stop"]), 1e-9), 2)}
                _alert(_exit_key(tp1_rec, "tp1", outcome.get("leg1_session") or outcome.get("exit_session", "")),
                       format_pullback_exit({**tp1_rec, "exit_reason": "tp1"}, sym))
                updated["leg1_notified"] = True
            st.setdefault("closed", []).append(updated)
            _alert(_exit_key(updated, outcome.get("exit_reason", ""), outcome.get("exit_session", "")),
                   format_pullback_exit(updated, sym))
            continue
        for ev in res.get("events") or []:
            if ev["kind"] == "tp1_hit":
                _alert(_exit_key(updated, "tp1", ev["session"]),
                       format_pullback_exit({**updated, "exit_reason": "tp1"}, sym))
            elif ev["kind"] == "chandelier_lock":
                _alert(_exit_key(updated, "risk_free", ev["session"]),
                       format_pullback_exit({**updated, "exit_reason": "risk_free"}, sym))
        still_open.append(updated)

    st["open"] = still_open
    st["last_run"] = "postclose"
    st["last_run_at"] = ist_now().isoformat(timespec="seconds")
    save_own_state(st)
    save_alert_state(registry)
    b = st.get("breadth_cache") or {}
    print(f"Postclose pass done: {sent} alert(s) sent, open={len(st['open'])}, closed={len(st['closed'])}"
          + (f", breadth {b.get('pct_above_ema50')}% on {b.get('session')} (n={b.get('n_symbols')})" if b else ""))
    return 0


def run_explain(params: PullbackParams, symbols: list[str]) -> int:
    for sym in symbols:
        df = get_history_dual_api(sym, datetime.now() - timedelta(days=LOOKBACK_YEARS * 365), datetime.now())
        if df is None or df.empty:
            print(f"{sym}: no data")
            continue
        from pullback_5phase import run_explain_symbol
        run_explain_symbol(sym, df, params, None)
    return 0


def run_digest() -> int:
    st = load_own_state()
    print(f"Last run: {st.get('last_run')} at {st.get('last_run_at')}")
    b = st.get("breadth_cache") or {}
    if b:
        print(f"Breadth (>EMA50): {b.get('pct_above_ema50')}% on {b.get('session')} "
              f"(n={b.get('n_symbols')}, gate in live preset >= 42%)")
    print(f"Open: {len(st.get('open') or [])} | Closed: {len(st.get('closed') or [])}")
    for r in (st.get("open") or []):
        print(f"  OPEN {r.get('symbol')} brk={r.get('breakout_session')} entry={r.get('entry_session')} "
              f"@{r.get('entry')} SL={r.get('cur_stop')} TP1={r.get('tp1_price')} MFE={r.get('mfe_pct')}% "
              f"last_checked={r.get('last_checked')}")
    closed = st.get("closed") or []
    if closed:
        nets = [float(r["net_pct"]) for r in closed if r.get("net_pct") is not None]
        if nets:
            import statistics
            print(f"  Closed scorecard: n={len(nets)} win={sum(1 for v in nets if v > 0) / len(nets) * 100:.1f}% "
                  f"exp={statistics.fmean(nets):+.2f}%")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="5-Phase + Pullback live scanner (weekly V2 parity)")
    ap.add_argument("--mode", type=str, default="auto", choices=["auto", "intraday", "postclose", "explain", "digest"])
    ap.add_argument("--symbols", type=str, default="", help="Comma-separated subset (default: Nifty500)")
    ap.add_argument("--preset", type=str,
                    default=os.getenv("PULLBACK_PRESET") or DEFAULT_LIVE_PRESET,
                    help="Pullback preset (default: $PULLBACK_PRESET or v2_opt)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="Run intraday forming scan even before 14:45 IST / outside market hours")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    params = PullbackParams.from_preset(args.preset)

    mode = args.mode
    now = ist_now()
    hm = now.hour * 60 + now.minute
    in_session = now.weekday() < 5 and OPEN_IST_MIN <= hm <= CLOSE_IST_MIN
    if mode == "auto":
        mode = "intraday" if in_session else "postclose"
    if mode == "intraday" and not in_session and not args.force:
        print(f"Intraday slot outside market hours ({now.strftime('%H:%M')} IST) — running postclose instead")
        mode = "postclose"

    if mode == "digest":
        return run_digest()

    if args.symbols:
        symbols = [s.strip().upper().replace(".NS", "") for s in args.symbols.split(",") if s.strip()]
    else:
        symbols = load_nifty500_symbols()
    max_syms = os.getenv("MAX_SYMBOLS")
    if max_syms and not args.symbols:
        try:
            symbols = symbols[:int(max_syms)]
        except ValueError:
            pass
    fa = _forming_after_min()
    print(f"Mode={mode} Universe={len(symbols)} Preset={params.preset_name} "
          f"require_52w={params.require_52w} breadth_gate={params.min_market_breadth_pct:.0f}% "
          f"forming_after={fa // 60:02d}:{fa % 60:02d} IST")

    if mode == "explain":
        return run_explain(params, symbols)

    bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")

    if mode == "intraday":
        return run_intraday(params, symbols, args.dry_run, bot_token, chat_id, force=args.force)
    return run_postclose(params, symbols, args.dry_run, bot_token, chat_id)


if __name__ == "__main__":
    sys.exit(main())
