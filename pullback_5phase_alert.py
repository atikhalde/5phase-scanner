#!/usr/bin/env python3
"""
5-Phase Breakout + 2-3 Candle Pullback Turn — Live Alert (V2, default preset v2_exact).

Live companion to pullback_5phase.py --preset v2_exact (the default:
weekly V2 pullback rules verbatim, 5-phase breakout anchor). Watches fresh 5-phase
Phase1+2+3 breakouts (scanner.py parity) and fires when a +2/+3 turn candle
qualifies — zero hindsight — then tracks the open book through Tranche-1
(+1.40R), -0.50R runner protection, Chandelier 3.8xATR trailing, and
small-loss invalidations.

Modes:
  --mode intraday   ~15:16 IST: forming turn while today's close is fillable
                     -> ⚡ PULLBACK TURN FORMING (does not touch the book)
  --mode postclose  ~16:15 IST: confirmed EOD entries into
                     pullback_5phase_state.json (✅ CONFIRMED) + walks open
                     trades for 🎯 TP1 / 🔒 RISK-FREE / 🏁🛑 EXIT alerts
  --mode explain    bar-by-bar gate funnel for --symbols (no alerts/mutations)
  --mode digest     open book + closed scorecard (0 API calls)

Isolation: reads universe + history via daily_scanner helpers (Dhan primary,
yfinance fallback). Writes ONLY pullback_5phase_state.json plus an optional
.alert-state alert outbox; the shared dedup registry is owned by the
notification job (or the local direct-send registry).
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
    get_history_dual_api,
    load_nifty500_symbols,
    is_fresh,
    last_data_date,
    expected_trading_day,
    has_current_session_data,
    ist_now,
    ist_today,
)
from pullback_5phase import (
    DEFAULT_PRESET,
    PullbackParams,
    causal_daily_features,
    enumerate_5phase_breakouts,
    evaluate_pullback_event,
    walk_pullback_trade,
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
        "entry": round(float(tr.entry), 2),
        "stop": round(float(tr.stop), 2),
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
        "risk_free_notified": False,
        "mfe_pct": 0.0,
    }


def params_capital() -> float:
    try:
        return float(os.getenv("STRATEGY_CAPITAL", "100000"))
    except ValueError:
        return 100000.0


# --------------------------------------------------------------------------- #
#  Discovery: fresh breakouts + pullback evaluation per symbol
# --------------------------------------------------------------------------- #
def discover_trades(symbols: list[str], params: PullbackParams,
                    lookback_days: int = 45,
                    from_date=None, to_date=None) -> tuple[list[dict], dict[str, pd.DataFrame]]:
    """
    Returns (candidate_trades, frames). Each candidate is a dict with the
    PullbackTrade + min_pb_low + feats dates for session lookup.
    """
    candidates: list[dict] = []
    frames: dict[str, pd.DataFrame] = {}
    from_date = from_date or (datetime.now() - timedelta(days=2 * 365))
    to_date = to_date or datetime.now()
    cutoff = (datetime.now() - timedelta(days=lookback_days)).date()
    for sym in symbols:
        try:
            df = get_history_dual_api(sym, from_date, to_date)
            if df is None or df.empty or len(df) < 220:
                continue
            if not is_fresh(df):
                continue
            frames[sym] = df
            events = enumerate_5phase_breakouts(sym, df, None, params.dry_thresh, params.vol_break)
            recent = [e for e in events if date.fromisoformat(e.session) >= cutoff]
            if not recent:
                continue
            d = df.copy()
            d["Date"] = pd.to_datetime(d["Date"])
            d = d.sort_values("Date").reset_index(drop=True)
            feats = causal_daily_features(d)
            for ev in recent:
                notes: list[str] = []
                tr = evaluate_pullback_event(ev, feats, params, explain_log=notes)
                if tr is None:
                    continue
                # min_pb_low for the book (needed by walker pb_low_close exit)
                k = _find_idx(feats, tr.entry_session)
                min_pb_low = float(feats["l"][k]) if k is not None else float(tr.stop)
                # recompute exact min pb low from peak..entry window
                if k is not None and ev.idx is not None:
                    lo = min(float(feats["l"][j]) for j in range(ev.idx + 1, k + 1)) if k > ev.idx else min_pb_low
                    min_pb_low = lo
                candidates.append({"trade": tr, "min_pb_low": min_pb_low, "feats": feats})
        except Exception as e:
            log.warning("discover %s failed: %s", sym, e)
            continue
    return candidates, frames


def _send(bot_token, chat_id, msg: str, dry_run: bool, alert_key: str | None = None) -> bool:
    if dry_run:
        print("[DRY-RUN] " + msg)
        return True
    if outbox_enabled():
        if not alert_key:
            raise ValueError("an alert key is required when queueing pullback alerts")
        return enqueue_alert(alert_key, msg)
    return send_telegram_message(bot_token, chat_id, msg)


# --------------------------------------------------------------------------- #
#  Modes
# --------------------------------------------------------------------------- #
def run_intraday(params: PullbackParams, symbols: list[str], dry_run: bool,
                 bot_token: str | None, chat_id: str | None) -> int:
    registry = load_alert_state()
    today = ist_today().isoformat()
    candidates, _ = discover_trades(symbols, params)
    sent = 0
    for cand in candidates:
        tr = cand["trade"]
        if tr.entry_session != today:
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
        if not alert_is_new(registry, key):
            print(f"DEDUP: already sent {key}")
            continue
        msg = format_pullback_forming(msg_trade, tr.symbol)
        ok = _send(bot_token, chat_id, msg, dry_run, alert_key=key)
        if ok:
            mark_alert_sent(registry, key)
            sent += 1
    save_alert_state(registry)
    print(f"Intraday pass done: {sent} forming alert(s) sent ({len(candidates)} candidates)")
    return 0


def run_postclose(params: PullbackParams, symbols: list[str], dry_run: bool,
                  bot_token: str | None, chat_id: str | None,
                  catchup_sessions: int = 3) -> int:
    registry = load_alert_state()
    st = load_own_state()
    valid_sessions = set(_recent_sessions(catchup_sessions))
    candidates, frames = discover_trades(symbols, params)
    book_keys = _book_cycle_keys(st)
    sent = 0

    # --- Confirm new entries ---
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
        if alert_is_new(registry, key):
            msg = format_pullback_confirm(rec, tr.symbol)
            if _send(bot_token, chat_id, msg, dry_run, alert_key=key):
                mark_alert_sent(registry, key)
                sent += 1
        else:
            print(f"DEDUP: already sent {key}")

    # --- Walk open book ---
    still_open: list[dict] = []
    for rec in (st.get("open") or []):
        sym = rec.get("symbol", "")
        df = frames.get(sym)
        if df is None:
            # Fetch history for book symbols not in today's discovery set
            try:
                df = get_history_dual_api(sym, datetime.now() - timedelta(days=2 * 365), datetime.now())
            except Exception:
                df = None
        if df is None or df.empty:
            still_open.append(rec)
            continue
        d = df.copy()
        d["Date"] = pd.to_datetime(d["Date"])
        d = d.sort_values("Date").reset_index(drop=True)
        feats = causal_daily_features(d)
        entry_idx = _find_idx(feats, rec.get("entry_session", ""))
        if entry_idx is None:
            still_open.append(rec)
            continue
        entry_px = float(rec["entry"])
        stop_px = float(rec["stop"])
        min_pb_low = float(rec.get("min_pb_low", stop_px))
        # Honour a fixed-RR target when the preset uses one (V1); V2 uses the
        # scale-out + Chandelier path and passes None.
        target_px = (entry_px + float(params.target_rr) * max(entry_px - stop_px, 1e-9)
                     if params.target_mode == "rr" else None)
        walk = walk_pullback_trade(feats, entry_idx, entry_px, stop_px, target_px, params, min_pb_low=min_pb_low)
        # MFE since entry (for TP1 / risk-free detection)
        highs = feats["h"][entry_idx + 1:] if entry_idx + 1 < len(feats["h"]) else []
        mfe = max([0.0] + [(float(x) / entry_px - 1.0) * 100.0 for x in highs]) if len(highs) else 0.0
        rec["mfe_pct"] = round(float(mfe), 2)
        r_dist = max(entry_px - stop_px, 1e-9)
        tp1_px = float(rec.get("tp1_price", entry_px + params.scale_out_r * r_dist))

        if walk is not None:
            # Exited by today. If TP1 was hit en route and not yet notified, send TP1 first.
            if walk.get("leg1_hit") and not rec.get("leg1_hit"):
                rec["leg1_hit"] = True
                rec["cur_stop"] = round(float(entry_px + params.post_scale_stop_r * r_dist), 2)
                key = event_key("pullback_exit", {"entry_session": rec["entry_session"],
                                                  "exit_reason": "tp1",
                                                  "exit_session": walk["exit_session"]}, sym)
                if alert_is_new(registry, key):
                    msg = format_pullback_exit({**rec, "exit_reason": "tp1"}, sym)
                    if _send(bot_token, chat_id, msg, dry_run, alert_key=key):
                        mark_alert_sent(registry, key)
                        sent += 1
            closed_rec = dict(rec)
            closed_rec.update({
                "exit_session": walk["exit_session"],
                "exit_price": round(float(walk["exit_price"]), 2),
                "exit_reason": walk["exit_reason"],
                "sessions_held": walk["sessions_held"],
                "net_pct": round(float(walk["net_pct"]), 2),
                "r_multiple": round(float(walk["net_pct"] / max(float(rec["risk_pct"]), 1e-9)), 2),
            })
            st.setdefault("closed", []).append(closed_rec)
            key = event_key("pullback_exit", {"entry_session": rec["entry_session"],
                                              "exit_reason": walk["exit_reason"],
                                              "exit_session": walk["exit_session"]}, sym)
            if alert_is_new(registry, key):
                msg = format_pullback_exit(closed_rec, sym)
                if _send(bot_token, chat_id, msg, dry_run, alert_key=key):
                    mark_alert_sent(registry, key)
                    sent += 1
            continue

        # Still open: TP1 / risk-free checks
        if not rec.get("leg1_hit") and len(highs) and float(max(highs)) >= tp1_px:
            rec["leg1_hit"] = True
            rec["cur_stop"] = round(float(entry_px + params.post_scale_stop_r * r_dist), 2)
            key = event_key("pullback_exit", {"entry_session": rec["entry_session"],
                                              "exit_reason": "tp1",
                                              "exit_session": ist_today().isoformat()}, sym)
            if alert_is_new(registry, key):
                msg = format_pullback_exit({**rec, "exit_reason": "tp1"}, sym)
                if _send(bot_token, chat_id, msg, dry_run, alert_key=key):
                    mark_alert_sent(registry, key)
                    sent += 1
        # Chandelier risk-free: highest high - 3.8*ATR above entry after +2R
        if rec.get("leg1_hit") and not rec.get("risk_free_notified") and len(highs):
            highest = float(max(highs))
            if (highest - entry_px) / r_dist >= params.trail_activate_r:
                atr_now = float(feats["atr14"][-1]) if len(feats["atr14"]) else float(rec.get("atr14", 0))
                chand = highest - params.chandelier_atr_mult * atr_now
                if chand > entry_px and chand > float(rec.get("cur_stop", stop_px)):
                    rec["cur_stop"] = round(float(chand), 2)
                    rec["risk_free_notified"] = True
                    key = event_key("pullback_exit", {"entry_session": rec["entry_session"],
                                                      "exit_reason": "risk_free",
                                                      "exit_session": ist_today().isoformat()}, sym)
                    if alert_is_new(registry, key):
                        msg = format_pullback_exit({**rec, "exit_reason": "risk_free"}, sym)
                        if _send(bot_token, chat_id, msg, dry_run, alert_key=key):
                            mark_alert_sent(registry, key)
                            sent += 1
        still_open.append(rec)

    st["open"] = still_open
    st["last_run"] = "postclose"
    st["last_run_at"] = ist_now().isoformat(timespec="seconds")
    save_own_state(st)
    save_alert_state(registry)
    print(f"Postclose pass done: {sent} alert(s) sent, open={len(st['open'])}, closed={len(st['closed'])}")
    return 0


def run_explain(params: PullbackParams, symbols: list[str]) -> int:
    for sym in symbols:
        df = get_history_dual_api(sym, datetime.now() - timedelta(days=2 * 365), datetime.now())
        if df is None or df.empty:
            print(f"{sym}: no data")
            continue
        from pullback_5phase import run_explain_symbol
        run_explain_symbol(sym, df, params, None)
    return 0


def run_digest() -> int:
    st = load_own_state()
    print(f"Last run: {st.get('last_run')} at {st.get('last_run_at')}")
    print(f"Open: {len(st.get('open') or [])} | Closed: {len(st.get('closed') or [])}")
    for r in (st.get("open") or []):
        print(f"  OPEN {r.get('symbol')} brk={r.get('breakout_session')} entry={r.get('entry_session')} "
              f"@{r.get('entry')} SL={r.get('cur_stop')} TP1={r.get('tp1_price')} MFE={r.get('mfe_pct')}%")
    closed = st.get("closed") or []
    if closed:
        nets = [float(r["net_pct"]) for r in closed if r.get("net_pct") is not None]
        if nets:
            import statistics
            print(f"  Closed scorecard: n={len(nets)} win={sum(1 for v in nets if v > 0) / len(nets) * 100:.1f}% "
                  f"exp={statistics.fmean(nets):+.2f}%")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="5-Phase + Pullback live alert")
    ap.add_argument("--mode", type=str, default="auto", choices=["auto", "intraday", "postclose", "explain", "digest"])
    ap.add_argument("--symbols", type=str, default="", help="Comma-separated subset (default: Nifty500)")
    ap.add_argument("--preset", type=str, default=DEFAULT_PRESET)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="Run intraday even outside market hours")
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
    print(f"Mode={mode} Universe={len(symbols)} Preset={params.preset_name}")

    if mode == "explain":
        return run_explain(params, symbols)

    bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")

    if mode == "intraday":
        return run_intraday(params, symbols, args.dry_run, bot_token, chat_id)
    return run_postclose(params, symbols, args.dry_run, bot_token, chat_id)


if __name__ == "__main__":
    sys.exit(main())
