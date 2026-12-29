#!/usr/bin/env python3
"""
5-Phase Breakout + EMA9/EMA15 Touch + PDC — Live Scanner (edge preset).

Live companion to backtest_5phase_touch_pdc.py. Discovery is the backtest
engine itself (params_from_preset), so live signals are exactly the trades
the backtest would take — no re-implemented signal logic:

    Stage-1 : fresh 5-phase Phase1+2+3 breakout (scanner.py parity:
              anchor = deepest 90d+ high cleared by close & unbroken by CLOSE
              90d -- EVERY 90d+ level breakout fires, Dry90>=8 (and
              <=max_dry90), Close>Anchor + VolRatio>1.5 + Close>EMA50)
    Touch   : first candle after the breakout whose Low pierces the EMA(s)
              (edge preset: EMA9 OR EMA15) inside the wait window
    Entry   : NEXT candle closes > EMA9 and > prior close (PDC), filled at
              its close; entry wait must be 9-10 sessions (edge preset)
    Gates   : causal rally-by-entry (high > breakout high x1.01 by entry),
              entry ₹100-2000, stop-distance (risk %) 5-11%
    Stop    : swing low (breakout+1..entry) -0.5%, static (no trail)
    Hold    : 10 sessions, then time exit at that close

Modes (mirroring pullback_5phase_alert.py):
  --mode intraday   >=14:45 IST (FORMING_AFTER_IST): ⚡ PDC FORMING alerts
                    for today's entry bar while it is still fillable at the
                    close, plus 🛑 SL-touch heads-ups for the open book.
                    Book unchanged; postclose confirms.
  --mode postclose  ~16:15 IST: ✅ CONFIRMED entries (3-session catch-up)
                    into touch_pdc_5phase_state.json + causal book stepping
                    (static SL / 10-session time exit) with 🏁🛑 EXIT alerts.
  --mode explain    engine trade list + funnel for --symbols (no alerts)
  --mode digest     open book + closed scorecard (0 API calls)

Isolation: reads the full NSE universe (full_scanner.load_full_eq_symbols:
live EQUITY_L.csv -> local cache -> dhan_security_map.json -> Nifty500
fallback) and history via daily_scanner helpers (Dhan primary, yfinance
fallback) or --data-dir CSVs. Writes ONLY the state file plus the
optional .alert-state alert outbox (shared dedup registry owned by the
notification job, exactly like the pullback/daily/full scanner workflows).

Preset: --preset / env TOUCHPDC_PRESET, default `edge` (either-EMA touch,
wait 9-10, rally gate, Dry90 10-30, risk 5-11%, wide SL, no trail, hold 10 —
the IS/OOS-validated preset from optimize_5phase_touch_pdc.py +
optimize_5phase_edge_risk.py). `--preset default` = flag-and-pole parity.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from alert_state import (
    enqueue_alert,
    event_key,
    is_new as alert_is_new,
    load_state as load_alert_state,
    mark_sent as mark_alert_sent,
    outbox_enabled,
    save_state as save_alert_state,
)
from backtest_5phase_touch_pdc import (
    PRESET_CHOICES,
    TouchPdcParams,
    _fmt_dt,
    _simulate_forward,
    backtest_symbol_5phase_touch_pdc,
    load_daily_csv,
    normalize_daily,
    params_from_preset,
)
from daily_scanner import (
    LOOKBACK_YEARS,
    get_history_dual_api,
    is_fresh,
    ist_now,
    ist_today,
)
from full_scanner import load_full_eq_symbols
from scanner import prepare_df
from telegram_helper import (
    format_touchpdc_confirm,
    format_touchpdc_exit,
    format_touchpdc_forming,
    send_telegram_message,
)

ROOT = Path(__file__).resolve().parent
IST = ZoneInfo("Asia/Kolkata")
CLOSE_IST_MIN = 15 * 60 + 30
OPEN_IST_MIN = 9 * 60 + 15
# Live book of signaled touch+PDC trades. Committed by the alert workflow;
# override with --state / TOUCHPDC_5PHASE_STATE for local dry runs.
DEFAULT_STATE = ROOT / "touch_pdc_5phase_state.json"

log = logging.getLogger("touch_pdc_5phase_alert")


# --------------------------------------------------------------------------- #
#  State helpers
# --------------------------------------------------------------------------- #
def _state_path(cli_path: str | None = None) -> Path:
    return Path(cli_path or os.environ.get("TOUCHPDC_5PHASE_STATE") or DEFAULT_STATE)


def load_own_state(path: Path) -> dict:
    try:
        with open(path) as f:
            d = json.load(f)
        if isinstance(d, dict):
            d.setdefault("open", [])
            d.setdefault("closed", [])
            return d
    except (OSError, json.JSONDecodeError):
        pass
    return {"version": 1, "open": [], "closed": [], "last_run": None, "last_run_at": None}


def save_own_state(st: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def _cycle_key(symbol: str, breakout_date: str) -> str:
    return f"{symbol}|{str(breakout_date)[:10]}"


def _book_cycle_keys(st: dict) -> set:
    keys = set()
    for r in (st.get("open") or []) + (st.get("closed") or []):
        keys.add(_cycle_key(r.get("symbol", ""), r.get("breakout_date", "")))
    return keys


def _completed_session(now: datetime | None = None) -> date:
    """Last completed NSE session as of `now` (before 15:30 = previous session)."""
    now = now or ist_now()
    d = now.date()
    if now.hour * 60 + now.minute < CLOSE_IST_MIN:
        d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def _recent_sessions(n: int, end_date: date) -> list:
    """Last n weekday sessions ending at end_date (inclusive), oldest first."""
    out = []
    d = end_date
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d -= timedelta(days=1)
    return list(reversed(out))


def _parse_hhmm_min(hhmm: str, default_min: int = 14 * 60 + 45) -> int:
    try:
        h_s, m_s = str(hhmm or "").strip().split(":", 1)
        return int(h_s) * 60 + int(m_s)
    except (ValueError, TypeError):
        return default_min


def _forming_after_min() -> int:
    """Earliest IST minute for forming-entry alerts (env FORMING_AFTER_IST)."""
    return _parse_hhmm_min(os.getenv("FORMING_AFTER_IST", "14:45"))


def _hhmm(now: datetime | None = None) -> int:
    now = now or ist_now()
    return now.hour * 60 + now.minute


# --------------------------------------------------------------------------- #
#  Data access (API via daily_scanner, or injected frames / --data-dir CSVs)
# --------------------------------------------------------------------------- #
def _fetch_frame(symbol: str, from_date, to_date) -> pd.DataFrame | None:
    try:
        return get_history_dual_api(symbol, from_date, to_date)
    except Exception as e:
        log.warning("fetch %s failed: %s", symbol, e)
        return None


def _get_frame(symbol: str, frames: dict | None, from_date, to_date,
               fresh_required: bool = True) -> pd.DataFrame | None:
    if frames is not None and symbol in frames:
        return frames[symbol]
    df = _fetch_frame(symbol, from_date, to_date)
    if df is None or df.empty or len(df) < 200:
        return None
    if fresh_required and not is_fresh(df):
        log.info("skip %s: stale data", symbol)
        return None
    if frames is not None:
        frames[symbol] = df
    return df


def build_frames(symbols: list, data_dir: Path, from_str: str, to_str: str) -> dict:
    """Offline mode: load eod2-style CSVs (lowercase stems) from --data-dir."""
    frames: dict = {}
    for sym in symbols:
        for name in (f"{sym.lower()}.csv", f"{sym}.csv", f"{sym.lower()}.ns.csv"):
            p = data_dir / name
            if p.exists():
                df = load_daily_csv(p, since=from_str, until=to_str)
                if df is not None and len(df) >= 200:
                    frames[sym] = df
                break
    return frames


# --------------------------------------------------------------------------- #
#  Discovery + book stepping (engine parity)
# --------------------------------------------------------------------------- #
def discover_symbol(symbol: str, df: pd.DataFrame, params: TouchPdcParams,
                    start_str: str, end_str: str):
    """Engine trades for one symbol in the signal window (backtest parity)."""
    if df is None or len(df) < 200:
        return []
    try:
        return backtest_symbol_5phase_touch_pdc(
            symbol, symbol, df, params, start_date=start_str, end_date=end_str)
    except Exception as e:
        log.warning("discover %s failed: %s", symbol, e)
        return []


def _trade_to_book(tr) -> dict:
    return {
        "symbol": tr.symbol,
        "breakout_date": tr.breakout_date,
        "anchor_date": tr.anchor_date,
        "anchor_high": round(float(tr.anchor_high), 2),
        "days_since": int(tr.days_since),
        "dry90": int(tr.dry90),
        "breakout_close": round(float(tr.breakout_close), 2),
        "touch_date": tr.touch_date,
        "touch_ema": tr.touch_ema,
        "entry_date": tr.entry_date,
        "entry_price": round(float(tr.entry_price), 2),
        "sl_price": round(float(tr.sl_price), 2),
        "risk_pct": round(float(tr.risk_pct), 2),
        "wait_days": int(tr.wait_days),
    }


def _prep_arrays(df: pd.DataFrame):
    prep = prepare_df(normalize_daily(df))
    dates = [_fmt_dt(ts) for ts in pd.to_datetime(prep["Date"]).to_numpy()]
    return (prep["Open"].to_numpy(dtype=float), prep["High"].to_numpy(dtype=float),
            prep["Low"].to_numpy(dtype=float), prep["Close"].to_numpy(dtype=float),
            dates)


def step_touchpdc_trade(rec: dict, df: pd.DataFrame, params: TouchPdcParams):
    """Replay one booked trade causally to the last bar (engine exit parity).

    Returns (updated_rec, exit_info_or_None). Static SL + hold cap only
    (the edge preset has no trail); gap-through stops fill at the open via
    _simulate_forward.
    """
    o, h, l, c, dates = _prep_arrays(df)
    try:
        entry_idx = dates.index(str(rec["entry_date"])[:10])
    except ValueError:
        return rec, None
    trail = np.full(len(c), -np.inf)
    sim, exit_idx = _simulate_forward(
        o, h, l, c, dates, entry_idx, float(rec["entry_price"]),
        float(rec["sl_price"]), trail, float(params.sl_buffer_pct),
        int(params.max_hold_days))
    upd = dict(rec)
    upd["last_checked"] = dates[-1]
    upd["sessions_held"] = int(exit_idx - entry_idx)
    upd["mfe_pct"] = round(float(sim["mfe_pct"]), 2)
    if sim["outcome"] == "OPEN":
        return upd, None
    info = dict(upd)
    info.update({
        "exit_reason": sim["outcome"],
        "exit_date": dates[exit_idx],
        "exit_price": round(float(sim["exit_price"]), 2),
        "net_pct": round(float(sim["ret_pct"]) - float(params.round_trip_cost_pct), 2),
        "r_multiple": round(float(sim["r_mult"]), 3),
        "hold_days": int(exit_idx - entry_idx),
    })
    return info, info


def _send(bot_token, chat_id, msg: str, dry_run: bool, alert_key: str | None = None) -> bool:
    if dry_run:
        print("[DRY-RUN] " + msg)
        return True
    if outbox_enabled():
        if not alert_key:
            raise ValueError("an alert key is required when queueing touch+PDC alerts")
        return enqueue_alert(alert_key, msg)
    return send_telegram_message(bot_token, chat_id, msg)


def _window(as_of_date: date) -> tuple:
    start_str = (as_of_date - timedelta(days=75)).isoformat()
    return start_str, as_of_date.isoformat()


# --------------------------------------------------------------------------- #
#  Modes
# --------------------------------------------------------------------------- #
def run_intraday(params: TouchPdcParams, symbols: list, dry_run: bool,
                 bot_token: str | None, chat_id: str | None,
                 force: bool = False, now: datetime | None = None,
                 frames: dict | None = None, as_of: date | None = None,
                 state_path: Path | None = None) -> int:
    registry = load_alert_state()
    st = load_own_state(state_path or _state_path())
    today_str = (as_of or ist_today()).isoformat()
    start_str, end_str = _window(as_of or date.fromisoformat(today_str))
    from_date = (as_of or ist_today()) - timedelta(days=LOOKBACK_YEARS * 365)
    to_date = datetime.combine(as_of or ist_today(), datetime.max.time())
    forming_min = _forming_after_min()
    in_forming = force or _hhmm(now) >= forming_min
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

    # --- Live heads-ups for the open book on today's forming bar ---
    for rec in (st.get("open") or []):
        sym = str(rec.get("symbol", ""))
        df = _get_frame(sym, frames, from_date, to_date, fresh_required=False)
        if df is None or df.empty:
            continue
        _o, _h, l, _c, dates = _prep_arrays(df)
        if not dates or dates[-1] != today_str:
            continue
        sl = float(rec.get("sl_price") or 0.0)
        if sl > 0 and float(l[-1]) <= sl:
            key = event_key("touchpdc_exit", {"entry_date": rec["entry_date"],
                                              "exit_reason": "sl_live",
                                              "exit_date": today_str}, sym)
            _alert(key, format_touchpdc_exit({**rec, "exit_reason": "sl_live"}, sym))

    if not in_forming:
        print(f"Intraday pass: before forming window (now {_hhmm(now)//60:02d}:{_hhmm(now)%60:02d} IST "
              f"< {forming_min//60:02d}:{forming_min%60:02d} IST) - {sent} open-book alert(s) sent, "
              f"forming entries queued until the window opens (or --force)")
        save_alert_state(registry)
        return 0

    # --- Forming PDC entries for today (still fillable at the close) ---
    for sym in symbols:
        df = _get_frame(sym, frames, from_date, to_date, fresh_required=True)
        if df is None:
            continue
        for tr in discover_symbol(sym, df, params, start_str, end_str):
            if tr.entry_date != today_str:
                continue
            if _cycle_key(sym, tr.breakout_date) in book_keys:
                continue
            rec = _trade_to_book(tr)
            key = event_key("touchpdc_forming", rec, sym)
            _alert(key, format_touchpdc_forming(rec, sym))
    save_alert_state(registry)
    print(f"Intraday pass done: {sent} alert(s) sent (book unchanged, postclose confirms)")
    return 0


def run_postclose(params: TouchPdcParams, symbols: list, dry_run: bool,
                  bot_token: str | None, chat_id: str | None,
                  frames: dict | None = None, as_of: date | None = None,
                  state_path: Path | None = None, catchup_sessions: int = 3) -> int:
    registry = load_alert_state()
    path = state_path or _state_path()
    st = load_own_state(path)
    as_of_date = as_of or _completed_session()
    valid_sessions = set(_recent_sessions(catchup_sessions, as_of_date))
    start_str, end_str = _window(as_of_date)
    from_date = as_of_date - timedelta(days=LOOKBACK_YEARS * 365)
    to_date = datetime.combine(as_of_date, datetime.max.time())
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

    # --- Confirm new entries (catch-up window) ---
    for sym in symbols:
        df = _get_frame(sym, frames, from_date, to_date, fresh_required=True)
        if df is None:
            continue
        for tr in discover_symbol(sym, df, params, start_str, end_str):
            if tr.entry_date not in valid_sessions:
                continue
            ckey = _cycle_key(sym, tr.breakout_date)
            if ckey in book_keys:
                continue
            rec = _trade_to_book(tr)
            st.setdefault("open", []).append(rec)
            book_keys.add(ckey)
            _alert(event_key("touchpdc_confirm", rec, sym),
                   format_touchpdc_confirm(rec, sym))

    # --- Walk the book (causal replay to the last completed bar) ---
    still_open: list = []
    for rec in list(st.get("open") or []):
        sym = str(rec.get("symbol", ""))
        df = _get_frame(sym, frames, from_date, to_date, fresh_required=False)
        if df is None or df.empty:
            still_open.append(rec)
            continue
        info, exit_info = step_touchpdc_trade(rec, df, params)
        if exit_info is not None:
            st.setdefault("closed", []).append(exit_info)
            _alert(event_key("touchpdc_exit", exit_info, sym),
                   format_touchpdc_exit(exit_info, sym))
        else:
            still_open.append(info)

    st["open"] = still_open
    st["last_run"] = "postclose"
    st["last_run_at"] = ist_now().isoformat(timespec="seconds")
    save_own_state(st, path)
    save_alert_state(registry)
    print(f"Postclose pass done: {sent} alert(s) sent, open={len(st['open'])}, closed={len(st['closed'])}")
    return 0


def run_explain(params: TouchPdcParams, symbols: list,
                frames: dict | None = None, as_of: date | None = None) -> int:
    as_of_date = as_of or _completed_session()
    start_str = (as_of_date - timedelta(days=120)).isoformat()
    end_str = as_of_date.isoformat()
    from_date = as_of_date - timedelta(days=LOOKBACK_YEARS * 365)
    to_date = datetime.combine(as_of_date, datetime.max.time())
    for sym in symbols:
        df = _get_frame(sym, frames, from_date, to_date, fresh_required=False)
        if df is None:
            print(f"{sym}: no data")
            continue
        funnel: dict = {}
        trades = backtest_symbol_5phase_touch_pdc(
            sym, sym, df, params, start_date=start_str, end_date=end_str, funnel=funnel)
        print(f"{sym}: {len(trades)} trade(s) | funnel={funnel}")
        for tr in trades:
            print(f"  brk={tr.breakout_date} touch={tr.touch_date}({tr.touch_ema}) "
                  f"entry={tr.entry_date}@{tr.entry_price:.2f} SL={tr.sl_price:.2f} "
                  f"risk={tr.risk_pct:.2f}% wait={tr.wait_days}d -> {tr.outcome}"
                  + ("" if tr.outcome == "OPEN" else
                     f" exit={tr.exit_date}@{tr.exit_price:.2f} net={tr.net_pct:+.2f}% ({tr.r_multiple:+.2f}R)"))
    return 0


def run_digest(state_path: Path | None = None) -> int:
    st = load_own_state(state_path or _state_path())
    print(f"Last run: {st.get('last_run')} at {st.get('last_run_at')}")
    print(f"Open: {len(st.get('open') or [])} | Closed: {len(st.get('closed') or [])}")
    for r in (st.get("open") or []):
        print(f"  OPEN {r.get('symbol')} brk={r.get('breakout_date')} entry={r.get('entry_date')} "
              f"@{r.get('entry_price')} SL={r.get('sl_price')} risk={r.get('risk_pct')}% "
              f"wait={r.get('wait_days')}d MFE={r.get('mfe_pct')}% last_checked={r.get('last_checked')}")
    nets = [float(r["net_pct"]) for r in (st.get("closed") or []) if r.get("net_pct") is not None]
    if nets:
        print(f"  Closed scorecard: n={len(nets)} win={sum(1 for v in nets if v > 0) / len(nets) * 100:.1f}% "
              f"exp={statistics.fmean(nets):+.2f}%")
    return 0


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="5-Phase Touch+PDC live scanner (edge preset)")
    ap.add_argument("--mode", type=str, default="auto",
                    choices=["auto", "intraday", "postclose", "explain", "digest"])
    ap.add_argument("--symbols", type=str, default="",
                    help="Comma-separated subset (default: full NSE universe)")
    ap.add_argument("--preset", type=str,
                    default=os.getenv("TOUCHPDC_PRESET") or "edge",
                    choices=list(PRESET_CHOICES),
                    help="Touch+PDC preset (default: $TOUCHPDC_PRESET or edge)")
    ap.add_argument("--data-dir", type=str, default="",
                    help="Offline mode: read eod2-style daily CSVs from this dir instead of the APIs")
    ap.add_argument("--as-of", type=str, default="",
                    help="Override the session date YYYY-MM-DD (tests / backfill; default: IST-derived)")
    ap.add_argument("--state", type=str, default="",
                    help="State file path (default: $TOUCHPDC_5PHASE_STATE or touch_pdc_5phase_state.json)")
    ap.add_argument("--dry-run", action="store_true", help="Print alerts instead of sending to Telegram")
    ap.add_argument("--force", action="store_true",
                    help="Run intraday forming scan even before 14:45 IST / outside market hours")
    ap.add_argument("--min-entry-vol-ratio", type=float, default=None,
                    help="Override the entry-bar VolRatio floor (0 = off; edge preset: 0.5)")
    ap.add_argument("--require-bull-regime", dest="require_bull_regime",
                    action=argparse.BooleanOptionalAction, default=None,
                    help="Reject entries when the market index is not bullish "
                         "(needs --regime-index-csv; off by default)")
    ap.add_argument("--regime-index-csv", type=str, default=None,
                    help="Path to a daily index CSV (Date,Close) for --require-bull-regime")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    params = params_from_preset(args.preset)
    from dataclasses import replace as _dc_replace
    _overrides = {}
    if args.min_entry_vol_ratio is not None:
        _overrides["min_entry_vol_ratio"] = float(args.min_entry_vol_ratio)
    if args.require_bull_regime is not None:
        _overrides["require_bull_regime"] = bool(args.require_bull_regime)
    if args.regime_index_csv is not None:
        _overrides["regime_index_csv"] = str(args.regime_index_csv)
    if _overrides:
        params = _dc_replace(params, **_overrides)
    state_path = _state_path(args.state or None)
    as_of_date = date.fromisoformat(args.as_of) if args.as_of else None

    mode = args.mode
    now = ist_now()
    hm = now.hour * 60 + now.minute
    in_session = now.weekday() < 5 and OPEN_IST_MIN <= hm <= CLOSE_IST_MIN
    if mode == "auto":
        mode = "intraday" if in_session else "postclose"
    if mode == "intraday" and not in_session and not args.force and not args.as_of:
        print(f"Intraday slot outside market hours ({now.strftime('%H:%M')} IST) — running postclose instead")
        mode = "postclose"

    if mode == "digest":
        return run_digest(state_path)

    if args.symbols:
        symbols = [s.strip().upper().replace(".NS", "") for s in args.symbols.split(",") if s.strip()]
    else:
        symbols = load_full_eq_symbols()
    max_syms = os.getenv("MAX_SYMBOLS")
    if max_syms and not args.symbols:
        try:
            symbols = symbols[:int(max_syms)]
        except ValueError:
            pass

    frames = None
    if args.data_dir:
        eff_as_of = as_of_date or _completed_session(now)
        frames = build_frames(symbols, Path(args.data_dir),
                              (eff_as_of - timedelta(days=LOOKBACK_YEARS * 365)).isoformat(),
                              eff_as_of.isoformat())

    fa = _forming_after_min()
    dry_txt = f"Dry90<={params.max_dry90}" if params.max_dry90 is not None else "Dry90 cap off"
    print(f"Mode={mode} Universe={len(symbols)} Preset={params.preset_name} "
          f"risk={params.min_risk_pct:g}-{params.max_risk_pct:g}% {dry_txt} "
          f"wait={params.min_wait_days}-{params.max_wait_days}d hold={params.max_hold_days}d "
          f"forming_after={fa // 60:02d}:{fa % 60:02d} IST"
          + (f" data_dir={args.data_dir} frames={len(frames)}" if frames is not None else ""))

    bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")

    if mode == "explain":
        return run_explain(params, symbols, frames=frames, as_of=as_of_date)
    if mode == "intraday":
        return run_intraday(params, symbols, args.dry_run, bot_token, chat_id,
                            force=args.force, frames=frames, as_of=as_of_date,
                            state_path=state_path)
    return run_postclose(params, symbols, args.dry_run, bot_token, chat_id,
                         frames=frames, as_of=as_of_date, state_path=state_path)


if __name__ == "__main__":
    sys.exit(main())
