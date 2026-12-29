import os
import requests

def send_telegram_message(bot_token, chat_id, message, parse_mode="Markdown"):
    if not bot_token or not chat_id:
        print("Telegram credentials missing, skipping send")
        print(message)
        return False
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {"chat_id": chat_id, "text": message, "parse_mode": parse_mode, "disable_web_page_preview": True}
    try:
        resp = requests.post(url, json=payload, timeout=10)
        print(f"Telegram response: {resp.status_code} {resp.text[:200]}")
        return resp.status_code == 200
    except Exception as e:
        print(f"Telegram send error: {e}")
        return False

def format_breakout_alert(trade, ticker):
    anchor_date = trade['anchor_date'].strftime('%Y-%m-%d') if hasattr(trade['anchor_date'], 'strftime') else str(trade['anchor_date'])
    breakout_date = trade['breakout_date'].strftime('%Y-%m-%d') if hasattr(trade['breakout_date'], 'strftime') else str(trade['breakout_date'])
    rally_high = trade.get('rally_high')
    if rally_high is not None:
        rhd = trade.get('rally_high_date')
        rhd_str = rhd.strftime('%Y-%m-%d') if hasattr(rhd, 'strftime') else str(rhd)
        rally_line = f"Rally High: {rally_high} on {rhd_str}\n"
        tail = "Drop will be tracked next 15d"
    else:
        rally_line = "Rally High: pending (needs 1-7 day continuation >1%)\n"
        tail = "Awaiting rally confirmation (Phase 4a)"
    return (
        f"🚀 *BREAKOUT ALERT* `{ticker}`\n"
        f"Anchor: {trade['anchor_high']} on {anchor_date} ({trade['days_since']}d ago)\n"
        f"Breakout: {trade['breakout_close']} on {breakout_date} Vol {trade['vol_break']}x\n"
        f"{rally_line}"
        f"Dry90: {trade['dry90']} | {tail}"
    )

def format_shakeout_alert(trade, ticker):
    anchor_date = trade['anchor_date'].strftime('%Y-%m-%d') if hasattr(trade['anchor_date'], 'strftime') else str(trade['anchor_date'])
    breakout_date = trade['breakout_date'].strftime('%Y-%m-%d') if hasattr(trade['breakout_date'], 'strftime') else str(trade['breakout_date'])
    rally_date = trade['rally_high_date'].strftime('%Y-%m-%d') if hasattr(trade['rally_high_date'], 'strftime') else str(trade['rally_high_date'])
    shake_date = trade['shake_low_date'].strftime('%Y-%m-%d') if hasattr(trade['shake_low_date'], 'strftime') else str(trade['shake_low_date'])

    anchor_high = trade.get('anchor_high', '')
    breakout_close = trade.get('breakout_close', '')
    vol_break = trade.get('vol_break', '')
    rally_high = trade.get('rally_high', '')
    shake_low = trade.get('shake_low', '')
    shake_low_vol = trade.get('shake_low_vol', '')
    shake_high = trade.get('shake_high', '')
    drop_pct = trade.get('drop_pct', '')
    dry90 = trade.get('dry90', '')

    # Honest level line: the low actually reached the zone (detector-guaranteed)
    try:
        if float(shake_low) < float(anchor_high):
            level_line = f"Level Reached: wick below anchor {anchor_high} (zone {anchor_high} - {breakout_close})"
        else:
            level_line = f"Level Reached: OB/Breakout {breakout_close} (low {shake_low} in zone {anchor_high} - {breakout_close})"
    except (TypeError, ValueError):
        level_line = f"Level Tested: Supply/OB Zone ({anchor_high} - {breakout_close})"

    confirmation = ""
    if all(trade.get(k) is not None for k in ('live_price', 'ema9', 'session_vwap')):
        confirmation = (f"Live price: {trade['live_price']:.2f} | EMA9: {trade['ema9']:.2f} | "
                        f"Session VWAP: {trade['session_vwap']:.2f} | As of: {trade.get('price_as_of', '')}\n")

    return (
        f"⚡ *SHAKEOUT / PULLBACK ALERT* `{ticker}`\n"
        f"📍 *Phase 4b: Low-Vol Pullback REACHED SSL / Supply / OB*\n"
        f"Supply/Anchor: {anchor_high} on {anchor_date}\n"
        f"Breakout: {breakout_close} on {breakout_date} Vol {vol_break}x\n"
        f"Rally High: {rally_high} on {rally_date} (4a window)\n"
        f"Shakeout Low: {shake_low} on {shake_date} Vol {shake_low_vol}x\n"
        f"Off High {shake_high}: -{drop_pct}% (drawdown since breakout)\n"
        f"{level_line}\n"
        f"{confirmation}"
        f"Dry90: {dry90} | Awaiting Phase 5 Reversal Entry (Vol>0.6x)"
    )

def format_reversal_alert(trade, ticker):
    reversal_date = trade['reversal_date'].strftime('%Y-%m-%d') if hasattr(trade['reversal_date'], 'strftime') else str(trade['reversal_date'])
    shake_low_date = trade['shake_low_date'].strftime('%Y-%m-%d') if hasattr(trade['shake_low_date'], 'strftime') else str(trade['shake_low_date'])
    breakout_date = trade['breakout_date'].strftime('%Y-%m-%d') if hasattr(trade['breakout_date'], 'strftime') else str(trade['breakout_date'])
    return (
        f"✅ *REVERSAL ENTRY ALERT* `{ticker}`\n"
        f"Breakout: {breakout_date} @ {trade['breakout_close']}\n"
        f"Rally High: {trade['rally_high']} on {trade['rally_high_date'].strftime('%Y-%m-%d') if hasattr(trade['rally_high_date'], 'strftime') else trade['rally_high_date']}\n"
        f"Shake Low: {trade['shake_low']} on {shake_low_date} Vol {trade['shake_low_vol']}x Drop {trade['drop_pct']}%\n"
        f"ENTRY: {trade['entry']} on {reversal_date} Vol {trade['entry_vol']}x\n"
        f"SL: {round(trade['shake_low']*0.97,2)} | Dry90: {trade['dry90']}"
    )

def format_shake_green_alert(trade, ticker):
    """ADD-ON (2026-09-25): Phase 4b shake low formed on the PREVIOUS bar and
    the very next session printed a GREEN candle (Close > Open).

    This is the softer / earlier trigger: it does NOT require the strict
    Phase 5 conditions (close above the shake bar's high, VolRatio > 0.6 and
    rising), so it can fire on bars the REVERSAL ENTRY alert rejects -- e.g.
    ALEMBICLTD.NS shake low 2026-09-16 -> green candle 2026-09-17.
    """
    def d(v):
        return v.strftime('%Y-%m-%d') if hasattr(v, 'strftime') else str(v)

    breakout_date = d(trade.get('breakout_date'))
    rally_date = d(trade.get('rally_high_date'))
    shake_date = d(trade.get('shake_low_date'))
    green_date = d(trade.get('green_date'))

    anchor_high = trade.get('anchor_high', '')
    breakout_close = trade.get('breakout_close', '')
    rally_high = trade.get('rally_high', '')
    shake_low = trade.get('shake_low', '')
    shake_low_vol = trade.get('shake_low_vol', '')
    shake_high = trade.get('shake_high', '')
    drop_pct = trade.get('drop_pct', '')
    green_open = trade.get('green_open', '')
    green_close = trade.get('green_close', '')
    green_vol = trade.get('green_vol', '')
    dry90 = trade.get('dry90', '')

    try:
        chg = (float(green_close) - float(green_open)) / float(green_open) * 100.0
        body_pct = f" (+{chg:.2f}% intraday O→C)"
    except (TypeError, ValueError, ZeroDivisionError):
        body_pct = ""

    try:
        sl_ref = round(float(shake_low) * 0.97, 2)
    except (TypeError, ValueError):
        sl_ref = '-'

    return (
        f"🟢 *SHAKE-LOW → GREEN NEXT DAY* `{ticker}`\n"
        f"📍 *Shake low made on the previous session, next session closed GREEN*\n"
        f"Breakout: {breakout_close} on {breakout_date} Vol {trade.get('vol_break','')}x\n"
        f"Rally High: {rally_high} on {rally_date}\n"
        f"Shake Low: {shake_low} on {shake_date} Vol {shake_low_vol}x\n"
        f"Off High {shake_high}: -{drop_pct}% (Phase 4b shakeout)\n"
        f"GREEN candle: {green_date} O {green_open} → C {green_close}{body_pct}"
        f" Vol {green_vol}x\n"
        f"Supply/Anchor: {anchor_high} | SL ref: {sl_ref} | Dry90: {dry90}"
    )

def format_watchlist(watchlist, tickers_with_trades):
    if not watchlist:
        return "📋 *Daily Watchlist*: No recent breakouts in last 30 days waiting reversal (verified, then checked 60d - also none)"
    pending = [t for t in watchlist if t.get('reversal_date') is None or (isinstance(t.get('reversal_date'), float) and t.get('reversal_date') != t.get('reversal_date'))]
    lines = [f"📋 *Daily Watchlist* — {len(watchlist)} stocks waiting reversal (last 30d verified, then 60d):\n"]
    for trade in watchlist[:20]:
        ticker = trade.get('ticker', 'UNKNOWN')
        bd = trade['breakout_date'].strftime('%Y-%m-%d') if hasattr(trade['breakout_date'], 'strftime') else str(trade['breakout_date'])
        rally = trade.get('rally_high')
        shake = trade.get('shake_low')
        drop = trade.get('drop_pct')
        is_pending = trade.get('reversal_date') is None or (
            isinstance(trade.get('reversal_date'), float)
            and trade.get('reversal_date') != trade.get('reversal_date'))
        if is_pending:
            status = trade.get('status')
            if status == 'awaiting_reversal' or shake is not None:
                # Valid 4-25% low-volume shakeout already observed; waiting
                # for the bullish reversal bar (reversal window still open).
                lines.append(
                    f"• `{ticker}` B/O {bd} Rally {rally} Shake {shake} ({drop}%) → *awaiting reversal*")
            else:
                # Phase 4a confirmed; shakeout window still open, no valid
                # shakeout yet.  Expired/failed breakouts are excluded
                # upstream (ABDL-type filter).
                lines.append(
                    f"• `{ticker}` B/O {bd} Rally {rally} → *awaiting shakeout*")
        else:
            rd = trade['reversal_date'].strftime('%Y-%m-%d') if hasattr(trade['reversal_date'], 'strftime') else str(trade['reversal_date'])
            lines.append(
                f"• `{ticker}` B/O {bd} Rally {rally} Shake {shake} ({drop}%) → Waiting reversal {rd}")
    if len(watchlist) > 20:
        lines.append(f"... and {len(watchlist)-20} more")
    # tickers_with_trades is a HISTORICAL count (any setup found in the 2Y
    # scan), not the number of live setups -- label it accordingly.
    lines.append(f"\nTickers with any 2Y setup: {tickers_with_trades} | Pending: {len(pending)} | Logic: 1291 trades (ABDL fix)")
    return "\n".join(lines)

def _pb_d(v):
    return v.strftime('%Y-%m-%d') if hasattr(v, 'strftime') else str(v)[:10]


def _pb_pillars(trade):
    """Optional weekly-V2 pillar line (52W + breadth) when the scan recorded it."""
    parts = []
    if trade.get('level_52w'):
        parts.append(f"52W {trade.get('level_52w')} (is_52w={trade.get('is_52w')})")
    if trade.get('market_breadth_pct') is not None:
        parts.append(f"Breadth {float(trade.get('market_breadth_pct')):.1f}% >EMA50")
    rally = (f"Rally confirmed by entry" if trade.get('rally_confirmed') == 'yes'
             else "No Phase-4a rally rule (weekly V2)")
    parts.append(rally)
    return " | ".join(parts)


def format_pullback_forming(trade, ticker):
    """Intraday forming turn (pre-close, while entry still fillable)."""
    brk = _pb_d(trade.get('breakout_session'))
    ent = _pb_d(trade.get('entry_session'))
    tp1 = trade.get('tp1_price')
    tp1_s = f"{float(tp1):.2f}" if tp1 is not None else "-"
    return (
        f"⚡ *PULLBACK TURN FORMING* `{ticker}`\n"
        f"📍 *5-Phase breakout +2/+3 turn forming (pre-close, fillable before 15:30)*\n"
        f"Breakout: {brk} @ {trade.get('brk_close')} (Anchor {trade.get('anchor_high')} on {trade.get('anchor_date')}, {trade.get('days_since')}d, Dry90 {trade.get('dry90')})\n"
        f"Turn: {ent} (candle +{trade.get('candle_num')}) @ {trade.get('entry')} | CLV {trade.get('turn_clv')} | PB_Vol {trade.get('pb_vol_ratio')}x | Turn_Vol {trade.get('turn_vol_ratio')}x\n"
        f"Plan: SL {trade.get('stop')} (-{trade.get('risk_pct')}%) | 35% @ {tp1_s} (+1.40R) | 65% Chandelier High-3.8xATR\n"
        f"{_pb_pillars(trade)} | ATR% {trade.get('atr_pct')}% | Confirm at close"
    )


def format_pullback_confirm(trade, ticker):
    """Postclose confirmed entry recorded in the book."""
    ent = _pb_d(trade.get('entry_session'))
    tp1 = trade.get('tp1_price')
    tp1_s = f"{float(tp1):.2f}" if tp1 is not None else "-"
    return (
        f"✅ *PULLBACK ENTRY CONFIRMED* `{ticker}`\n"
        f"📍 *5-Phase breakout +2/+3 turn confirmed at close*\n"
        f"Breakout: {_pb_d(trade.get('breakout_session'))} @ {trade.get('brk_close')} (Anchor {trade.get('anchor_high')}, Dry90 {trade.get('dry90')})\n"
        f"Entry: {ent} (candle +{trade.get('candle_num')}) @ {trade.get('entry')} | CLV {trade.get('turn_clv')}\n"
        f"Plan: SL {trade.get('stop')} (-{trade.get('risk_pct')}%) | 35% @ {tp1_s} (+1.40R) | 65% Chandelier High-3.8xATR\n"
        f"{_pb_pillars(trade)}\n"
        f"Qty (Rs1L): {trade.get('qty')} | Risk Rs {trade.get('risk_rs', '-')}"
    )


def format_pullback_exit(trade, ticker):
    """Runner management / exit alert."""
    reason = str(trade.get('exit_reason', ''))
    if reason == 'tp1':
        return (
            f"🎯 *PULLBACK TRANCHE 1 BANKED* `{ticker}`\n"
            f"Entry {trade.get('entry')} on {trade.get('entry_session')} | TP1 {trade.get('tp1_price')} (+1.40R)\n"
            f"35% banked | 65% runner SL moved to {trade.get('cur_stop')} (-0.50R)"
        )
    if reason == 'risk_free':
        return (
            f"🔒 *PULLBACK RUNNER RISK-FREE* `{ticker}`\n"
            f"Entry {trade.get('entry')} | Chandelier SL ratcheted to {trade.get('cur_stop')} (above entry)"
        )
    if reason == 'tp1_live':
        # Intraday heads-up only (weekly parity): the book is unchanged until
        # the postclose pass confirms TP1 on the completed bar.
        return (
            f"🎯 *PULLBACK TP1 FORMING* `{ticker}`\n"
            f"Entry {trade.get('entry')} on {trade.get('entry_session')} | TP1 {trade.get('tp1_price')} (+1.40R) touched today\n"
            f"35% bankable if the close holds | 65% runner SL -> {trade.get('cur_stop')} (-0.50R) at postclose confirm"
        )
    if reason == 'sl_live':
        return (
            f"🛑 *PULLBACK SL FORMING* `{ticker}`\n"
            f"Entry {trade.get('entry')} on {trade.get('entry_session')} | today's low touched SL {trade.get('cur_stop')}\n"
            f"Exit is confirmed at postclose on the completed bar unless price reclaims the SL"
        )
    net = trade.get('net_pct')
    net_s = f"{float(net):+.2f}%" if net is not None else "-"
    r = trade.get('r_multiple')
    r_s = f"{float(r):+.2f}R" if r is not None else "-"
    emoji = "🏁" if (net is not None and float(net) > 0) else "🛑"
    label = "WINNER CLOSED" if (net is not None and float(net) > 0) else "SMALL-LOSS EXIT"
    return (
        f"{emoji} *PULLBACK {label}* `{ticker}`\n"
        f"Entry {trade.get('entry')} on {trade.get('entry_session')} | Exit {trade.get('exit_price')} on {trade.get('exit_session')} ({reason})\n"
        f"Net {net_s} ({r_s}) in {trade.get('sessions_held')} sessions"
    )


def format_recent_reversals_fired(recent_list):
    if not recent_list:
        return "📈 *Recent Reversals Fired (last 30d)*: None — no reversals fired in last 30 days"
    lines = [f"📈 *Recent Reversals Fired (last 30d)* — {len(recent_list)} stocks where reversal already fired (from cache/live):\n"]
    for trade in recent_list[:20]:
        ticker = trade.get('ticker', 'UNKNOWN')
        bd = trade['breakout_date'].strftime('%Y-%m-%d') if hasattr(trade['breakout_date'], 'strftime') else str(trade['breakout_date'])
        rd = trade['reversal_date'].strftime('%Y-%m-%d') if hasattr(trade['reversal_date'], 'strftime') else str(trade['reversal_date'])
        entry = trade.get('entry','')
        drop_pct = trade.get('drop_pct','')
        lines.append(f"• `{ticker}` B/O {bd} → Reversal {rd} Entry {entry} Drop {drop_pct}%")
    if len(recent_list) > 20:
        lines.append(f"... and {len(recent_list)-20} more")
    lines.append(f"\nThese already fired — not in waiting watchlist, shown for verification as you requested")
    return "\n".join(lines)


def _tp_d(v):
    return v.strftime('%Y-%m-%d') if hasattr(v, 'strftime') else str(v)[:10]


def _tp_setup_lines(trade):
    return (
        f"Breakout: {_tp_d(trade.get('breakout_date'))} @ {trade.get('breakout_close')} "
        f"(Anchor {trade.get('anchor_high')} on {trade.get('anchor_date')}, "
        f"{trade.get('days_since')}d ago, Dry90 {trade.get('dry90')})\n"
        f"Touch: {_tp_d(trade.get('touch_date'))} ({trade.get('touch_ema')}) | "
        f"Entry: {_tp_d(trade.get('entry_date'))} @ {trade.get('entry_price')} (wait {trade.get('wait_days')}d)\n"
        f"Plan: SL {trade.get('sl_price')} (-{trade.get('risk_pct')}%) | Static SL, no trail | "
        f"Hold 10 sessions (time exit)"
    )


def format_touchpdc_forming(trade, ticker):
    """Intraday forming PDC entry (pre-close; fills at close if it holds)."""
    return (
        f"⚡ *TOUCH+PDC ENTRY FORMING* `{ticker}`\n"
        f"📍 *5-Phase breakout → EMA touch → PDC forming (fills at today's close if conditions hold)*\n"
        f"{_tp_setup_lines(trade)}\n"
        f"Status: FORMING — unconfirmed until the closing bar completes"
    )


def format_touchpdc_confirm(trade, ticker):
    """Postclose confirmed PDC entry recorded in the live book."""
    return (
        f"✅ *TOUCH+PDC ENTRY CONFIRMED* `{ticker}`\n"
        f"📍 *5-Phase breakout → EMA touch → PDC confirmed at close (edge preset)*\n"
        f"{_tp_setup_lines(trade)}"
    )


def format_touchpdc_exit(trade, ticker):
    """Live book exit (SL / time) or intraday SL-touch heads-up."""
    reason = str(trade.get('exit_reason', ''))
    if reason == 'sl_live':
        return (
            f"🛑 *TOUCH+PDC SL FORMING* `{ticker}`\n"
            f"Entry {trade.get('entry_price')} on {_tp_d(trade.get('entry_date'))} | "
            f"today's low touched SL {trade.get('sl_price')}\n"
            f"Exit is confirmed at postclose on the completed bar unless price reclaims the SL"
        )
    net = trade.get('net_pct')
    net_s = f"{float(net):+.2f}%" if net is not None else "-"
    r = trade.get('r_multiple')
    r_s = f"{float(r):+.2f}R" if r is not None else "-"
    emoji = "🏁" if (net is not None and float(net) > 0) else "🛑"
    label = {"SL_HIT": "SL EXIT", "TIME_EXIT": "TIME EXIT (10d)",
             "EMA_BREAK_EXIT": "EMA-BREAK EXIT"}.get(reason, reason or "EXIT")
    return (
        f"{emoji} *TOUCH+PDC {label}* `{ticker}`\n"
        f"Entry {trade.get('entry_price')} on {_tp_d(trade.get('entry_date'))} | "
        f"Exit {trade.get('exit_price')} on {_tp_d(trade.get('exit_date'))} ({reason})\n"
        f"Net {net_s} ({r_s}) in {trade.get('hold_days')} sessions"
    )
