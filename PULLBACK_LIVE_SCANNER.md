# Pullback Live Scanner — Analysis & Implementation

**Request:** analyse the attached backtest report (`pullback_backtest_report.pdf`, from
`atikhalde/weekly`) and its live scanner (`.github/workflows/pullback_entry_alert.yml` →
`pullback_entry_alert.py`), then create the live scanner in **this** repo with one small
strategy change — **replace the 26W (25W) breakout anchor with this repo's 5-Phase breakout**.

**Result:** the live scanner now exists in this repo as `pullback_5phase_alert.py`
(workflow `pullback_5phase_alert.yml`, 15:16 + 16:15 IST) brought to weekly parity.
The only strategy change is Stage-1; every Stage-2 pullback/exit rule is weekly V2 verbatim.

> ⚠️ Honest headline first: the PDF's numbers (+5.46%/trade, PF 3.96) were earned on the
> **26W anchor in the weekly universe**. They do **not** transfer automatically to the
> 5-Phase anchor. On this anchor the measured variants are `v2_exact` (73 trades, +2.45%,
> PF 1.99) and `v2_edge` (87 trades, +5.23%, PF 3.12) — see README §4. The new live preset
> `v2_live` (weekly V2 verbatim incl. 52W + breadth pillars, on the 5-Phase anchor) is
> **not yet backtest-measured here**; run the backtest workflow with preset `v2_live`
> (§7) before trusting its alerts.

---

## 1. What the attached PDF actually is

`Post-26W Breakout (2-3 Candle Pullback) - V2 Backtest & Optimization Report`, preset **V2**,
generated 23-Dec-2026. It reuses weekly's **live** `strategy.py` 26W gate as Stage-1
(frozen weekly snapshot, 13-condition momentum gate, 26-week cycle lock), then applies the
2–3 candle pullback Stage-2. Universe scanned: **3,825 symbols → 4,982 breakout cycles →
98 qualifying setups (95 resolved + 3 active)**. Round-trip cost 0.22%, gap-aware fills.

### Portfolio KPIs (p.1)

| Metric | Value |
|---|---:|
| Resolved / Active | 95 / 3 |
| Win rate (break-even win%) | **60.0%** (27.5% → edge +32.5 pts) |
| Net expectancy | **+5.46% (+1.20R)** |
| Profit factor / Payoff | **3.96 / 2.64×** |
| IS (≤2023) vs OOS (≥2024) | +7.69% (PF 5.33) vs **+3.38% (PF 2.77)** |
| Avg win / Avg loss | +12.18% / **−4.61%** (1R = 4.61%, worst −6.67%) |
| Big winners ≥15% / ≥25% | 17.9% / 13.7% (best +49.1%) |
| t-stat / Sharpe | 3.96 / 1.65 |
| Fixed PnL (₹1L/trade) | +₹518,265 |
| Equal-slot 5×₹1L / Risk-sized 1.25%R | ₹1,170,125 (CAGR 15.8%, DD −7.0%) / ₹1,478,745 (CAGR 20.6%, DD −8.4%) |

### The waterfall is the strategy (p.3, §2.0)

| Step | Trades | Win% | Exp% | PF | IS / OOS |
|---|---:|---:|---:|---:|---:|
| S0 V1 baseline (k=2..5, 2ATR SL, 3R TP) | 457 | 36.8% | +2.67% | 1.58 | +4.38 / +1.08 |
| S1 drop +4/+5 → k∈(2,3) | 395 | 37.5% | +2.99% | 1.66 | +5.14 / +1.06 |
| S2 + breadth ≥42% | 391 | 39.9% | +3.63% | 1.84 | +5.58 / +1.64 |
| S3 + true-52W + ATR% [2.3,5.5] | 227 | 42.3% | +4.52% | 1.99 | +6.57 / +2.45 |
| S4 + turn-vol ≥0.85×PB | 122 | 41.0% | +3.61% | 1.77 | +4.62 / +2.53 |
| S5 + TightStruct SL + PB-close + stall | 95 | 41.1% | +2.76% | 1.98 | +3.25 / +2.30 |
| S6a single-lot Chandelier 3.6× | 95 | 41.1% | +5.93% | 3.40 | +8.61 / +3.42 |
| **S6b V2 Precision (35%@1.4R + Chand 3.8×)** | **95** | **60.0%** | **+5.46%** | **3.96** | **+7.69 / +3.38** |

Read: timing (k∈{2,3}), breadth, 52W and the ATR band each add expectancy; turn-volume and
the tight stop *lower* raw expectancy alone but S5 cuts the worst loss (−14% → −6.7%) and
S6's asymmetric exit (bank 35% at +1.4R, runner stop at **−0.50R not breakeven**, then ride
the Chandelier) is what converts the same entries into a 60% win rate.

### Slices worth knowing before porting (pp.5–9)

- **Breadth is doing heavy lifting:** 42–58% → +0.88% (PF 1.31, n=19); **≥58% → +6.61%
  (PF 5.15, n=76)**. The 42% gate is a floor, not the sweet spot.
- **ATR% ceiling matters:** <3.0% → +7.64% (PF 7.80); 3.0–4.2% → +6.42%; **4.2–5.5% → −1.16%**.
  (This repo's `v2_edge` independently found max ATR% 4.5% — consistent.)
- **CLV ≥0.90 is a trap:** CLV 0.60–0.80 buckets earn +6.9…+8.9%; ≥0.90 → −1.01%. The gate
  is a *minimum* (≥0.60), and the best trades close mid-range, not at the high.
- **Candle +3 > +2:** +3 → +7.42% (PF 5.55, n=27) vs +2 → +4.69% (n=68). Adding +4/+5 drags.
- **Depth 1.2–1.8×ATR** is the best bucket (+9.31%, PF 9.57) — a *visible* pullback that holds
  structure beats an ultra-tight flag.
- **Exit reason:** `stop`/`stop_gap`/`pb_low_close` = 38 trades, all losers ≈ −1R; the 57
  `trail_stop` exits are the winners (median hold 29d; >60d holders +28.7%). Time-to-decision
  is fast: 1–5 session holds are −4.24% — losers are cut, winners are ridden.
- **Temporal decay is real:** 2023 +8.39% (n=29) → 2024 +4.61% (28) → **2025 −1.79% (n=4)** →
  2026 +2.57% (17). OOS is positive but roughly half of IS.
- Caveats printed in the PDF itself: entries fill near the 15:20–15:30 close; m-cap is a
  single snapshot; flat 0.22% cost. The 30%@1.5R variant (+5.84%, PF 4.07) marginally beats
  the shipped 35%@1.4R on this sample (§2.2) — not adopted; weekly ships 35%@1.4R.

## 2. How the weekly live scanner works (`pullback_entry_alert.py`, 2,269 lines)

Two slots, Mon–Fri: **15:16 IST intraday** (forming turn, still fillable) and **16:15 IST
postclose** (confirm + track). Stage-1 is *self-discovered*: a silent feeder scans the frozen
weekly snapshot (`build_snapshot`/`replay_week`, 26W cycle lock) and records fresh breakouts
into its own state; Stage-2 then only watches those recent cycles — it never rescans the
universe. Key mechanics worth porting:

1. **`step_open_trade`** — the book walker. Replays each open trade bar-by-bar from entry
   through the last completed session using *that bar's* causal ATR/EMA, emitting
   `tp1_hit` (session-stamped), `chandelier_lock` (first close where the ratcheted
   Chandelier sits above entry) and `closed` events. Gap-aware; same-bar stop+TP1 = stop.
2. **Breadth** — `resolve_market_breadth`: causal % of a m-cap-eligible pure-equity sample
   (200 names, mcap ≥ ₹950cr) with Close > EMA50 on the entry session, cached per session
   in state (15 sessions kept). Postclose, a breadth reject permanently marks the cycle.
3. **Intraday forming** — only from **14:45 IST** (`forming_after_ist`); before that, only
   open-book TP1/SL-touch heads-ups (bulk quotes), book untouched. The live quote bar is
   pace-adjusted for partial-day volume before the turn-volume test.
4. **Plan math** — `TightStruct = max(E−1.75·ATR, PB_Low−0.35·ATR)`, floored at 0.90·ATR,
   rejected if risk > 6.5%; 35% @ +1.40R → runner SL −0.50R; Chandelier `High−3.8·ATR`
   after +2.0R, 120-session cap; `Close<PB_Low` (pre +1.25R) and 12d stall cuts.
5. **Isolation** — reads `state.json`/`weekly_snapshot.csv`/`mcap.csv` read-only, writes
   only `pullback_entry_state.json`; sent-keys make every alert once-per-event.

## 3. What this repo already had — and the gaps

This repo already contained a hybrid port (`pullback_5phase.py` backtest +
`pullback_5phase_alert.py` live alert, `v2_exact` default) with **measured** numbers on the
5-Phase anchor (full NSE archive, 2,057 symbols, breakouts 2021-01-01…2026-12-17):

| Variant on 5-Phase anchor | n | Win% | Exp% | PF | IS / OOS |
|---|---:|---:|---:|---:|---|
| `v2` hybrid (Phase-4a rally by entry) | 32 | 53.1% | +5.45% | 3.03 | +10.49 / +0.40 |
| `v2_exact` (weekly V2, anchor only swapped) | 73 | 46.6% | +2.45% | 1.99 | +5.04 / +0.42 |
| `v2_edge` (sweep winner on this anchor) | 87 | 52.9% | +5.23% | 3.12 | +6.47 / +4.26 |

So the anchor swap alone is worth roughly **half** the PDF expectancy — the 26W+52W weekly
gate is a stronger Stage-1 than a 90+d daily anchor (the swap was measured with the old 90–180d
cap). But the shipped live alert had also
drifted from weekly V2 in ways that have nothing to do with the anchor:

| # | Gap in the old live alert | Fix |
|---|---|---|
| 1 | **No 52W pillar, no breadth pillar** — `v2_exact` dropped both (they were mis-filed as part of the 26W gate; in weekly they are Stage-2 entry filters) | New preset **`v2_live`** restores both; live default |
| 2 | Chandelier risk-free used `ATR[-1]` (today) against the whole-period highest high — hindsight | Causal `step_open_trade` port (per-bar ATR ratchet) |
| 3 | TP1 / risk-free derived from whole-period MFE highs, not session order | Session-stamped events from the walker |
| 4 | Forming alerts could fire any time in session on a half-formed bar | ≥14:45 IST gate (`FORMING_AFTER_IST`), weekly parity; `--force` overrides |
| 5 | No intraday open-book TP1/SL-touch heads-ups | Added (alert-only; postclose confirms) |
| 6 | `min_pb_low` window ignored `peak_offset` (impulse bars) | Uses `ev.idx + peak_offset` |
| 7 | Formatter/workflow still claimed "Rally confirmed by entry" although `v2_exact`/`v2_live` have no rally rule | Conditional text; workflow header corrected |

## 4. The small change: anchor-swap mapping

Stage-1 is the **only** strategy difference. Weekly's Stage-2 concepts map onto the
5-Phase breakout as follows (everything else — timing, SL, exits — is untouched):

| Weekly (26W) concept | 5-Phase equivalent |
|---|---|
| `level_26w` (prior 26 weekly highs before the breakout Monday) | `anchor_high` = deepest high 90+ trading days old that the close clears and that held (no close) for 90d — EVERY 90d+ level breakout fires (Phase 1) |
| Breakout gate (13-condition weekly momentum) | Phase 3: `Close > anchor + VolRatio > 1.5 + Close > EMA50`, with Dry90 ≥ 8 (Phase 2) — `scanner.py` parity via `enumerate_5phase_breakouts` |
| `level_52w` (prior 52 weekly highs); `is_52w = brk_close > 52W or 26W ≥ 0.985×52W` | `level_52w` = max High of prior 252 sessions (daily analogue); `is_52w = brk_close > 52W or anchor ≥ 0.985×52W` |
| Undercut ≤4% vs 26W level | Undercut ≤4% vs `anchor_high` |
| `brk_rvol` (breakout vol / shifted 20d avg) | Phase-3 `VolRatio > 1.5` is already the RVOL gate |
| Breadth % >EMA50 (200-name mcap sample) | Same definition over the scanned Nifty500 frames (no extra API calls; <30 symbols → fail-open) |
| 26W cycle lockout | Natural: next-day Phase-1 fails while the breakout close sits in the last-90 window above any overlapping anchor |

## 5. The live scanner in this repo

| Piece | File |
|---|---|
| Strategy engine (presets incl. `v2_live`, 52W/breadth gates, causal walker) | `pullback_5phase.py` |
| Live scanner (discovery, forming gate, `step_open_trade`, book) | `pullback_5phase_alert.py` |
| Telegram formats (52W/breadth lines, TP1/SL-forming heads-ups) | `telegram_helper.py` |
| Schedule 15:16/16:15 IST, preset input, serialized notify job | `.github/workflows/pullback_5phase_alert.yml` |
| Book state (committed by the workflow) | `pullback_5phase_state.json` |
| Tests (preset parity, pillars, walker, gate, stubbed postclose) | `test_pullback_live_scanner.py` |

- **Intraday (15:16 IST):** discovery over Nifty500 (Dhan primary/yfinance fallback) →
  open-book TP1/SL-touch heads-ups on today's forming bar → from 14:45 IST, ⚡ forming-turn
  alerts for today's +2/+3 entries. Book is never mutated intraday.
- **Postclose (16:15 IST):** confirms entries from the last 3 sessions into the book
  (✅ alerts), then steps **every** open trade bar-by-bar to the last completed session,
  emitting 🎯 TP1 (+1.40R) → runner SL −0.50R, 🔒 Chandelier-lock (stop above entry), and
  🏁/🛑 exits, all session-stamped and deduped through the shared outbox/registry.
- **Breadth:** computed from the discovery frames themselves (date → % Close>EMA50,
  ≥30 symbols/session), cached in state as `breadth_cache`. On a `--symbols` run it fails
  open (recorded as `null`) — same fail-open rule as weekly when its sample is unavailable.
- **Preset:** live default **`v2_live`** (`$PULLBACK_PRESET` / `--preset` / workflow input
  override). `v2_exact` and `v2_edge` remain the measured research variants; the backtest
  default stays `v2_exact` so the published baseline is unchanged.

## 6. Honest expectations

- The PDF edge (60% win, PF 3.96) belongs to the **26W+52W** anchor pair. On the 5-Phase
  anchor, weekly-verbatim rules measured **46.6% / PF 1.99** (`v2_exact`); adding the
  52W+breadth pillars (`v2_live`) should help by the PDF's own attribution (S2+S3 added
  +1.53pts of expectancy) but that is a hypothesis until measured here.
- This repo's sweep (`v2_edge`: turn-vol ≥1.2×, ≤2 impulse bars, PB-vol cap 1.0, no
  PB-close exit, ATR% ≤4.5, undercut ≤3%) is the only configuration on this anchor that was
  positive in both IS and OOS halves. If `v2_live` measures poorly, run live on `v2_edge`.
- Breadth ≥58% carried the PDF (PF 5.15 vs 1.31 below it). Raising the live gate from
  42% → 50–58% is the obvious next experiment — deliberately **not** done here: the request
  was weekly-verbatim with only the anchor swapped.
- Sample sizes are small everywhere (95 PDF trades; 73–87 here). Treat every number as
  hypothesis generation, size accordingly (the book uses ₹1L/trade × risk-% stop).

## 7. Operations

```bash
pip install -r requirements.txt
export TELEGRAM_BOT_TOKEN=… TELEGRAM_CHAT_ID=…           # same secrets as daily_scanner
export DHAN_CLIENT_ID=… DHAN_ACCESS_TOKEN=…              # primary data source

python pullback_5phase_alert.py --mode digest            # book + breadth cache, 0 API calls
python pullback_5phase_alert.py --mode explain --symbols RELIANCE,TCS
python pullback_5phase_alert.py --mode intraday --dry-run --symbols RELIANCE   # needs >=14:45 IST or --force
python pullback_5phase_alert.py --mode postclose --dry-run
PULLBACK_PRESET=v2_edge python pullback_5phase_alert.py --mode postclose --dry-run

# Measure the live preset on the full archive before trusting it:
python pullback_5phase.py --data-dir /tmp/eod2_data/daily --preset v2_live --full-study \
    --csv-out pullback_5phase_trades.csv --pdf-out pullback_5phase_report.pdf
python -m pytest test_pullback_5phase.py test_pullback_live_scanner.py -q
```

GitHub: workflow `pullback_5phase_alert.yml` runs Mon–Fri 15:16 IST (intraday) and
16:15 IST (postclose), or manually via *Run workflow* (`mode`, `preset`, `symbols`,
`dry_run`, `force` inputs). It commits only `pullback_5phase_state.json`; Telegram
delivery goes through the shared serialized notify job (`alert_state.py` outbox), so
pullback alerts can never double-send against the daily/full scanners.

Env knobs: `PULLBACK_PRESET` (default `v2_live`), `FORMING_AFTER_IST` (default `14:45`),
`STRATEGY_CAPITAL` (default `100000`), `MAX_SYMBOLS` (cap the universe locally),
`PULLBACK_5PHASE_STATE` (alternate book path for dry runs).
