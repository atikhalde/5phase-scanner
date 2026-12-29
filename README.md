# 5-Phase Pattern Scanner — Same Logic as 1291-Trades Backtest

**Logic (5-phase, `scanner.py`; the historical 1291-trade study ran the OLD 90–180d anchor window — since 2026-12-28 the Phase-1 anchor age is 90+ trading days with NO upper cap):**

- **Phase1 Anchor:** Deepest high 90+ trading days old that the breakout CLOSE clears and that held (no CLOSE reached it) for the last 90 days — EVERY breakout over a 90d+ level fires: 90–180d shelf highs AND deeper multi-year highs; anchored at the deepest level cleared
- **Phase2 Dry:** Dry90 >=8 (VolRatio<0.5 count in last 90)
- **Phase3 Breakout:** Close > Anchor + VolRatio>1.5 + Close>EMA50
- **Phase4a Rally Continuation:** Max high in breakout+1 to +7 days must be > breakout High *1.01 (proves survival, filters ABDL failed breakout)
- **Phase4b Shakeout:** Low vol <1.0 in rally+1 to rally+15, drop 4-25% from shake_high (max high breakout to low)
- **Phase5 Reversal:** Bullish close>prev high and >shake low high + VolRatio>0.6 and increasing

This fixes:
- ABDL 06/07/2026 → 0 trades (failed breakout, no rally)
- CNL 09/07 rally 13/07 996 → shake 22/07 Vol 0.08 + 23/07 Vol 0.07 → reversal 24/07 Vol 9.21
- AEGISVOPAK 07/07 rally 13/07 shake 14-16/07, 17/07 Doji/MorningStar → entry 20/07 (not 21/07)
- CYIENTDLM 03/07 rally till 10/07 vol dropping till 15/07 → reversal 16/07
- PANAMAPET 22/05 rally till 29/05 no-vol, fall 29/05+01/06 no-vol → reversal 03/06

## Workflows

### 1. Daily Scanner (`daily_scanner.yml`)
- **Schedule:** Every 15 min during NSE market hours 9:30-15:30 IST (04:00-10:00 UTC Mon-Fri) + EOD 15:45 IST (10:15 UTC). A duplicate trigger inside the same 15-minute slot is skipped; use manual dispatch with `force=true` to override. Delayed scheduled runs arriving outside 09:00-16:00 IST are skipped instead of sending stale alerts. Independently, the scanner suppresses all reports and actionable alerts unless at least one fresh symbol has a bar dated today in IST, preventing yesterday's close from being replayed on weekday market holidays.
- **Universe:** Nifty500 (as per your selection) — change in `daily_scanner.py` to full EQ 2075 if needed
- **Alerts:**
  - Watchlist: breakout waiting shakeout / reversal
  - Breakout Today: Phase3 breakout today
  - Shakeout / Pullback Today: Phase4b low-volume pullback whose low actually reaches the SSL/Supply/OB zone (anchor high → breakout close) today — a mere fall off the high does NOT alert
  - Reversal Entry Today: Phase5 entry today
  - Shake-Low → Green Next Day: Phase4b shake low made on the previous session + GREEN candle (Close > Open) on the latest bar — see "Add-on alert" below
- **Telegram:** Requires GitHub Secrets `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`

**Setup Secrets:**
1. Create bot via @BotFather, get token
2. Get chat ID: send message to bot, then `https://api.telegram.org/bot<TOKEN>/getUpdates`
3. In GitHub repo → Settings → Secrets and variables → Actions → New repository secret → add `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`

### 2. Full NSE EQ Scanner (`full_scanner.py`) — NEW
> ⚙️ **Activate the workflow:** the CI file is provided at `workflow_templates/full_scanner.yml`. Copy it to `.github/workflows/full_scanner.yml` and commit (this must be done by a user/token with the GitHub `workflows` permission — the automated agent cannot create workflow files). Once committed it runs on the schedule below. You can also just run `python full_scanner.py` anytime.

- **Schedule:** Once per trading day at 17:00 IST (11:30 UTC Mon-Fri), after the daily EOD scan has finished, + manual dispatch. Only one successful full scan per IST date is allowed; further 15-minute dispatches are skipped (use `force=true` to override). This stops queued runs from being dropped and stops duplicate EOD alerts.
- **Universe:** FULL NSE cash equity (~2000 symbols, `SERIES == EQ` from NSE `EQUITY_L.csv`) — NOT just Nifty500
- **Why:** `daily_scanner.py` only scans Nifty500, so stocks outside that index (e.g. **TVSSRICHAK** / TVS Srichakra) are never fetched and can never fire an alert — even though the full-universe backtest produced trades for them. This scanner covers them.
- **Logic:** *Identical* 5-phase engine as the daily scanner. `full_scanner.py` reuses `scanner.py`, the data-fetch/freshness helpers from `daily_scanner.py`, and the formatters from `telegram_helper.py` — nothing in the existing files is modified.
- **Alerts:** five — Watchlist (breakout waiting shakeout/reversal), Breakout Today (Phase3), Shakeout / Pullback Today (Phase4b), Reversal Entry Today (Phase5), Shake-Low → Green Next Day
- **Artifacts:** `full_*` prefixed CSVs so they never collide with the Nifty500 scanner's output
- **Same secrets** as the daily scanner (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `DHAN_CLIENT_ID`, `DHAN_ACCESS_TOKEN`)
- **Run time:** a ~2000-symbol scan takes far longer than the 15-min Nifty500 cadence, hence EOD-only (workflow timeout 350 min)

Local test (cap symbols for speed):
```bash
export MAX_SYMBOLS=50
python full_scanner.py
```

### 3. Past Backtest ( `backtest_5y.yml` )
- **Runs:** Last 5 years on Nifty500 (500 tickers), 5-phase `scanner.py` logic (history loaded back to `ANCHOR_HISTORY_FLOOR` 2019-06-01 for the uncapped anchor; if the live Yahoo download fails the run FAILS by default — the old-rule `sample_1291_trades.csv` fallback is opt-in via `ALLOW_STALE_SAMPLE=1`)
- **Output:** `backtest_5y_nifty500.csv` (sorted latest breakout first, symbol first) + `backtest_5y_report.pdf` with:
  - Summary stats, yearly breakdown, trades/month
  - Top 20 latest trades table
  - 4 example charts (CNL, AEGISVOPAK, CYIENTDLM, PANAMAPET)
  - Forward performance: TP1/TP2 hit rate, max gain 130d

**Expected counts:**
- Full NSE 2075 EQ with this logic = 1291 trades / 5Y = 21.5/month → with rally>breakout filter = 3.45/month high-quality
- Nifty500 with same logic = ~311 trades /5Y = 5.1/month → with rally filter ~150-200 trades

### 4. Pullback 2-3 Candle (5-Phase Hybrid) — Backtest + Live Alert (NEW)
> Hybrid of this repo's 5-phase breakout + `atikhalde/weekly`'s 2–3 candle pullback turn (V2). Stage-1 is **unchanged** 5-phase Phase1–3; Stage-2 replaces Phase4b/5 shakeout-reversal with the fast +2/+3 turn entry.

**Default preset is `v2_exact`** — the weekly repo's V2 pullback rules verbatim (no Phase-4a rally rule) with only the breakout condition swapped for the 5-phase anchor: **73 trades, 46.6% win, +2.45% expectancy, PF 1.99**. The tables further down keep documenting the earlier `v2` hybrid (32 trades, +5.45%) for comparison; `v2_edge` (87 trades, +5.23%, PF 3.12) is the optimized variant.

- **Stage-1 (anchor, `scanner.py` parity):** Phase1 anchor = every 90d+ level breakout (deepest 90d+ high cleared by close, unbroken by CLOSE 90d) + Dry90≥8 + Phase3 `Close>Anchor + Vol>1.5x + Close>EMA50`. The `v2` hybrid additionally requires a Phase4a rally (`high > breakout_high×1.01`) **by the entry bar**; the default `v2_exact` does not (`v2_norally` is the disclosed look-ahead 7-day-window research variant).
- **Stage-2 (pullback, ported from weekly V2):** 1–2 dry pullback candles, then green **turn** on candle +2/+3: `Close>Open`, `CLV≥0.60`, depth `≤1.8×ATR`, hold breakout low, undercut `≤4%` vs anchor, `PB_Vol≤0.85×Brk_Vol`, `Turn_Vol≥0.85×PB_Vol`, `ATR% 2.3–5.5%`. The research presets (`v2_exact`/`v2`/`v2_edge`) have no 52W/breadth filters (kept 5-phase Dry90/EMA50/VolRatio instead); the **live presets** restore weekly's two anchor-agnostic pillars — true-52W proximity and entry-session breadth `≥42%`. **`v2_opt` (the current backtest-workflow and live default, 2026-12-28)** = the union-anchor deep-dive fix: the 840-trade waterfall showed the OOS edge collapsing at the TightStruct stop and scale-out ladder, so `v2_opt` trades with `SL = Entry − 2.5×ATR` (best-OOS stop), single lot (no scale-out), Chandelier `4.2×ATR`, no rally gate, no Close<PB/stall exits, plus the 52W/breadth pillars. Every component is a measured row from the study sweeps (see the PR #27-era analysis in the repo history); the full-stack measurement runs on the backtest workflow (preset `v2_opt`). `v2_live` (weekly V2 verbatim + pillars) remains selectable. Full analysis: **`PULLBACK_LIVE_SCANNER.md`**.
- **Exits (V2 asymmetric, gap-aware, 0.22% cost):** `TightStruct` stop `max(E−1.75×ATR, PB_Low−0.35×ATR)` ≤6.5% risk → **35% @ +1.40R** (runner to −0.50R) → **65% Chandelier `High−3.8×ATR`** after +2.0R (120d cap) + `Close<PB_Low` / 12d stall exits. (This stack describes the `v2_exact`/`v2`/`v2_edge` research presets; the **`v2_opt` default swaps it for the rescue exits in the bullet above**.)
- **Backtest:** `python pullback_5phase.py --data-dir /tmp/eod2_data/daily --compare-matrix --csv-out pullback_5phase_trades.csv --pdf-out pullback_5phase_report.pdf   # --preset defaults to v2_exact; the workflow defaults to v2_opt` (workflow: `pullback_5phase_backtest.yml`, manual; presets selectable).
- **Live alert:** `python pullback_5phase_alert.py --mode intraday|postclose|explain|digest` (workflow: `pullback_5phase_alert.yml`, **15:16 IST forming (≥14:45 IST window)** + **16:15 IST confirm/tracking**). Defaults to preset **`v2_opt`** (`--preset` / `$PULLBACK_PRESET` overrides; use `v2_live`/`v2_exact`/`v2_edge` for the research variants). Causal bar-by-bar book stepping (`step_open_trade`, weekly parity), breadth computed from the discovery frames, shared Telegram dedup via `alert_state.py`. Book in `pullback_5phase_state.json`.
- **Tests:** `python -m pytest test_pullback_5phase.py test_pullback_live_scanner.py -q`

**Measured baseline** — full NSE archive (`eod2_data`, 2,057 symbols with ≥200 bars), breakouts from 2021-01-01 to 2026-12-17, **`--preset v2` (hybrid, no longer the default)**, `--full-study`:

| Metric | V2 Hybrid |
|---|---:|
| Resolved setups | 32 (from 4,572 breakout cycles → **0.7%**) |
| Win rate / Break-even win% | **53.1%** / 27.2% (edge +25.9 pts) |
| Net expectancy | **+5.45% (+1.00R)** |
| Profit factor / Payoff | 3.03 / 2.67× |
| Avg win / Avg loss | +15.31% / −5.73% |
| 1R (avg risk) / worst trade | 5.27% / −6.61% |
| IS ≤2023 / OOS ≥2024 | +10.49% / **+0.40%** |
| Fixed PnL (Rs 1L/trade) | Rs +174,284 (avg +5,446) |
| Equal-slot 5×1L | Rs 674,284 (CAGR +5.5%, DD −6.3%) |
| Risk-sized 1.25%R | Rs 722,979 (CAGR +6.9%, DD −9.9%) |

Waterfall from the same 4,572 cycles (each step adds one filter):

| Step | n | Win% | Exp% | PF | IS / OOS |
|---|---:|---:|---:|---:|---|
| S0†. V1 baseline (k=2..4, 2ATR SL, 3R) | 402 | 37.1% | +3.13% | 1.55 | +4.72 / +1.31 |
| S1†. k=(2,3) only | 359 | 38.4% | +3.83% | 1.72 | +5.72 / +1.77 |
| S2†. + CLV≥0.60 + ATR% band | 171 | 40.4% | +4.33% | 1.91 | +6.34 / +2.29 |
| S3†. + turn-volume expansion | 86 | 38.4% | +3.63% | 1.73 | +5.38 / +1.95 |
| **S4. + rally confirmed BY entry** | 59 | 42.4% | +4.69% | 1.98 | +7.33 / +1.56 |
| S5. + TightStruct/close/stall SL | 32 | 34.4% | +1.68% | 1.47 | +3.75 / -0.39 |
| S6a. single-lot Chandelier 3.6× | 32 | 31.2% | +6.55% | 2.93 | +13.99 / -0.89 |
| **S6b. V2 Precision** | 32 | 53.1% | +5.45% | 3.03 | +10.49 / +0.40 |

† = Phase-4a rally allowed the full 7-session window (look-ahead, attribution only). From S4 on the
rally must confirm by the entry bar, so every number is live-honest. Note S3 and S5 each lower raw
expectancy on their own — they earn their place only in combination (S5 cuts the worst single loss from
−16.1% to −6.6% and the average loss from −8.3% to −5.5%), which is exactly why the report shows
every step instead of just the winner.

Read this honestly: the edge is real in-sample and nearly flat out-of-sample (+0.40%), on 32 trades
over six years. The sweeps in the PDF show the filters are individually justified, but 32 samples
cannot prove a 12-filter recipe — treat the report as hypothesis generation, not validation.
`v2_norally` (61 trades, +3.53%) and the V1 base (137 trades, +2.60%) bracket the estimate.

### Buffered breakout-low variant (`--preset v2_buffered`) — ported, measured, **not** recommended

The weekly repo merged an optional `v2_buffered` preset (PR #40) that drops the breakout-bar-low floor by
0.15×ATR14, so a pullback may undercut the breakout candle by a little noise. That knob is ported here
(`breakout_low_buffer_atr`, plus `--breakout-low-buffer-atr` / `--no-hold-breakout-low`), the default
stays strict `v2`, and report section **3.18** measures it on this anchor:

| Breakout-low floor | n | Win% | Exp% | PF |
|---|---:|---:|---:|---:|
| **breakout low (strict, V2)** | **32** | **53.1%** | **+5.45%** | **3.03** |
| − 0.10 ATR | 34 | 50.0% | +4.75% | 2.64 |
| − 0.15 ATR (`v2_buffered`) | 34 | 50.0% | +4.75% | 2.64 |
| − 0.25 ATR | 37 | 48.6% | +4.43% | 2.48 |
| − 0.40 ATR | 39 | 48.7% | +4.13% | 2.40 |
| no floor at all | 40 | 47.5% | +3.88% | 2.29 |

Every trade the buffer admits is a loser (+3 trades at 0.15 ATR: ABCAPITAL −6.26%, MAHEPC −6.40%,
SOFTTECH −8.62%; it also widens the worst loss from −6.61% to −8.62% on the wider sample). The 26W
anchor tolerates an undercut because the level sits far below price; a Phase-3 breakout bar does not —
its low is already the tight-structure reference the stop is built on, so a low beneath it is a failed
structure, not noise. Keep the strict floor.

### Where the edge is (`--preset v2_edge`) — 2021-2026 rule sweep

Method: 140+ variants evaluated on the cached 2,104-symbol / 4,572-cycle sample (~1.5 s per full
variant pass), one rule moved at a time, then combinations. A change was kept **only if it improved
the in-sample (≤2023) and the out-of-sample (≥2024) halves independently** — that is the only
protection available against fitting 87 trades.

What actually carries the edge (single-rule effects off the `v2_exact` base of 73 trades / +2.45% / PF 1.99):

| Change | n | Exp% | PF | IS | OOS |
|---|---:|---:|---:|---:|---:|
| turn volume ≥ 1.2× pullback vol (was 0.85×) | 48 | +4.84% | 3.02 | +9.55 | +1.48 |
| turn volume ≥ 1.5× | 34 | +6.58% | 3.72 | +13.90 | +2.05 |
| PB-volume cap 1.0 (was 0.85) | 76 | +3.26% | 2.37 | +4.91 | +1.99 |
| drop the close-below-PB-low exit | 73 | +3.00% | 2.27 | +5.70 | +0.89 |
| ATR% ceiling 4.5 (was 5.5) | 66 | +2.99% | 2.26 | +5.76 | +0.82 |
| allow ≤2 green impulse bars (was 0) | 149 | +2.30% | 1.89 | +4.18 | +0.96 |

Dead weight — changing these makes **no difference at all**, so they are not filters, they are
decoration: `stall_bars` (0/8/12/20 identical), `require_reclaim_prev_close`, `trail_activate_r`
(1.5 = 2.0), `min_stop_atr_mult` (0.7–1.1), the PB-volume cap anywhere in 0.60–0.85, and the whole
breakout anchor (`Dry90` 6–12 and `Vol` 1.2–2.5 all land at +4.8% to +5.6%, i.e. the 5-phase gate is
robust rather than tuned).

Clear rejects: `entry_mode=dip` (453 trades, −0.69%), CLV > 0.7 (−0.48%), ATR% band widened to
0–100% (+1.58%), fixed-RR targets instead of the Chandelier (2–3.5R all ≈ 0.3–0.8%), time stop 60d
(+2.85% IS but +0.03% OOS), single-lot no scale-out (+3.19% IS, +0.23% OOS).

`v2_edge` is the combination of the six survivors, and it is the first configuration in this repo
that is positive in **every** calendar year:

| | n | Win% | Exp% | PF | IS | OOS | t |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v2_exact` (weekly V2 verbatim) | 73 | 46.6% | +2.45% | 1.99 | +5.04 | +0.42 | 1.37 |
| **`v2_edge`** | **87** | **52.9%** | **+5.23%** | **3.12** | **+6.47** | **+4.26** | **2.64** |
| `v2` (hybrid, rally-by-entry) | 32 | 53.1% | +5.45% | 3.03 | +10.49 | +0.40 | 1.50 |

Year by year (net% per trade): 2021 +6.53 (9), 2022 +1.81 (5), 2023 +7.42 (24), 2024 +4.32 (21),
2025 +3.84 (13), 2026 +4.54 (15). Portfolio on Rs 500,000 with 5 slots: equal-slot Rs 954,729
(CAGR +12.1%, DD −4.3%), risk-sized 1.25%R Rs 1,381,026 (CAGR +19.6%, DD −7.7%).

Honest caveats, in order of importance:
1. The configuration was chosen from ~140 variants on this data. Bootstrap 95% CI on the mean is
   **+1.6% to +9.3%** with P(mean ≤ 0) = 0.2% — the sign is safe, the magnitude is not. Expect
   half of the +5.23% to survive contact with new data.
2. Allowing impulse bars widens the tail: worst trade −8.51% vs −6.61% on the strict version.
3. t = 2.64 on 87 trades is suggestive, not proof. It is the same evidence class as the hybrid's
   t = 1.50, just with a much better out-of-sample half.

### Report contents (`pullback_5phase_pdf.py`, `--full-study`)
1. KPI dashboard + compounded equity/underwater chart (equal-slot and risk-sized)
2. V1→V2 waterfall, entry×stop×conviction ablation, TP/runner sweep, SL sweep, breakeven-choke sweep
3. Entry-filter threshold sweeps (CLV, depth, PB vol, turn vol, RVOL, ATR% band, anchor undercut,
   breakout-low floor) + feature slices
4. Temporal stability (year, IS/OOS, exit reason, hold bucket), forward horizons, MFE/MAE quantiles
5. Live setups at cutoff, top winners/losers, return distribution, per-symbol summary
6. Complete trade register (execution + entry-quality parts) and point-in-time methodology/caveats

### 5. 5-Phase Breakout + EMA9/EMA15 Touch + PDC Backtest (`backtest_5phase_touch_pdc.yml`)

> Port of `atikhalde/flag-and-pole`'s **Gap-Up EMA9/15 Touch + PDC** backtest
> (`scripts/backtest_gap_touch_pdc.py`, workflow `backtest_gap_touch_pdc.yml`)
> with exactly one change: **the gap-up signal day is replaced by this repo's
> 5-phase Phase1–3 breakout.** Everything downstream of the signal day is
> identical to that engine.

| flag-and-pole gap engine | this engine |
|---|---|
| Rule 2: gap-up open in [5%, 7%], Mon/Wed only | **Phase1** anchor: every 90d+ level breakout — deepest 90d+ high cleared by close & unbroken by CLOSE 90d |
| Rule 3: same-day close ≥ +5% | **Phase2** Dry90 (previous bar) ≥ 8 · **Phase3** Close > Anchor + VolRatio > 1.5 + Close > EMA50 |
| signal close > ₹100 | signal close > ₹100 (kept) |

Unchanged downstream rules:

- **Rule 4 Touch:** within `max_wait_days` (**default 10 bars**; `--max-wait-days 4`
  restores the legacy gap_touch_pdc window) of the breakout, the first candle whose
  Low pierces **both** EMA9 and EMA15.
- **Rule 5 PDC entry:** the *next* candle must close **above EMA9 and above the touch
  candle's close** (PDC); entry at that close. No retry on a later touch inside the
  same window if the touch+1 candle fails (flag-and-pole parity); a touch on the last
  window day has no room for its PDC candle and is discarded.
- **SL:** min Low from breakout+1…entry, −0.02% buffer, floored to the 0.05 tick.
  **Risk band** 5–12% and **hold cap 5d** are the touch_pdc script's effective
  `opt_*` fallbacks — pass `--min-risk-pct 3 --max-risk-pct 25 --max-hold-days 15`
  for the production `gap_backtester.py` values. Entry band ₹100–2000.
- **Trail:** SL static while closes hold EMA9; first close below EMA9 re-anchors the
  SL below that candle's low (monotonic); SL checked before the trail move on the
  same candle; gap-through stops fill at the open. Summary reports gross + net of
  the 0.25% NSE round-trip cost, 10%-allocation and 1%-risk-parity equity curves,
  **forward returns at 3d/5d/10d/15d after entry** and capped hold-cap replays at
  3/5/10/15/30/50/60d.
- **Optional causal Phase-4a gate** (`--require-rally-by-entry`): rally high over
  breakout+1…entry must exceed breakout-high × 1.01 *by the entry bar* — no
  look-ahead to the scanner's full 7-day confirmation window. Off by default
  (the pure signal swap); the CSV always carries `rally_by_entry` for slicing.
- The Mon/Wed weekday gate and the market-cap filter do **not** carry over (they
  were gap-day phenomena; `--allowed-breakout-dows Mon,Wed` re-imposes the former).

Outputs: trades CSV + `<stem>.meta.json` (params/summary/funnel/hold-cap sweep/
parameter sweep), horizon markdown (wait × 3d/5d/10d/15d), and a **full PDF
optimization report**: KPI summary → signal funnel (where breakouts die) →
3/5/10/15d forward returns (wait/rally splits) → hold-cap optimization with
IS/OOS → factor slices (wait, rally, touch type, entry volume, risk %,
breakout volume, Dry90, anchor extension, entry price, breakout-day gain) →
**parameter sweep with true re-runs** (headline 10-bar vs legacy wait=4,
rally gate, single-EMA touch; `--no-sweep` disables) → equity/drawdown →
trade register → winners/losers gallery. Data modes mirror this repo's other
backtests:
`--data-dir` (eod2 CSVs, used by the workflow; history loads from
`scanner.ANCHOR_HISTORY_FLOOR` = 2019-06-01 so the uncapped Phase-1 anchor
sees the same depth as every other backtest),
`--symbols` (Dhan/yfinance dual API), or a full-universe yfinance batch
(`--years`, `--universe fulleq|nifty500`).
**Universe (default `fulleq`): the same full NSE EQ universe as the live
scanner** (`full_scanner.load_full_eq_symbols`) — with `--data-dir` and no
`--symbols`, only CSVs in that universe are scanned (meta records the
universe kind/size/matched files); `--symbols` overrides the filter and
`--universe nifty500` opts back to the Nifty500 list. Note headline results
therefore differ slightly from the optimization studies run over the full
eod2 file set.

```bash
python backtest_5phase_touch_pdc.py --data-dir /tmp/eod2_data/daily --years 5
python backtest_5phase_touch_pdc.py --data-dir ./daily --require-rally-by-entry --max-hold-days 15
python backtest_5phase_touch_pdc.py --symbols RELIANCE,TCS --years 5
python -m pytest test_5phase_touch_pdc.py -q
```

#### Parameter presets: `default` vs `edge` (optimization study)

`--preset` selects a named rule set (any explicit flag overrides the preset;
**both the CLI flag and the workflow input default to `edge`** — pass
`--preset default` for the flag-and-pole parity rules):

| Knob | `default` (touch_pdc parity) | `edge` (study winner, default) |
| :--- | :--- | :--- |
| EMA touch | **both** EMA9 + EMA15 pierced | **either** EMA9 or EMA15 |
| Entry wait (breakout→entry) | 0–10 bars | **8–10 bars only** (`--min-wait-days 8`) |
| Rally-by-entry gate | off | **on** (causal Phase-4a) |
| Entry price / risk band | ₹100–2000 / 5–12% | ₹100–2000 / **5–11%** |
| Dry90 cap | none (≥8 only) | **≤30** (`--max-dry90 30`) |
| Stop loss | swing low −0.02% | swing low **−0.5%** (wide) |
| Trail | EMA9 re-anchor | **none** (`--trail-mode none`) |
| Hold cap | 5 sessions | **10 sessions** |

The `edge` preset is the winner of `optimize_5phase_touch_pdc.py` (183
configurations; rule: positive avg net on **both** IS <2024 and OOS ≥2024
with ≥60 trades, ranked by the weaker half), refined by
`optimize_5phase_edge_risk.py` (winner-trait + reduced-risk study, 98
configurations): risk band narrowed 5–12% → **5–11%** and a **Dry90 ≤ 30**
cap added. Refinement logic: stop distances of 8–15% carry the edge while
sub-5% stops are OOS-weak (so the 5% floor stays and only the top is cut —
bands 5–9/5–10/5–11 and 6–9/6–10/6–11 all qualify, a plateau not a spike),
and winners skew to Dry90 ≤ 30 (the 30+ bucket was IS-negative). 5Y
full-universe validation of the refined preset: 86 closed trades, 60.5%
win, **+3.87% avg net, PF 2.61** (IS +5.30% / OOS +2.73%), positive every
calendar year, 10%-alloc equity ₹138,449 with max DD −3.04% (vs −5.82%
for the unrefined preset). Key findings: only **late** touches (wait 8–10)
carry the edge (wait 0–7 is ≤0 out-of-sample); a wide static SL + no EMA
trail beats the tight re-anchor trail; 10-session holds ≫ 3/5-day. The
winner was selected on 2021–2026 data — expect shrinkage and confirm on
fresh data before sizing up.
Full studies: `python optimize_5phase_touch_pdc.py --data-dir /tmp/eod2_data/daily --years 5`
→ `output/backtest/5phase_touch_pdc_optimization.{md,json}`;
`python optimize_5phase_edge_risk.py --data-dir /tmp/eod2_data/daily --years 5`
→ `output/backtest/5phase_edge_risk_study.{md,json}`.

#### Live scanner (`touch_pdc_5phase_alert.py` + workflow `touch_pdc_5phase_alert.yml`)

Postclose/intraday companion running the **same engine** (`edge` preset by
default) over the **same universe as the Full NSE EQ 5-Phase Scanner**
(EQUITY_L via `full_scanner.load_full_eq_symbols`, identical fallback
chain) via Dhan/yfinance — discovery is
`backtest_symbol_5phase_touch_pdc` itself, so live signals are exactly the
backtest's trades:

- **15:16 IST intraday:** ⚡ entry-forming alerts (today's PDC bar still
  fillable at the close) + 🛑 open-book SL-touch heads-ups. Book unchanged.
- **16:15 IST postclose:** ✅ confirmed entries into
  `touch_pdc_5phase_state.json` (3-session catch-up) + causal book stepping
  (static SL / 10-session time exit) with exits alerts.
- Manual/local: `--mode intraday|postclose|explain|digest`, `--symbols`,
  `--preset edge|default`, `--dry-run`, `--data-dir` (offline CSVs),
  `--as-of`. Telegram delivery reuses the shared outbox/dedup pipeline
  (`alert_state.py` + `alert_sender.py`) like the other alert workflows.

```bash
python touch_pdc_5phase_alert.py --mode postclose --dry-run
python touch_pdc_5phase_alert.py --mode explain --symbols RELIANCE,TCS
python -m pytest test_touch_pdc_alert.py -q
```

## Add-on alert: Shake-Low → Green Next Day (2026-09-25)

A **purely additive** 5th alert. Every original phase, condition and alert is
untouched — this only adds a new trigger on top.

**Rule:** whenever a stock makes a **Phase 4b shake low** and the **very next
trading session prints a GREEN candle**, alert on that next session.

| # | Condition | Detail |
|---|-----------|--------|
| 1 | Shake low | The **same** Phase 4b shake low the engine already uses: lowest `Low` among `VolRatio < 1.0` bars in `rally_idx+1 .. rally_idx+15`, with a **4–25%** drop from the shake high. This is exactly the `Shake 97.4 (17.26%)` number the watchlist prints — no new/looser definition. |
| 2 | Timing | Strictly the **next bar (T+1)**. A green candle two or more sessions later does **not** alert. |
| 3 | Green | **Close > Open** (the same bullish-bar test Phase 5 uses). |
| 4 | Phase 5 | **Not** required. It fires on soft green bars the strict reversal rejects, **and** on bars where the strict `REVERSAL ENTRY` also fires — in that case **both** alerts are sent. |

Worked example (the one that motivated it): **ALEMBICLTD.NS** made its shake
low on **2026-09-16** (97.4, −17.26% off the 117.72 rally high) and printed a
green candle on **2026-09-17** → alert dated **2026-09-17**. The strict Phase 5
reversal never fired, which is why ALEMBICLTD still shows *"awaiting
reversal"* in the watchlist while the green candle had already appeared.

Notes
- If the would-be confirmation bar itself makes a **new low on low volume**, it
  becomes the shake low instead: no alert that day, and the alert fires the
  next session if *that* bar turns green (the shakeout is still extending).
- Runs in both scanners (`daily_scanner.py` + `full_scanner.py`). Output CSVs:
  `shake_green_today_*.csv` and `full_shake_green_today_*.csv`.
- Intraday runs use the latest (in-progress) bar as "today", exactly like the
  existing breakout / shakeout / reversal alerts.
- Cost: ~4% of `detect_pending_breakouts` per symbol (a fast low-volume gate
  skips the scan outright unless the previous bar really is low-volume).

Tests: `python3 test_shake_green_alert.py` (49 checks, including the
ALEMBICLTD geometry, "T+1 only", "red bar → silent", "both alerts fire", and
end-to-end runs of both scanners with the data fetch stubbed out).

## Alert deduplication (no more repeated Telegram messages)

The scanners re-detect the same event on every run: a 09:30 breakout is still
"today's breakout" at 14:45, and the EOD full scan sees the same bars again.
Workflow scans write an outbox instead of sending Telegram directly. A separate
notification job in each workflow delivers that outbox through `alert_sender.py`;
all three workflows use the shared `telegram-alert-delivery` concurrency group,
so parallel scans cannot overwrite one another's sent-alert registry.

`alert_state.py` keeps a small JSON registry of already-announced events:
`breakout|ticker|date`, `shakeout|ticker|breakout|shake-date`,
`reversal|ticker|date`, `shake_green|ticker|shake-date|green-date`, plus stable
once-per-IST-day keys for the shared daily summary and failure notices. The
notification job restores/saves this registry through the Actions cache (shared
key prefix `alerts-<IST date>-`). Event alerts are sent once per real-world event;
the daily/full summary is sent at most once per IST day. CSV artifacts still
contain every detection — only Telegram delivery is deduplicated. The recent
reversals section remains informational and does not create separate alerts.

- `ALERT_DEDUP=0` disables deduplication for local debugging.
- `ALERT_STATE_FILE` overrides the registry path (default `.alert-state/sent_alerts.json`).
- `ALERT_OUTBOX` queues scanner messages for `alert_sender.py` instead of sending immediately.
- Manual workflow dispatch supports `force=true` to bypass duplicate-scan gates; it does not bypass event deduplication.

Tests: `python3 test_alert_dedup.py` (21 checks), `python3 test_alert_outbox.py`
(5 queued-delivery regressions), and the pytest scanner/pullback suite.

## Files
- `scanner.py` — exact same conditions
- `daily_scanner.py` — daily watchlist + live alerts (Nifty500)
- `full_scanner.py` — same logic, FULL NSE EQ (~2000 symbols); standalone, reuses `scanner.py`/`daily_scanner.py`/`telegram_helper.py` without modifying them
- `pullback_5phase.py` — 5-phase + 2–3 candle pullback backtest engine (V2 hybrid)
- `pullback_5phase_alert.py` — live pullback scanner/alert (intraday forming ≥14:45 IST + postclose confirm + causal runner tracking; default preset `v2_opt`)
- `PULLBACK_LIVE_SCANNER.md` — analysis of the weekly V2 backtest PDF + weekly live scanner, the anchor-swap mapping, and live-scanner operations
- `pullback_5phase_pdf.py` — pullback backtest PDF report
- `pullback_5phase_state.json` — live pullback book (open/closed trades; written by the alert workflow)
- `telegram_helper.py` — Telegram sender (+ pullback formatters)
- `alert_state.py` — once-per-session Telegram alert deduplication registry and scan outbox
- `alert_sender.py` — serialized Telegram delivery for queued scanner outboxes
- `test_alert_dedup.py` — tests for duplicate-alert suppression
- `test_alert_outbox.py` — cross-run and cross-workflow outbox deduplication tests
- `test_shake_green_alert.py` — tests for the Shake-Low → Green Next Day add-on
- `test_pullback_5phase.py` — tests for the 5-phase pullback hybrid
- `test_pullback_live_scanner.py` — tests for the live-scanner upgrade (52W/breadth pillars, causal book walker, forming gate, stubbed postclose)
- `backtest_5phase_touch_pdc.py` — 5-phase breakout + EMA9/EMA15 touch + PDC backtest (flag-and-pole gap_touch_pdc port with the gap signal swapped for Phase1–3); `--preset edge|default` (edge = optimization-study winner + 2026-12-28 live-data refinement (wait-8 leg PF 1.03 → dropped; dry90 8–9 bucket PF 0.80 → floored), the default: either-EMA touch, wait 9–10, rally gate, risk 5–11%, Dry90 10–30, wide SL, no trail, hold 10; default = flag-and-pole parity)
- `optimize_5phase_touch_pdc.py` — one-factor-at-a-time + combo-grid optimization study over entry/touch/wait/rally/SL/trail/hold/risk/filters with IS-OOS qualification (writes `output/backtest/5phase_touch_pdc_optimization.{md,json}`)
- `optimize_5phase_edge_risk.py` — follow-up on the edge preset: winner-vs-loser trait analysis + reduced-risk band grid (writes `output/backtest/5phase_edge_risk_study.{md,json}`)
- `touch_pdc_5phase_alert.py` — live scanner for the touch+PDC edge preset (intraday forming + postclose confirm, state book `touch_pdc_5phase_state.json`, Telegram via shared outbox/dedup)
- `test_5phase_touch_pdc.py` — offline tests for the touch+PDC engine (signal gates, PDC, SL/trail exits, summary, CLI/PDF end-to-end, workflow wiring)
- `backtest_5y.py` — 5Y backtest + PDF
- `.github/workflows/daily_scanner.yml`
- `.github/workflows/pullback_5phase_backtest.yml` — manual pullback backtest + PDF
- `.github/workflows/pullback_5phase_alert.yml` — 15:16/16:15 IST pullback alerts
- `.github/workflows/backtest_5phase_touch_pdc.yml` — manual 5-phase touch+PDC backtest (eod2 data) + PDF/CSV artifacts
- `.github/workflows/touch_pdc_5phase_alert.yml` — scheduled live touch+PDC scanner (15:16 intraday forming + 16:15 postclose confirm, state book committed back)
- `workflow_templates/full_scanner.yml` — copy to `.github/workflows/` to enable the full-EQ scan (needs `workflows` permission to commit)
- `workflow_templates/pullback_5phase_backtest.yml` + `workflow_templates/pullback_5phase_alert.yml` — mirrors of the two pullback workflows (copy to `.github/workflows/` to install)
- `.github/workflows/backtest_5y.yml`
- `requirements.txt`

## Local Test
```bash
pip install -r requirements.txt
export TELEGRAM_BOT_TOKEN=xxx
export TELEGRAM_CHAT_ID=yyy
python daily_scanner.py
python backtest_5y.py
python -m pytest test_pullback_5phase.py -q
python pullback_5phase.py --symbols RELIANCE,TCS --explain RELIANCE   # --preset defaults to v2_exact
python backtest_5phase_touch_pdc.py --data-dir /tmp/eod2_data/daily --years 5
python -m pytest test_5phase_touch_pdc.py -q
python pullback_5phase_alert.py --mode digest
python pullback_5phase_alert.py --mode intraday --dry-run --symbols RELIANCE,TCS
```

### Phase 4b shakeout / pullback alert confirmation

The standalone **SHAKEOUT / PULLBACK ALERT** runs during the live session and
requires the latest available intraday price to be strictly above both the daily
EMA9 and session VWAP, alongside the existing touch, drawdown and volume rules.
The current daily candle is built from intraday bars, so neither a finalized
daily close nor an already-published daily bar is required. EMA9 uses previous
daily closes plus the latest intraday price and remains provisional until close.
Session VWAP is estimated from Yahoo 1-minute candles as `sum(HLC3 × volume) /
sum(volume)` from 09:15 IST, not exact trade-by-trade VWAP. The alert displays
the price and timestamp. Scans are scheduled every 15 minutes, not tick-by-tick.

Missing, stale or incomplete intraday data (including a missing opening minute)
suppresses the alert. The full-universe and daily scanners fetch intraday data
for each eligible symbol; feed rate limits can delay scans or suppress alerts.
The other pattern detectors, watchlists and daily-based alert freshness guards
are unchanged.
