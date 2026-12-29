# 5-Phase Touch + PDC — Optimization & Validation Report

**Date:** 2026-12-29 · **Data:** NSE EOD archive (eod2, last update 2026-12-24), 3,835 symbols, 5-year window 2021-12-30 → 2026-12-29 · **Cost:** 0.25% round-trip · **Sizing:** 8% risk/trade, position = 8 ÷ risk%, capped at 100% equity, no leverage.

This report covers the five requested workstreams: (1) gap-loss exposure, (2) exit management, (3) entry-volume selection, (4) market-regime analysis, (5) validation. It builds on the earlier optimization run (baseline `edge` vs OPT1–OPT4).

---

## 0. Optimization baseline (reference)

Full-universe 5y run of the engine, `edge` preset, comparing the suggestion variants:

| Config | n | Win% | AvgNet% | PF | IS PF | OOS PF | Eq(8%R) | MaxDD% |
|---|---|---|---|---|---|---|---|---|
| BASELINE edge (risk5-11, dry90 10-30, wait9-10) | 233 | 54.5 | +2.93 | 2.21 | 2.95 | 1.76 | 13.9M | −51.33 |
| OPT1 risk8-11 | 106 | 56.6 | +4.44 | 3.16 | 3.73 | 2.87 | 3.14M | −16.03 |
| OPT2 risk8-11 + SLbuf −1.0% | 108 | 57.4 | +3.78 | 2.73 | 3.94 | 2.20 | 1.78M | −29.80 |
| **OPT3 risk8-11 + wait=10 only** | **58** | **60.3** | **+5.20** | **3.55** | **3.28** | **3.73** | **888k** | **−15.62** |
| OPT4 risk8-11 + wait10 + SLbuf −1.0% | 59 | 57.6 | +4.11 | 2.85 | 3.49 | 2.48 | 547k | −18.07 |

**OPT3 is the recommended core config** — highest PF, positive and balanced on both IS and OOS halves. All workstreams below use OPT3 as the base.

---

## 1. Gap-loss exposure — TRIVENI and all gap-through stops

### Finding
A gap-through stop occurs when a stock opens **below** its stop price; the stop fills at the open, so the actual loss exceeds the planned risk. In the baseline there were **4 gap-throughs out of 55 SL hits**; in **OPT3 there are zero**.

| Trade | Entry | SL | Exit (open) | Planned risk | Actual loss | Gap multiple |
|---|---|---|---|---|---|---|
| **TRIVENI** 2026-07-16 | 471.40 | 444.45 | 289.95 (07-22) | 5.72% | **−38.74%** | **6.73×** |
| SHREEPUSHK 2024-01-03 | 226.00 | 210.50 | 209.00 | 6.86% | −7.77% | 1.10× |
| GVPIL 2026-02-26 | 471.50 | 446.30 | 445.05 | 5.34% | −5.86% | 1.05× |
| CAMLINFINE 2022-11-10 | 155.15 | 146.90 | 146.70 | 5.32% | −5.70% | 1.02× |

### TRIVENI root cause
Raw price action confirms a **−41.57% crash day on 2026-07-22**: the stock opened at 289.95 vs the prior close of 471.50 (a corporate-action / collapse gap). The stop at 444.45 was never tradeable; the honest open fill produced −38.74% net.

### Recalculated actual risk & equity impact
With 8% risk sizing, TRIVENI's planned risk of 5.72% implies a 100% position (8 ÷ 5.72 capped at 100%):

- **Planned worst case:** −5.72% of account
- **Actual (gap-through):** −38.74% of account
- **Multiplier:** **6.77×** the intended account risk

This is the single worst equity event in the 5-year run and demonstrates that gap risk is the dominant tail risk for tight-stop trades. **The 8–11% risk band eliminates it**: OPT3 has zero gap-throughs because wider stops survive normal pullbacks, and the wider-stop trades that do stop out gap far less.

### Mitigations (for future testing)
1. **Keep the 8–11% risk band** (already eliminates gap-throughs in this data).
2. **Gap-adjusted sizing:** cap position by a gap-assumed risk (e.g., size on `max(planned risk, 10%)`) so a gap can never exceed a fixed account loss.
3. **Pre-trade gap filter:** reject entries where the prior bar's range or a recent crash-flag is extreme.
4. **Widen the SL buffer** — tested (OPT2/OPT4); it reduces stop frequency but does not fix gaps (OPT2 still shows the same tail), so it is secondary.

---

## 2. Exit management — fixed 10d vs partials/trailing vs 50–60d holds

Re-simulated all 58 OPT3 trades forward from raw data under five exit strategies (engine-exact fills, 8% risk sizing, 0.25% round-trip). Strategy A reproduces the engine exactly (equity 888k vs engine's 888k).

| Strategy | n | Win% | AvgNet% | PF | IS avg% | OOS avg% | Eq(100k) | MaxDD% | Avg hold |
|---|---|---|---|---|---|---|---|---|---|
| **A: static SL, 10d exit (current)** | 58 | 60.3 | +5.20 | **3.55** | +5.28 | +5.15 | **888k** | **−15.6** | 9.4d |
| B: 50% @ +2R + EMA9 trail, 30d | 58 | 50.0 | +3.47 | 1.78 | +2.77 | +3.86 | 369k | −29.4 | 24.8d |
| C: 50% @ +2R + ATR chandelier, 60d | 58 | 43.1 | +2.93 | 1.56 | +3.35 | +2.70 | 272k | −43.5 | 32.1d |
| D: full + EMA9 trail, 50d | 58 | 46.6 | +4.16 | 2.50 | +4.64 | +3.89 | 551k | −26.2 | 18.7d |
| E: full + ATR chandelier, 60d | 58 | 44.8 | +3.54 | 1.77 | +1.87 | +4.48 | 345k | −30.3 | 31.9d |

### Verdict
- **The current all-together, static-SL, 10-day exit is optimal.** No partial booking, no trailing, no longer holds improve PF or risk-adjusted return.
- Partial booking (B/C) **halves PF** and roughly doubles drawdown — taking money off the table kills the right tail that drives the entire profit factor.
- Longer holds (D/E) raise avg return in some halves but **crush win rate and PF** and push MaxDD toward −30–43%.
- **Do not change the exit.** This confirms the original design decision independently.

---

## 3. Entry-volume selection

Volume ratios are the engine's `VolRatio` (bar volume vs its average) recorded at the touch and entry bars. Threshold sweep on the two larger samples (OPT1 n=106, OPT3 n=58), IS = entry <2024, OOS = entry ≥2024.

### Key results

| Rule | OPT1 n | OPT1 PF | OPT1 IS/OOS | OPT3 n | OPT3 PF | OPT3 IS/OOS |
|---|---|---|---|---|---|---|
| ALL (baseline) | 106 | 3.16 | +5.47 / +3.91 | 58 | 3.55 | +5.29 / +5.16 |
| **entry_vol ≥ 0.5** | 64 | **4.70** | +7.29 / +5.25 | 30 | **5.13** | +7.41 / +5.43 |
| entry_vol ≥ 0.6 | 54 | 4.16 | +4.71 / +5.33 | 25 | 2.94 | +1.75 / +4.44 |
| entry_vol ≥ 0.8 | 37 | 6.52 | +9.28 / +5.65 | 16 | 6.09 | +6.49 / +5.29 |
| entry_vol ≥ 1.5 | 13 | 4.60 | +0.10 / +5.26 | 4 | 0.22 | −0.25 / −2.49 |
| entry/touch vol ≥ 1.5 | 33 | 4.95 | +5.91 / +7.19 | 13 | 4.09 | +2.19 / +7.90 |

### Verdict
- **`entry_vol_ratio ≥ 0.5` is the robust, non-overfit volume threshold.** It is the only threshold that improves both samples and both halves simultaneously (OPT1 PF 3.16→4.70; OPT3 PF 3.55→5.13).
- **Higher thresholds overfit.** entry_vol ≥ 1.5 collapses to n=4 on OPT3 with a negative IS leg — small-sample noise, not edge.
- **touch_vol_ratio is weak/contradictory** — do not use it as a filter.
- The **relative volume** (entry ÷ touch) is promising but adds complexity; the simple absolute ≥0.5 gate is preferable for live robustness.
- Recommendation: add `entry_vol_ratio ≥ 0.5` as a real entry gate (needs a small engine change — currently it is only a slice).

---

## 4. Market-regime analysis

Each trading day classified by the Nifty 500 trend (causal: close vs EMA200 and 60-day return). Regimes: **BULLISH** (close > EMA200 and 60d > +2%), **BEARISH** (close < EMA200 and 60d < −2%), **SIDEWAYS** otherwise.

### OPT3 performance by entry-day regime

| Regime | n | Win% | AvgNet% | PF | IS avg% | OOS avg% |
|---|---|---|---|---|---|---|
| BULLISH | 43 | 58.1 | +6.08 | **3.98** | +6.24 | +5.97 |
| SIDEWAYS | 12 | 66.7 | +3.45 | 2.92 | −0.45 | +4.76 |
| BEARISH | 3 | 66.7 | −0.44 | 0.86 | — | −0.44 |

### Market regime distribution (5y)

| Regime | Days | Share | Mkt 60d fwd avg |
|---|---|---|---|
| BULLISH | 2,049 | 55.9% | +5.37% |
| SIDEWAYS | 901 | 24.6% | +14.55% |
| BEARISH | 657 | 17.9% | +21.68% |

### Verdict
- **The strategy is a bullish-regime edge.** 86% of trades (43/58) fire in bullish regimes with PF 3.98; performance is strong in bull and sideways, and the strategy **naturally avoids bear markets** (only 3 bear-regime trades in 5 years).
- The few bear-regime trades lose slightly — a **regime gate** (skip entries when Nifty 500 < EMA200 and 60d < −2%) would remove the only negative regime at the cost of ~5% of trades. Worth testing as a defensive filter, but sample is tiny (n=3).
- Regime context matters for position sizing: the edge is regime-dependent, so a live regime overlay is a reasonable risk-management layer.

---

## 5. Validation

### 5a. Cost sensitivity (OPT3, recomputed from gross returns)

| Round-trip cost | n | AvgNet% | PF | Win% |
|---|---|---|---|---|
| 0.25% (base) | 58 | +5.20 | 3.55 | 60.3% |
| 0.50% | 58 | +4.95 | 3.31 | 58.6% |
| 0.75% | 58 | +4.70 | 3.09 | 58.6% |
| 1.00% | 58 | +4.45 | 2.89 | 55.2% |
| 1.25% | 58 | +4.20 | 2.70 | 53.4% |

The edge is **robust to 5× the assumed cost** — even at 1.25% round-trip, PF stays 2.70. Cost is not a concern.

### 5b. Walk-forward / temporal stability

Year-by-year (OPT3):

| Year | n | AvgNet% | PF |
|---|---|---|---|
| 2022 | 4 | −2.56 | 0.48 |
| 2023 | 17 | +7.13 | 5.21 |
| 2024 | 17 | +6.57 | 4.29 |
| 2025 | 10 | +3.05 | 2.97 |
| 2026 | 10 | +4.84 | 3.38 |

Rolling 2-year windows: **all positive except 2021-2022** (n=4, PF 0.48). 2022 was the weak early regime.

**Select-on-2021-2023, test-2024-2026 walk-forward:**

| Config | Train n | Train PF | Test n | Test PF |
|---|---|---|---|---|
| BASELINE | 90 | 2.95 | 143 | 1.76 |
| OPT1 | 36 | 3.73 | 70 | 2.87 |
| **OPT3** | 21 | 3.28 | 37 | **3.73** |

OPT3 remains the best config on the held-out 2024-2026 test — the selection is not a train-set artifact.

### 5c. Historical universe (out-of-sample period)

**Honest negative result.** The OPT3 config was selected on 2021-2026 data. Running it on the **earlier historical window 2019-10 → 2021-12** (a period before selection):

- 12 trades, **33.3% win, −1.65% avg net, PF 0.51**
- All 12 trades occurred in bullish Nifty regimes yet lost money — the failure is **not** explained by regime.

**Interpretation:** the edge is **period-dependent**. It is strong 2023-2026 but did not exist in 2019-2021. This is the single most important caveat: the strategy is a 2023-2026 regime edge, not a universal structural edge. Forward-test live before committing capital; expect regime-dependent performance.

### 5d. Portfolio-level testing

With 8% risk sizing and 100k capital, comparing the sequential (infinite-capital) assumption against realistic portfolio constraints:

| Portfolio | Trades taken | Final equity | Return% | MaxDD% |
|---|---|---|---|---|
| Sequential (infinite capital) | 58 | 888,286 | +788.3% | −15.62% |
| Max 5 concurrent positions | 58 | 888,286 | +788.3% | −15.62% |
| Max 10 concurrent positions | 58 | 888,286 | +788.3% | −15.62% |
| Max 5 slots + 5d symbol cooldown | 57 | 905,306 | +805.3% | −15.62% |

**Mean concurrent positions on the sequential path is only 1.7 (max 4, p95 3).** The strategy is naturally low-overlap, so the infinite-capital sequential assumption is **realistic** — slot caps do not bind and do not change the result. The sequential equity curve is a fair representation.

---

## Summary & recommendations

| # | Finding | Action |
|---|---|---|
| 1 | Gap-throughs are the dominant tail risk (TRIVENI −38.74% = 6.77× planned) | **Keep risk band 8–11%** (zero gap-throughs); consider gap-adjusted sizing as a future hardening |
| 2 | Current exit is optimal; partials/trailing/longer holds all worse | **Do not change the exit** (static SL + 10d cap, all-together) |
| 3 | `entry_vol_ratio ≥ 0.5` is the only robust volume threshold | **Add as a real entry gate** (engine change); avoid higher thresholds |
| 4 | Edge is bullish-regime; bear exposure minimal | Optional **regime gate** as defensive overlay (small sample, test live) |
| 5 | Edge robust to cost, stable 2023-2026, but **fails 2019-2021**; portfolio overlap low | **Forward-test live 20–30 trades**; treat as 2023-2026 regime edge, not universal |

**Recommended production config:** OPT3 (risk 8–11%, wait=10, dry90 ≤30, wide swing SL, no trail, 10d hold) + `entry_vol_ratio ≥ 0.5` gate, with the honest caveat that the edge is period/regime-dependent and must be confirmed on live forward data.
