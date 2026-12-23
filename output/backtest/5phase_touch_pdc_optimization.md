# 5-Phase Touch + PDC — Optimization Study

Window 2021-12-24..2026-12-23 · symbols 3238 · candidates 12424 · parity mismatches vs engine: 0 (first 300 symbols)

Selection rule: qualifies only if net expectancy > 0 on BOTH halves (IS entries <2024-01-01, OOS >=2024-01-01) with >=60 closed trades; ranked by min(IS, OOS).

## Winner

**combo_either_rally_w10m8_swing_wide_h10_none** — selected by min(IS,OOS) net expectancy among qualifiers

- Closed n=128 (open 2), win 57.0%, avg net +2.83%, PFnet 2.03, avgR 0.392
- IS n=57 avgNet +4.20% · OOS n=71 avgNet +1.73%
- Bootstrap 95% CI (mean net): [0.885, 5.055] · t=2.71

Spec: `{"touch_def": "either", "entry_def": "pdc1", "max_wait": 10, "min_wait": 8, "rally": true, "entry_min": 100.0, "entry_max": 2000.0, "risk_lo": 5.0, "risk_hi": 12.0, "sl_kind": "swing_wide", "sl_buffer": 0.02, "atr_mult": 2.0, "trail": "none", "hold": 10, "feat": {}}`

Yearly (closed):

| Year | n | Win% | AvgNet% | PF |
|---|---:|---:|---:|---:|
| 2022 | 22 | 54.5% | +3.09% | 1.94 |
| 2023 | 35 | 51.4% | +4.90% | 3.10 |
| 2024 | 37 | 48.6% | +0.71% | 1.20 |
| 2025 | 16 | 68.8% | +3.46% | 3.38 |
| 2026 | 18 | 61.1% | +2.30% | 1.91 |

## One-factor-at-a-time (vs base)

| Variant | n | Win% | AvgNet% | PFnet | IS avgNet% | OOS avgNet% | Qualifies |
|---|---:|---:|---:|---:|---:|---:|---|
| base | 205 | 33.7% | -0.88% | 0.71 | -0.62% (n=69) | -1.01% (n=136) |  |
| touch_ema9 | 405 | 38.5% | -0.26% | 0.90 | +0.09% (n=146) | -0.47% (n=259) |  |
| touch_either | 405 | 38.5% | -0.26% | 0.90 | +0.09% (n=146) | -0.47% (n=259) |  |
| entry_pdc_nema | 243 | 36.2% | -0.27% | 0.90 | +0.73% (n=81) | -0.77% (n=162) |  |
| entry_pdc_any2 | 299 | 36.1% | -0.30% | 0.89 | +0.14% (n=101) | -0.53% (n=198) |  |
| entry_touchday | 105 | 38.1% | +0.32% | 1.12 | +3.48% (n=30) | -0.94% (n=75) |  |
| wait4 | 32 | 28.1% | -1.87% | 0.46 | -3.46% (n=11) | -1.03% (n=21) |  |
| wait7 | 126 | 31.0% | -1.46% | 0.54 | -0.38% (n=41) | -1.98% (n=85) |  |
| wait15 | 295 | 35.6% | -0.49% | 0.83 | +0.35% (n=106) | -0.97% (n=189) |  |
| minwait8 | 80 | 38.8% | +0.10% | 1.04 | -0.97% (n=28) | +0.68% (n=52) |  |
| rally_on | 145 | 34.5% | -0.76% | 0.74 | -1.39% (n=47) | -0.46% (n=98) |  |
| entry_ge500 | 67 | 29.9% | -0.44% | 0.86 | +0.08% (n=18) | -0.63% (n=49) |  |
| entry_ge1000 | 32 | 34.4% | +1.57% | 1.57 | +1.92% (n=8) | +1.45% (n=24) |  |
| entry_no_max | 215 | 34.0% | -0.86% | 0.71 | -0.55% (n=71) | -1.01% (n=144) |  |
| risk_3_25 | 353 | 35.1% | -0.13% | 0.95 | -0.64% (n=127) | +0.16% (n=226) |  |
| risk_8_25 | 127 | 42.5% | +0.90% | 1.30 | +1.46% (n=42) | +0.63% (n=85) | YES |
| risk_8_12 | 83 | 41.0% | -0.10% | 0.97 | +1.14% (n=26) | -0.66% (n=57) |  |
| risk_none | 414 | 34.5% | -0.13% | 0.95 | -0.57% (n=155) | +0.14% (n=259) |  |
| feat_volbreak_le2 | 27 | 37.0% | +0.34% | 1.12 | -2.51% (n=8) | +1.54% (n=19) |  |
| feat_dry90_lt15 | 25 | 40.0% | +0.28% | 1.10 | -0.00% (n=8) | +0.41% (n=17) |  |
| feat_anchor_ext_le2 | 82 | 37.8% | -0.14% | 0.95 | +1.26% (n=23) | -0.69% (n=59) |  |
| feat_brkday_le5 | 69 | 37.7% | -0.02% | 0.99 | +1.23% (n=20) | -0.52% (n=49) |  |
| feat_entryvol_1_15 | 34 | 41.2% | +0.02% | 1.01 | -0.28% (n=11) | +0.16% (n=23) |  |
| feat_entryprice_ge1000 | 32 | 34.4% | +1.57% | 1.57 | +1.92% (n=8) | +1.45% (n=24) |  |
| sl_swing_wide | 215 | 35.3% | -0.45% | 0.84 | -0.57% (n=77) | -0.38% (n=138) |  |
| sl_brk_low | 149 | 33.6% | -0.45% | 0.82 | +0.18% (n=61) | -0.90% (n=88) |  |
| sl_anchor | 75 | 32.0% | -1.29% | 0.52 | -2.33% (n=25) | -0.78% (n=50) |  |
| sl_atr_1.5 | 333 | 33.3% | -0.19% | 0.93 | -0.81% (n=113) | +0.12% (n=220) |  |
| sl_atr_2.5 | 210 | 34.8% | -0.46% | 0.79 | -1.49% (n=82) | +0.21% (n=128) |  |
| sl_pct8 | 413 | 35.8% | -0.11% | 0.95 | -0.55% (n=155) | +0.15% (n=258) |  |
| sl_ema9 | 49 | 38.8% | +0.39% | 1.14 | -3.80% (n=13) | +1.90% (n=36) |  |
| sl_tight_struct | 300 | 34.7% | -0.13% | 0.95 | -0.46% (n=102) | +0.05% (n=198) |  |
| trail_ema15 | 205 | 36.1% | -1.03% | 0.68 | -0.85% (n=69) | -1.12% (n=136) |  |
| trail_none | 204 | 36.3% | -1.20% | 0.65 | -0.99% (n=69) | -1.30% (n=135) |  |
| hold3 | 205 | 38.0% | -0.83% | 0.67 | -0.18% (n=69) | -1.16% (n=136) |  |
| hold10 | 204 | 27.0% | -0.80% | 0.76 | -0.82% (n=69) | -0.79% (n=135) |  |
| hold15 | 204 | 23.0% | -1.17% | 0.66 | -0.57% (n=69) | -1.47% (n=135) |  |
| hold20 | 204 | 23.0% | -0.93% | 0.73 | -0.26% (n=69) | -1.28% (n=135) |  |
| hold30 | 204 | 23.0% | -1.04% | 0.70 | -0.45% (n=69) | -1.35% (n=135) |  |

## Combo grid (top 20 by selection rule)

| Variant | n | Win% | AvgNet% | PFnet | IS avgNet% | OOS avgNet% | Qualifies |
|---|---:|---:|---:|---:|---:|---:|---|
| combo_either_rally_w10m8_swing_wide_h10_none | 128 | 57.0% | +2.83% | 2.03 | +4.20% (n=57) | +1.73% (n=71) | YES |
| combo_either_rally_w10m8_tight_struct_h10_none | 193 | 52.3% | +1.74% | 1.53 | +1.97% (n=87) | +1.55% (n=106) | YES |
| combo_either_norally_w10m8_swing_wide_h10_none | 135 | 54.8% | +2.48% | 1.88 | +3.83% (n=61) | +1.37% (n=74) | YES |
| combo_either_norally_w10m8_tight_struct_h10_none | 206 | 50.5% | +1.48% | 1.44 | +1.67% (n=94) | +1.31% (n=112) | YES |
| combo_either_rally_w10m8_pct8_h10_none | 234 | 51.7% | +1.87% | 1.58 | +3.08% (n=106) | +0.88% (n=128) | YES |
| combo_either_rally_w10m8_swing_wide_h10_ema9 | 128 | 37.5% | +1.62% | 1.61 | +2.92% (n=57) | +0.58% (n=71) | YES |
| combo_either_norally_w10m8_pct8_h10_none | 260 | 50.8% | +1.62% | 1.50 | +2.83% (n=121) | +0.58% (n=139) | YES |
| combo_either_norally_w10m8_tight_struct_h10_ema9 | 206 | 37.4% | +1.03% | 1.35 | +1.59% (n=94) | +0.56% (n=112) | YES |
| combo_either_rally_w10m8_tight_struct_h10_ema9 | 193 | 37.8% | +1.10% | 1.37 | +1.77% (n=87) | +0.56% (n=106) | YES |
| combo_either_norally_w10m8_swing_wide_h10_ema9 | 135 | 37.0% | +1.47% | 1.56 | +2.70% (n=61) | +0.45% (n=74) | YES |
| combo_both_rally_w10m0_tight_struct_h3_none | 200 | 46.5% | +0.49% | 1.22 | +0.44% (n=65) | +0.51% (n=135) | YES |
| combo_both_rally_w10m8_tight_struct_h3_none | 96 | 51.0% | +0.91% | 1.44 | +0.32% (n=37) | +1.27% (n=59) | YES |
| combo_both_norally_w10m8_tight_struct_h3_none | 116 | 50.9% | +0.55% | 1.26 | +0.27% (n=42) | +0.71% (n=74) | YES |
| combo_both_rally_w10m0_tight_struct_h3_ema9 | 200 | 42.0% | +0.31% | 1.14 | +0.44% (n=65) | +0.25% (n=135) | YES |
| combo_both_rally_w10m8_tight_struct_h3_ema9 | 96 | 46.9% | +0.70% | 1.34 | +0.25% (n=37) | +0.98% (n=59) | YES |
| combo_both_norally_w10m8_tight_struct_h3_ema9 | 116 | 47.4% | +0.42% | 1.21 | +0.21% (n=42) | +0.55% (n=74) | YES |
| combo_both_rally_w15m0_tight_struct_h3_none | 320 | 47.5% | +0.32% | 1.15 | +0.54% (n=114) | +0.19% (n=206) | YES |
| combo_either_rally_w10m8_pct8_h10_ema9 | 234 | 37.6% | +1.25% | 1.44 | +2.57% (n=106) | +0.16% (n=128) | YES |
| combo_both_rally_w10m8_swing_wide_h3_none | 71 | 49.3% | +0.54% | 1.27 | +0.14% (n=30) | +0.83% (n=41) | YES |
| combo_both_norally_w10m0_tight_struct_h3_none | 300 | 46.3% | +0.16% | 1.07 | +0.23% (n=102) | +0.12% (n=198) | YES |

## Caveats

- Configurations evaluated: 183 (multiple-testing burden is real; the winner was selected on this same data — expect shrinkage out-of-sample).
- Entry/SL/hold/filter winners were selected on 2021–2026 data; require fresh-data confirmation before live use. Cooldown in combo evaluation matches the engine; SL-variant exits reuse existing entry sets (same-candidate resimulation).
- Costs: flat 0.25% round-trip; slippage on gapped-through stops modelled at the open.
