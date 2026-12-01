# Familiarity over time and new arrivals (protocol, recorded 2026-11-30 before any result)

Follow-up to FAMILIARITY.md. Development benchmark only. DUNCAN-2, live forecasts and reserved holdouts (games
from 2026-11-27) untouched: no row dated 2026-11-27 or later is scored. Code: `fam_time.py` (PC), using
pop_familiar.py / pop_synergy.py unchanged. Output `results/pop/fam_time.json`.

Common settings: garbage time excluded (g20: stint starting in the 4th quarter/OT with |margin| ≥ 20) from fits and
scoring; DUNCAN-2 player ridge as in pop_synergy `fit`; familiarity as in FAMILIARITY.md.

## Item 5: why does the effect fade in 2025-26?

FAMILIARITY.md used every 3rd 30-day block. Here:
- **(a) All blocks.** Every ms_bench block (2020-21 to 2025-26, 44 blocks) plus one 2026-27 block from
  2026-10-28, test rows truncated before 2026-11-27. lam_s **fixed at 3e4** (the value already chosen; no
  re-tuning). Per season (test seasons 2022-23 .. 2026-27; tuning seasons 2020-21/2021-22 reported for
  reference): % SSE gain of fam vs base with a 95% game-bootstrap CI (2,000, seed 0), pooled over the season's
  blocks; and per-block offense/defense coefficients.
- **(b) Descriptive.** Per season: possession-weighted mean and quartiles of offense familiarity; share of
  possessions by units with familiarity < 1.0 (roughly: pairs averaging under ~170 shared possessions in the past
  year). Season-only fit: the fam model fitted on one season's (non-garbage) rows alone, offense / defense
  coefficients per unit of familiarity.
- **Reading rule (fixed now):** 2025-26 is called an **outlier** if its SSE-gain CI overlaps the pooled
  2022-23..2024-25 estimate and 2026-27 (if any signal) is positive; a **trend** if per-season point estimates
  decline monotonically over 2022-23 → 2025-26 and 2026-27 is ≤ 2025-26. Otherwise "unclear".

## Item 6: lineups with a new arrival

For each stint row, for each side's five: each player's prior games for this team (all games in the data before
this game; data start 2020-21, so test seasons have ≥ 2 years of history). **Newest-player games** = the minimum over
the five, + 1 (this is his k-th game with the team). Bins: **1–5, 6–10, 11–20, 21–40, 41+**.

Residual = actual points per 100 minus the ratings-only (base) prediction, from all-block fits in item 5 (test
seasons 2022-23 .. 2026-27, garbage excluded). Offense rows: points scored by the five with the arrival;
defense: points allowed by the five with the arrival. Possession-weighted mean residual per bin, **relative to the
41+ bin** (difference), 95% game-bootstrap CI (2,000, seed 0).

- **Primary (offense):** "arrival lineups underperform" if bin 1–5 minus bin 41+ has CI upper bound < 0.
- **"It shrinks with games together"** (descriptive, stated if primary holds): bins 6–10 and 11–20 lie between bin
  1–5 and zero.
- Secondary: the same for defense (expected: more points allowed); possession share per bin.

## Limitations

- Ratings for a new arrival come from his previous team's minutes; a role change is part of the residual.
- Who plays with the arrival is a coaching choice; predictive, not causal.
- 2026-27 is a single partial block.

## Results (`fam_time.py` on the PC, 2026-11-30; results/pop/fam_time.json; run once)

Season labels are end years (2026 = 2025-26). 38 blocks scored (7 late-season/playoff blocks with < 1,000 rows
skipped as in pop_familiar), plus the 2026-27 block (to 2026-11-26). lam_s 3e4 fixed.

### Item 5

| Season | SSE gain (fam vs base) | 95% CI | Games | Mean offense / defense coefficient |
|---|---|---|---|---|
| 2020-21 (tuning) | +0.050% | +0.027 .. +0.069 | 848 | +1.10 / −0.06 |
| 2021-22 (tuning) | +0.021% | −0.001 .. +0.043 | 972 | +1.07 / −0.09 |
| 2022-23 | +0.046% | +0.026 .. +0.066 | 959 | +1.06 / +0.02 |
| 2023-24 | +0.033% | +0.015 .. +0.049 | 1,067 | +1.01 / −0.11 |
| 2024-25 | +0.008% | −0.008 .. +0.024 | 1,072 | +0.92 / −0.33 |
| 2025-26 | +0.008% | −0.004 .. +0.020 | 1,064 | +0.77 / −0.54 |
| 2026-27 (one block) | +0.009% | −0.024 .. +0.044 | 209 | +0.89 / −0.57 |
| Pooled 2022-23 .. 2024-25 | +0.028% | +0.018 .. +0.038 | 3,098 | |
| Pooled test 2022-23 .. 2026-27 | **+0.022%** | **+0.014 .. +0.029** | 4,371 | |

Familiarity distribution (possession-weighted mean; share of possessions with familiarity < 1): 2022-23 2.44 / 6.8%,
2023-24 2.51 / 7.6%, 2024-25 2.48 / 7.5%, 2025-26 2.39 / 7.8%, 2026-27 (to Nov 26) 1.90 / 17.3% (early season,
expected). Season-only offense / defense coefficients: 2022-23 +0.89 / +0.12, 2023-24 +0.78 / −0.55,
2024-25 +0.51 / −0.32, 2025-26 +0.52 / −0.60, 2026-27 +0.71 / −0.43.

**Pre-registered reading: "unclear".** Not an outlier (the pooled 2022-23..2024-25 estimate, +0.028, lies above
2025-26's CI); not a "trend" under the rule (2022-23 → 2025-26 does decline monotonically, but 2026-27, +0.009, is
not ≤ 2025-26, +0.008; the difference is negligible). Plainly: with all blocks the drop starts in **2024-25**, not
2025-26, and the effect has sat at a lower level (~+0.008%, CIs including 0) for two seasons and the start of a
third. 2025-26 does not have unusually many new lineups. The offense coefficient has drifted down (+1.06 → +0.77)
while the defense coefficient has moved to clearly negative (familiar units allow fewer points: −0.02 → −0.54), so
the effect has shifted from offense to defense rather than vanishing, but its total predictive value is smaller.

### Item 6

Possession share by newest-player bin (test, offense): 1–5 8.6%, 6–10 9.4%, 11–20 20.5%, 21–40 27.5%, 41+ 34.1%.

| Newest player's game with the team | Offense: pts/100 vs 41+ (95% CI) | Defense: pts allowed/100 vs 41+ (95% CI) |
|---|---|---|
| 1–5 | **−1.64** (−2.58 .. −0.61) | +0.48 (−0.49 .. +1.42) |
| 6–10 | −1.71 (−2.65 .. −0.71) | +0.38 (−0.55 .. +1.31) |
| 11–20 | −0.70 (−1.40 .. −0.01) | +1.06 (+0.34 .. +1.77) |
| 21–40 | −0.48 (−1.12 .. +0.17) | +1.02 (+0.37 .. +1.68) |

Pre-registered decision: **arrival lineups underperform** on offense (bin 1–5 CI upper −0.61 < 0). The "shrinks"
rule (bins 6–10 and 11–20 between bin 1–5 and zero) **fails narrowly**: 6–10 (−1.71) is not above 1–5 (−1.64).
Descriptively the offensive shortfall is flat for the first 10 games, roughly halves by games 11–20 and is within
noise by 21–40. On defense, units with a newer player allow ~1 point per 100 more in games 11–40, with no clear
effect in the first 10 (unexpected shape; not explained here).

Caveats: "arrival" includes rookies, call-ups, two-way and 10-day players and season-opening signings, not just
trades; the arrival's rating comes from his old role; who plays with him is the coach's choice.

Chart: `arrivals.png` (scratchpad, made with the same residuals).
