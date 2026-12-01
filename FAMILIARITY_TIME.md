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
