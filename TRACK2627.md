# TRACK2627: tracking findings on a second season. Protocol (recorded 2026-12-10, before any 2026-27 result)

## Why

Every tracking-based claim so far (DECISIONS, RESPECT, SCREEN_NAV, FLOOR_CEILING Part E) rests on one season,
2025-26, 645 tracked games. The traits were stable inside that season (split-half 0.55–0.89), but nothing tied
them to outcomes beyond the box score. FLOOR_CEILING Part E reserved its claims for a rerun with 2026-27 tracking.
This is that rerun, plus the out-of-season checks one season could not give.

## Data

- 2026-27 CourtSketch download, already converted (`convert_courtsketch.py`, 247 games, 2026-10-20 to 2026-11-22).
  No new data is fetched. No game on or after 2026-11-27 is used anywhere.
- The pipeline runs in a separate copy of the repo (`~/code/court-model-2627`, `TRK_ARCHIVE` set to the 2026-27 zip)
  with the same code as court-model at the commit that records this protocol.
- Steps: holes.py, matchups.py, epv_data.py, EPV v3 inference, epv_ghost2.py + epv_gravity.py, pnr_v3.py,
  shot_times.py, decisions_moves.py build, decisions_q.py build, tracking_traits.py.

## Frozen, not refit

Every learned model is the 2025-26 one, applied unchanged to 2026-27: the EPV v3 value model, the identity-blind
MAE ghost (gravity), the spot baselines, and the learned action values Q(state, action) for shot vs pass, cut or
stay and pass target. The only models fit on 2026-27 are descriptive (matchups EM, which is unsupervised).
DUNCAN-2 is not changed.

## Claims (fixed now)

**P1. Traits persist across seasons (primary).** For each of the five Part E traits (gravity, shot/pass DQ, cut DQ,
pass-target DQ, respect), the player-level Pearson r between the 2025-26 value and the 2026-27 value, over players
who meet the Part E minimums in both seasons (≥ 100 decisions of the type; respect ≥ 50 screens; gravity as in
epv_gravity.py). Player bootstrap, 2,000 draws.
- Passes for a trait if r ≥ 0.4 and the 95% CI lower bound is above 0.2. The bar is below the within-season
  split-half because 2026-27 has about 40% of a season and a year of real change.
- Holm across the five traits.

**P2. The frozen action values transfer.** For each decision type, the calibration slope of the frozen 2025-26 Q on
2026-27 outcomes (DECISIONS gate G1): pass if inside 0.8 to 1.2, per action.

**P3. Part E with two seasons.** Part E's model unchanged (10 box skills + 5 tracking traits, offense and defense,
weighted least squares on the base residual), rows from 2025-26 and 2026-27 stints, each season's traits measured
within that season.
- Primary: held-out weighted MSE change, 5-fold by game, game bootstrap CI below 0.
- Secondary: each trait's γ_net with a block bootstrap CI. Not Holm-corrected; reported as leans unless the primary
  passes.
- 2026-27 stint rows use DUNCAN-2 ratings frozen at 2026-10-20 (no in-season update), so the base residual is
  pregame for every 2026-27 row.

**Secondary (not gating).** SCREEN_NAV's NAV on 2026-27: split-half and cross-season r. RESPECT and decision-quality
league means 2025-26 vs 2026-27, as a check for drift in the CourtSketch coordinates.

## Not claimed

- No prediction of 2026-27 outcomes is claimed from P1 or P2; they test whether the traits and values are stable,
  not whether they matter.
- CourtSketch frames are integer inches and come from a different provider than Game Pulse. If league means drift
  by more than 0.5 SD between seasons, the result is reported with that caveat and P1 uses within-season z-scores.

## Results

To be added below this line after the runs, without changing anything above.
