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

## Results: P1 and P2 (2026-12-10, after the protocol above, 4b725ff; plumbing 3eb093f, aae26ee, cd540fa, 65970a1)

Files: `results/track2627/p1.json`, `results/track2627/p2_transfer.json`. 2026-27: 245 tracked games, 2.23M EPV
samples, frozen 2025-26 models throughout.

**P1. Traits persist across seasons: 4 of 5 pass.**

| trait | players in both | r (2025-26 vs 2026-27) | 95% CI | Holm p (H0 r ≤ 0.2) | pass | league-mean drift (2025-26 SD) |
|---|---|---|---|---|---|---|
| cut DQ | 380 | **0.76** | 0.71 to 0.80 | < 0.001 | yes | −0.41 |
| gravity | 171 | **0.65** | 0.54 to 0.73 | < 0.001 | yes | −0.16 |
| shot/pass DQ | 89 | **0.60** | 0.38 to 0.76 | < 0.001 | yes | −0.28 |
| pass-target DQ | 237 | **0.46** | 0.35 to 0.57 | < 0.001 | yes | −0.14 |
| respect | 104 | 0.38 | 0.22 to 0.53 | 0.015 | no (r < 0.4) | +0.03 |

- Four traits carry over a season, a new data provider and a year of roster change, measured with models that never
  saw 2026-27. Respect misses the bar narrowly; its CI clears 0.2 but its estimate is under 0.4.
- No trait drifts by more than 0.5 SD, so the within-season z-score fallback is not triggered (r is unaffected by
  a shift anyway).

**P2. Frozen action values on 2026-27: passes and shots transfer, cuts do not.**

| decision | 2026-27 decisions | calibration slope (G1, pass 0.8–1.2) | pass |
|---|---|---|---|
| shot vs pass (Q shoot) | 29,455 | 1.09 | yes |
| pass target | 85,519 | 1.04 | yes |
| cut / stay | 893,133 | 0.41 / 0.48 | no |
| screener roll / pop / stay | 20,036 | −0.42 / 0.52 / 0.64 | no (also failed in 2025-26) |

- The cut values are too spread on 2026-27: predicted differences are about twice the realised ones. So 2026-27
  cut DQ is measured with values that do not hold up, and its high P1 r says the cut-choice pattern is stable, not
  that the values are right. Cut DQ also has the largest league-mean drift (−0.41 SD). A likely cause is the new
  provider's integer-inch coordinates changing the movement features cuts are detected from; not tested.
- Passes and shots, the two values built on the same scale as the outcome, transfer cleanly.

## Results: P3 (2026-12-10; `results/floor_ceiling/partE2.json`)

Rows: 70,507 stint sides from 1,328 games; 7,223 from 2026-27. 4,745 2026-27 stints were dropped because a player
is not in the DUNCAN-2 index of the 2026-04-19 snapshot (rookies and new arrivals), so 2026-27 adds about a tenth
of the rows, less than planned.

**Primary fails.** Held-out weighted MSE change +0.003 (CI −1.19 to +1.17) on a base of 4,628: adding the five
tracking traits does not improve held-out stint prediction with two seasons pooled.

| trait | γ_net (pts/100 per SD × SD) | 95% CI |
|---|---|---|
| shot/pass DQ | −0.28 | −0.64 to +0.08 |
| pass-target DQ | −0.19 | −0.45 to +0.07 |
| respect | −0.17 | −0.52 to +0.22 |
| cut DQ | −0.06 | −0.42 to +0.33 |
| gravity | −0.04 | −0.32 to +0.26 |

- Every estimate leans floor, as in the one-season pilot (the two decision traits most), and none excludes 0.
- **Overall:** the tracking traits are real and persist across seasons (P1), but they still do not tell floor
  raisers from ceiling raisers, or add to stint prediction, beyond the box score.
