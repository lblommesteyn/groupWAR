# Familiarity: does time played together predict lineup success beyond player ratings? (protocol, recorded 2026-11-30 before any result)

Development benchmark only. DUNCAN-2, live forecasts and reserved holdouts (games from 2026-11-27) untouched.
Code: `pop_familiar.py` (PC), built on `pop_synergy.py` (same data, ridge, blocks, tuning and scoring).
Output `results/pop/familiar.json`.

## Why

GroupWAR treats players as groups; Jaden asked whether shared time is a useful descriptor of future success.
Earlier tests: individual pair effects are noise (pair_validate.py, cross-season r −0.06) and skill-based
synergies (pop_synergy.py) did not help. Neither tested **familiarity**: units whose players have played a lot
together outperforming the sum of their ratings.

## Feature (point in time)

At each block cutoff, shared possessions for every player pair over the previous 365 days, any team (both on the
floor for the same side, from the stint rows). For a stint row, offense familiarity = mean over the 10 pairs in
the offensive five of log(1 + shared possessions / 100); defense familiarity the same for the defensive five.
Frozen at the cutoff for the 30-day test block (no in-block updates).

## Arms and fit

| Arm | Columns added to DUNCAN-2's player ridge (pop_synergy `fit`) |
|---|---|
| base | none |
| fam | offense familiarity, defense familiarity (2 columns, own penalty lam_s ∈ {3e4, 3e5, 1e6, 3e6}) |

Blocks: every 3rd ms_bench block (as pop_synergy). lam_s chosen on 2020-21 and 2021-22 blocks; 2022-23 onward
scored with that choice fixed.

## Comparison (fixed now)

Metric: possession-weighted SSE of points per 100 on test stint rows, fam vs base, % SSE gain, 95% CI by
resampling games (2,000, seed 0). **"Familiarity predicts success beyond ratings"** if the chosen arm's test CI
lower bound > 0. Secondary: rows with a player who changed team in the last 120 days (movers), per season, and
the fitted coefficients (expected sign: positive on offense, negative on points allowed).

## Limitations

- Familiarity is confounded with coaches' choices: good units get more time together, and the ratings only
  partly absorb that; a positive result is predictive, not causal.
- One summary of familiarity (mean pair log time); other forms (whole-unit minutes, recency) not tested.
