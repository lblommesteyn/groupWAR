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

## Results (`pop_familiar.py` on the PC, 2026-11-30; results/pop/familiar.json; run once)

12 blocks (every 3rd), 486,651 stint rows. Tuning (2020-21, 2021-22) chose lam_s = 3e4, the lightest penalty in the
grid (grid not extended). Test 2022-23 to 2025-26 blocks, 1,257 games.

| Test | SSE gain vs base | 95% CI |
|---|---|---|
| All rows (chosen 3e4) | **+0.024%** | +0.010 .. +0.038 |
| Movers (chosen arm) | +0.027% | −0.004 .. +0.059 |
| By season 2023 / 2024 / 2025 / 2026 | +0.044 / +0.033 / +0.024 / −0.007 | 2026 CI −0.030 .. +0.014 |

Every heavier-penalty arm also clears zero on all test rows. Pre-registered decision: **familiarity predicts lineup
success beyond the player ratings.**

Size: offense coefficient +0.97 points per 100 per unit of familiarity (range across blocks +0.75 .. +1.16, positive in
all 12); defense −0.12 (points allowed; sign flips between blocks, −0.41 .. +0.22). Possession-weighted familiarity
quartiles 1.58 / 2.32 / 3.00 (10th–90th percentile 0.93–3.51), so an established unit (90th) vs a thrown-together one
(10th) is worth about **+2.5 points per 100 on offense**, nothing clear on defense. For scale, the skill-synergy terms
(AUDIT S1) gave +0.015% SSE on the full harness; familiarity is of the same order.

**Correction to the protocol's "Why":** it says skill-based synergies "did not help"; AUDIT S1 records them as
real but small (+0.015%). The comparison above uses the S1 figure.

**Reading and caveats.**
- Real but small in variance terms (stint outcomes are mostly noise), and the offense effect is consistent across
  blocks. It is the first group-level variable here that adds something on top of individual ratings in this form.
- **Main confound, not tested:** unfamiliar units are over-represented in garbage time and end-of-bench minutes, where
  effort and opponent context differ in ways player ratings do not capture. A garbage-time exclusion (stints with
  |margin| ≥ 20 in the 4th quarter) is the obvious check before reading this as "chemistry".
- Weaker in the latest season (2026, CI includes 0); 2027 blocks were not in the every-3rd sample.
- Predictive, not causal (coaches choose who plays together).

## Follow-up: garbage-time check (protocol, recorded 2026-11-30 after the result above, before running it)

Question: is the familiarity effect just thrown-together units playing in garbage time?
- **Garbage-time row:** stint starts in the 4th quarter or overtime (t0 ≥ 2,160 s) with |score margin| ≥ 20 at the
  stint start. Secondary, broader definition: second half (t0 ≥ 1,440 s) with |margin| ≥ 15.
- **Re-run:** identical to the run above (same blocks, familiarity still counted from all rows), but garbage rows are
  dropped from both the ridge fit and the scored test rows; lam_s re-chosen on 2020-21/2021-22 by the same rule.
- **Descriptive:** share of possessions that are garbage time, by familiarity quartile.
- **Decision:** the familiarity effect "survives garbage-time exclusion" if the chosen arm's test CI lower bound > 0
  under the primary definition. Report the offense coefficient alongside; if it falls by more than half, say so
  even if the CI clears zero.

### Garbage-time results (`pop_familiar.py 3 g20` / `3 h15` on the PC, 2026-11-30; results/pop/familiar_{g20,h15}.json; run once)

Garbage time is concentrated in unfamiliar units: 4th-quarter/OT stints at |margin| ≥ 20 are 5.0% of all
possessions but 12.2% of the least-familiar quartile's possessions vs 1.4% of the most-familiar quartile's
(broad definition: 14.7% overall; 23.2% vs 10.5%). Excluding it changes nothing material:

| Test (chosen lam_s 3e4 in both) | SSE gain | 95% CI | Offense coef (pts/100 per unit) | Defense coef |
|---|---|---|---|---|
| All rows (above) | +0.024% | +0.010 .. +0.038 | +0.97 | −0.12 |
| Primary exclusion (4th/OT, ≥ 20) | **+0.025%** | +0.011 .. +0.039 | +0.96 (+0.75 .. +1.16 across blocks) | −0.18 |
| Broad exclusion (2nd half, ≥ 15) | +0.024% | +0.009 .. +0.040 | +0.97 (+0.78 .. +1.30) | −0.25 |

Per season (primary): 2023 +0.039, 2024 +0.038, 2025 +0.022, 2026 +0.001 (CI −0.023 .. +0.024). Movers +0.028
(CI −0.003 .. +0.060).

Pre-registered decision: **the familiarity effect survives garbage-time exclusion**; the offense coefficient is
unchanged (not halved). Without garbage time the defense coefficient moves toward the expected sign (familiar units
allow fewer points), but it is still unstable across blocks. Remaining caveats: coaches choose who plays together
(not causal), and the effect is absent in the latest season tested (2025-26).
