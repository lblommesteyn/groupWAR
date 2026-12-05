# DUNCAN next, round 2: six model ideas and an interpretability layer — protocol (recorded 2026-12-05, before any of these results)

Same rules as `DUNCAN_NEXT.md` (2e5eb53) unless stated: no game on or after 2026-11-27 is used to fit, tune, select or
calibrate anything; duncan-2, its forecasts, calibration and the season-end verdict are unchanged.

## Harness (identical to round 1)

- `next_common.py` / `next_ref.py`: the 44 `ms_bench` blocks; reference arm `duncan2` (lambda 3000, 0.5 mover pull),
  test log loss 0.61494 on 4,204 games.
- **Tuning blocks** 2020-21 and 2021-22; **test blocks** 2022-23 to 2025-26 (29 blocks). Free parameters are chosen by
  pooled calibrated game log loss on tuning blocks, written to `results/next2/{arm}_frozen.json` and committed and
  pushed before the arm's test blocks are computed.
- **Primary:** pooled calibrated game log loss on test blocks, arm − duncan2, paired game bootstrap (2,000 draws,
  seed 0), 95% CI. **Secondary:** stint R², margin RMSE, arm − darko_cal, per-season differences.
- **Verdict:** *improves* only if the primary CI is entirely below 0 and the stint R² gain is not significantly
  negative. Negative results are kept. No re-tuning after test results.
- An improving arm may become a shadow version only under the shadow rules in `DUNCAN_NEXT.md`, registered in
  court-live HOLDOUT.md before its first forecast.

## Model ideas

**N1. Per-stat memory (DARKO-style components).** The box prior's features use a separate exponential half-life and
league shrinkage per box stat (the `comp` features of `ablate_bench.py`), instead of one 365-day half-life. Half-life
grid per stat as in `ablate_bench.comp_params`, chosen on tuning blocks. Everything else as duncan2.
Prior evidence (ABLATE.md, different reference): −0.0016 (−0.0031, −0.0002) in 5 of 6 seasons.

**N2. Age-dependent drift.** Players under 24 (age at the cutoff from `bio.parquet`; unknown age = no drift) get a
shorter recency half-life on their plus-minus rows and box features: `HL_young = HL · h`, h ∈ {0.33, 0.5, 0.75},
chosen on tuning blocks. Diagnostic: mean rating change per month for players under 24 vs the realised change.

**N3. Nonlinear box prior.** The SPM prior's linear ridge (RAPM target on standardised box features) is replaced by
(N3a) the same ridge plus all pairwise products of usage, true shooting, assist rate and minutes per game, and
(N3b) histogram gradient boosting (max depth 3, 200 iterations, learning rate 0.05, minutes-weighted, fixed).
Free parameter: none for N3b; ridge alpha grid {1, 10, 100} for N3a. Diagnostic: star bias (ours − DARKO for
top-50-minute players), as round 1 (duncan2 +0.35).

**N4. Garbage-time downweighting.** Stint rows that start in the 4th quarter or OT with |margin| ≥ 20 (the g20 flag
of `pop_familiar.garbage_flags`) get weight `w_g` in both the RAPM target for the prior and the final fit,
w_g ∈ {0, 0.25, 0.5}, chosen on tuning blocks.

**N5. Mechanism-decomposed ratings.** Separate ridge ratings (offense and defense per player) for six possession
mechanisms: turnover rate, free-throw points, rim makes, three-point makes, other two-point makes, offensive
rebound rate, each with its own lambda from the grid {300, 1000, 3000, 10000} chosen on tuning blocks, luck handling
as duncan2 for threes and free throws, and the box prior mapped per mechanism by the same SPM recipe. Points per 100
are composed from the mechanism predictions with a linear map fit on pre-cutoff rows. Compared as a full
replacement of duncan2 (N5) and as duncan2 + a fixed 0.5 weight on (N5 − duncan2) (N5h, no free parameter).

**N6. Learned DUNCAN–DARKO blend.** On the logit scale:
`logit p = c0 + c1 · logit p_duncan2 + c2 · logit p_darko`, fit once by maximum likelihood on all tuning-block games
(c frozen), then applied to test blocks. Compared with duncan2 (primary), darko_cal and the fixed 50/50 probability
blend (secondary; round 1: −0.0065 vs duncan2). A learned weight that beats the 50/50 blend with CI below 0 is
reported; if it does not, the 50/50 blend stays the candidate.

## Interpretability layer (descriptive; no model change, no scoring)

Built from duncan2 as it runs live (the daily refit is part of the frozen algorithm, so describing it is not tuning):
1. **Player decomposition:** for each player, final rating (offense, defense) = league prior + box-prior contribution
   by stat group (scoring, efficiency, playmaking, rebounding, defensive stats, minutes) + plus-minus correction +
   mover pull; and the luck adjustment shown as its effect on the plus-minus correction (fit with and without it).
2. **Uncertainty:** approximate posterior SD per player from the ridge (diagonal of the inverse penalised Gram
   matrix, or a game bootstrap of the fit if that is cheaper), shown as intervals.
3. **What changed:** rating change between two daily fits, attributed to the games added.
4. **Game forecast breakdown:** each live forecast margin = home edge + Σ share × rating per player, for DUNCAN and
   DARKO side by side, sorted by contribution to their disagreement.
These change nothing in the model or the forecasts and use no outcome to choose anything.

## Order

N6 and N4 first (cheap), then N1, N3, N2, N5. One heavy PC job at a time. Results in `DUNCAN_NEXT2_RESULTS.md`.
