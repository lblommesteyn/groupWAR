## C1. Game-state adjustment — improves

Code: `next3_c1.py` (commit 5b5fe71, pushed before any block was run). No free parameter, so there is no frozen json;
tuning and test blocks were computed in one run. Test summary: `results/next3/c1_test.json`.

Both ridges of duncan2 (the plain-RAPM target of the SPM prior and the final fit toward the prior) get three stint
covariates, fit jointly with the ratings and the two intercept columns:

- lead: the offense's lead at the stint start, clipped to ±20, divided by 10;
- lead × late: the same, times a flag for a stint starting in the 4th quarter or overtime (t0 ≥ 2,160 s);
- big late lead: |lead| ≥ 15 (before clipping) in the 4th quarter or overtime.

Validation and test predictions set every covariate to 0, so the calibration, the test probabilities, the margins and
the stint SSE all use the ratings at a neutral game state. Everything else is duncan2: λ 3000, the half-strength luck
target, the box prior, the 0.5 mover pull, the block calibration.

Implementation choices the protocol leaves open:

- Stint `score0` is (away, home). Consecutive stints satisfy score0' = score0 + (away points, home points) in 98% of
  pairs. Row k = 0 is the home offense, so its lead is home − away, and the away offense's lead is away − home.
- The covariate rows are rebuilt from the three fixed 2020-26 stint files in the harness's order, with the same skip
  rule (possessions > 0). Row count, H, W and game index are asserted equal to the harness's.
- "Penalty 1 on the same scale as the intercepts" is read as: the coefficients are in the same raw units as the
  intercepts (points per 100 per unit of covariate) and carry a raw penalty 1·c². The intercepts carry λ/SC² = 0.003.
  In lsqr this is a column scale of sqrt(λ), the way the intercepts use SC. At these possession counts the penalty is
  negligible, so the coefficients are effectively unpenalised.
- Check: the same code path with the covariate columns set to 0 reproduces duncan2 exactly (largest |Δp| 0 on all 15
  tuning blocks).

The state covariates are large and stable. Coefficients from the final fit at b0, mean over blocks (sd over blocks),
in points per 100 per unit:

| covariate | test blocks | tuning blocks | RAPM target ridge, test blocks |
|---|---|---|---|
| lead (per 10 points) | −1.94 (0.26) | −2.09 (0.15) | −1.78 |
| lead × 4th quarter or OT | −1.50 (0.13) | −1.71 (0.12) | −1.52 |
| big lead, 4th quarter or OT | +0.09 (0.36) | −0.56 (0.59) | −0.32 |

An offense leading by 10 scores about 1.9 fewer points per 100 than the same players level, and about 3.4 fewer in
the 4th quarter. A trailing offense gains the same amount. The big-late-lead flag adds little beyond the linear terms,
and its sign varies across blocks. The flag covers 8.2% of possessions.

Diagnostic: mean net rating change C1 − duncan2 (pulled ratings at b0, points per 100). Each team's top 5 players by
decayed minutes are compared with the rest of its players (team = the team a player had most offensive possessions
for in the 120 days before b0). Means are unweighted over players and then averaged over blocks.

| | top 5 | rest |
|---|---|---|
| net, test blocks | +0.17 | −0.04 |
| offense, test blocks | +0.09 | −0.02 |
| defense (points allowed), test blocks | −0.09 | +0.02 |
| net, tuning blocks | +0.15 | −0.06 |

Regulars gain and bench players lose a little, on both offense and defense. This fits the mechanism: good teams'
regulars build leads, then play part of their minutes ahead, where the offense scores less and the defense allows
more. duncan2 charges that state effect to the players.

Tuning blocks (15 blocks, 1,853 games; reported, nothing chosen): C1 0.62277 vs duncan2 0.62512, Δ −0.0023 (−0.0044 to
−0.0003). Stint R² was 0.00516 vs 0.00504, Δ +0.00011 (+0.000004 to +0.00022).

Test blocks (4,204 games):

| arm | log loss | Δ vs duncan2 (95% CI) | Δ vs darko_cal (95% CI) | margin RMSE | stint R² |
|---|---|---|---|---|---|
| C1 | 0.61121 | −0.0037 (−0.0049 to −0.0026) | +0.0001 (−0.0052 to +0.0054) | 14.019 | 0.00704 |
| duncan2 | 0.61494 | | | 14.089 | 0.00701 |
| darko_cal | 0.61111 | | | 14.253 | 0.00621 |

Against duncan2, margin RMSE changes by −0.070 (−0.090 to −0.051) and stint R² by +0.00002 (−0.00004 to +0.00009).
Against darko_cal, margin RMSE changes by −0.234 (−0.319 to −0.151) and stint R² by +0.00082 (+0.00045 to +0.00118).

Per season, C1 minus duncan2 is −0.0026 (2022-23), −0.0040 (2023-24), −0.0048 (2024-25) and −0.0033 (2025-26). C1
minus darko_cal is +0.0008, +0.0036, +0.0011 and −0.0050.

Verdict: C1 improves on duncan2. The primary CI is entirely below 0, it is below 0 in all four test seasons and in both
tuning seasons, and the stint R² change is not negative. The gain is 3.4 times the best rating change of rounds 1–2
(−0.0011). It closes almost all of the log-loss gap to darko_cal: C1 is level with DARKO on log loss (+0.0001) and
better on margin RMSE and stint R². By the rules of `DUNCAN_NEXT.md`, C1 can become a shadow version only if it is
registered in court-live HOLDOUT.md before its first forecast. C1 with the 50/50 DARKO blend was not computed (not
registered for this item).

Caveat: duncan2's lsqr (atol/btol 1e-7) stops slightly early (largest |Δp| about 1.5e-3 against an exact solve,
round 2). Adding three columns changes the lsqr path. But solving duncan2 exactly instead (round 2's
`n2_exact_ref`) changes its test log loss by only −0.00001 (−0.00011 to +0.00008). Solver error cannot explain a
−0.0037 gain.
