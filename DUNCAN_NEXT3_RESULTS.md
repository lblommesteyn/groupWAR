# DUNCAN next, round 3: results

> **Audit note (2026-12-07, AUDIT.md):** the realised-stint harness added b0 × (home − away possessions) to DUNCAN margins only. Without it, or scored pregame, duncan2 beats DARKO (−0.0044 to −0.0049 log loss) and most realised gains shrink (NEXT3-C1 −0.0037 → −0.0007 pregame, CI includes 0). Verdicts marked not robust in AUDIT.md (block-clustered CI or Holm across 42 arms): W4, M1a, A1, N1, W2.

Protocol: `DUNCAN_NEXT3.md` (dfd5254), recorded before any of these results. Harness as rounds 1–2: 15 tuning blocks
(2020-21, 2021-22), 29 test blocks (2022-23 to 2025-26, 4,204 games), reference duncan2 (test log loss 0.61494),
darko_cal 0.61111. Every frozen parameter and every no-parameter script was committed and pushed before its test
blocks were computed. Negative results are kept.

## Summary

| item | Δ log loss vs duncan2, test (95% CI) | Δ vs darko_cal | verdict |
|---|---|---|---|
| C1 game-state adjustment | −0.0037 (−0.0049 to −0.0026) | +0.0001 (−0.0052 to +0.0054) | improves |
| W4 average of N1, N4, N5h | −0.0011 (−0.0017 to −0.0006) | +0.0027 | improves |
| W2 rating uncertainty in p | −0.0009 (−0.0016 to −0.0002) | +0.0030 | improves |
| A1 train on game outcomes | −0.0007 (−0.0011 to −0.0003) | +0.0031 | improves (small) |
| W1 pooled calibration (K = 6) | −0.0022 (−0.0057 to +0.0016) | +0.0017 | no |
| A4 archetype pooling | +0.0004 (+0.00004 to +0.0007) | +0.0042 | no (worse) |
| W3 game-specific noise | +0.0022 (+0.00003 to +0.0044) | +0.0060 | no (worse) |
| A3h shared skills, half weight | +0.0031 (+0.0007 to +0.0056) | +0.0069 | no (worse) |
| A3 shared skills | +0.0117 (+0.0071 to +0.0162) | +0.0155 | no (worse) |

C1 is the largest gain of the three rounds: 3.4 times the best earlier rating change, negative in every season, with
stint R² unchanged and margin RMSE 0.07 lower. It brings duncan2 level with DARKO on log loss for the first time while
keeping its lead on margins (−0.23) and stint R². Plus-minus credits a team's score effect (an offense up 10 scores
about 2 fewer points per 100, more late in games) to whoever is on the floor; regulars play more of those minutes, so
duncan2 rated them too low. C1 lifts each team's top five by about 0.17 points per 100. This matches the W0
diagnostic, which found duncan2's loss to DARKO concentrated in games dominated by established players.

The W0 diagnostic also splits the duncan2–DARKO gap of 0.0038 into about 0.0024 of calibration and 0.0014 of ranking,
and shows the 50/50 blend ranks games better than either model alone.

The four improving items change different steps (ratings: C1, A1; margins: W4; margin to probability: W2) and were
each compared with duncan2 alone. Their combination, and C1 blended with DARKO, have not been tested; doing so needs a
new pre-registration (round 4). Under the `DUNCAN_NEXT.md` shadow rules, C1 is the natural first shadow candidate.
Nothing has been registered in court-live.

## W0. Where duncan2 loses to DARKO (diagnostic)

Test blocks, 4,204 games, the saved duncan2 and darko_cal probabilities and their 50/50 blend (`next3_w.py diag`).

| | duncan2 | darko_cal | 50/50 blend |
|---|---|---|---|
| log loss | 0.61494 | 0.61111 | 0.60845 |
| AUC | 0.7148 | 0.7199 | 0.7229 |
| log loss after refitting the logistic map on the test games themselves | 0.60994 | 0.60851 | |
| part due to calibration (difference of the two rows above) | 0.0050 | 0.0026 | |

The log-loss gap to DARKO is 0.0038. About 0.0024 of it is calibration: the margin-to-probability map, fit on each
block's 30 validation days, is further off for duncan2 than for DARKO. The other 0.0014 is ranking: DARKO orders
games slightly better (AUC 0.720 vs 0.715). The blend ranks games better than either model, so the two carry partly
different information; its gain is not only a calibration fix.

The validation-window calibration slopes are noisy for both models: duncan2 mean 0.130, sd 0.040 across blocks (range
0.078 to 0.242), DARKO mean 0.135, sd 0.045. The slope fit on all test games pooled is 0.133 for duncan2.

Gap by game type (mean per-game log loss, duncan2 − darko_cal, and blend − duncan2):

| split | games | duncan2 − DARKO | blend − duncan2 |
|---|---|---|---|
| duncan2 margin 0–3 points | 1,387 | +0.0103 | −0.0095 |
| 3–6 | 1,091 | +0.0021 | −0.0056 |
| 6–10 | 988 | −0.0066 | −0.0016 |
| 10+ | 738 | +0.0082 | −0.0088 |
| low-minute players' share of the game: lowest third (0–11%) | 1,401 | +0.0087 | −0.0103 |
| middle third (11–23%) | 1,401 | +0.0065 | −0.0074 |
| highest third (23–81%) | 1,402 | −0.0037 | −0.0017 |

By month of the season the gap has no steady pattern (month 1 −0.0046, month 3 +0.0151, month 5 +0.0068).

The clearest split is by how much of the game was played by low-minute players (under 1,000 decayed minutes at the
cutoff). duncan2 beats DARKO in games with many of them and loses in games dominated by established players, which is
also where the blend helps most. So DUNCAN's weakness is not new or fringe players; it is the regulars, where DARKO's
longer, smoother history appears to rank teams better.

## W1. Steadier calibration

The logistic map is fit on the validation games plus the test games of the previous K blocks.

Tuning blocks (duncan2 0.62512): K = 0 0.62512 (reproduces duncan2 exactly), K = 1 0.62516, K = 3 0.62170,
K = 6 0.62128. **Frozen K = 6** (73e80ca).

Test blocks: 0.61276, −0.00217 (−0.00566 to +0.00155) vs duncan2; per season +0.0019, −0.0033, −0.0063, −0.0005.
Against darko_cal +0.0017 (−0.0051 to +0.0083).

The same K for DARKO, against DARKO recalibrated by the same code with K = 0: tuning −0.0060 (−0.0100 to −0.0018),
test −0.0003 (−0.0041 to +0.0036).

**Verdict:** does not improve (CI includes 0). The point estimate is the largest of the round, and the pooled map helps
in three of four seasons. The late-season blocks (few games, playoff-adjacent) swing the most, and they drive the
wide interval.

## W2. Rating uncertainty in the probability

`p = Φ((a + β x) / sqrt(1 + c v))`, v the margin's posterior variance from the ridge, scaled by its validation mean.

Tuning blocks (duncan2 0.62512): c = 0 (plain probit) 0.62567, c = 0.5 0.62454, c = 1 0.62399, c = 2 0.62346.
**Frozen c = 2** (73e80ca), the top of the grid; the tuning loss was still falling, so a larger c was not tried.

Test blocks: 0.61408, −0.00086 (−0.00159 to −0.00015) vs duncan2; per season −0.0010, −0.0014, +0.0003, −0.0013.
Against darko_cal +0.0030 (−0.0029 to +0.0086). Ratings are unchanged, so stint R² and margin RMSE are unchanged.

**Verdict:** improves. Games whose margin rests on uncertain ratings are pulled toward 50%. The gain is small and
consistent (three of four seasons).

## W3. Game-specific noise

Heteroscedastic probit with z = expected pace + three-point attempt share. The fitted δ is positive in most test
blocks (0.12 to 0.34 in 2022-23: faster, more three-heavy games are noisier, as expected).

Tuning 0.62811 (+0.0030 vs duncan2). Test 0.61712, +0.00218 (+0.00003 to +0.00440); worse in every season.

**Verdict:** does not improve; significantly worse. The direction of δ is right, but the extra parameter, fit on
earlier blocks' games, costs more than it gains.

## W4. Average of the near-misses

Equal-weight average of the N1, N4 and N5h raw margins, harness calibration. Test blocks only (N5h was not saved on
tuning blocks; there is no free parameter).

Test blocks: 0.61382, −0.00111 (−0.00165 to −0.00057) vs duncan2; per season −0.0001, −0.0018, −0.0020, −0.0004.
Against darko_cal +0.0027 (−0.0029 to +0.0081).

**Verdict:** improves, by slightly more than N1 alone (−0.00099) and with a tighter interval.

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

## A1. Train on game outcomes too — improves (small)

duncan2's raw ratings are refit at each cutoff by minimising the duncan2 ridge objective divided by s², plus κ times
the recency-weighted game log loss of σ(a + β·M_g), jointly in the ratings, the two intercepts and (a, β)
(`next3_a1.py`). M_g is the game's raw margin from its realised stints (possessions × predicted points per 100,
home minus away), which is linear in the ratings. Prior, lambda 3000, recency weights and the 0.5 mover pull (applied
after the fit) are as duncan2. The internal (a, β) are discarded; each block's calibration is fit on its validation
games as usual. Frozen in a583aab before any test block.

### Choices recorded before the test blocks

- Scaling. The protocol divides the squared-error term by s² but leaves lam |θ − m|² outside, and also requires
  κ = 0 to reproduce duncan2. Both can hold only if the whole duncan2 objective (squared error plus ridge penalty) is
  divided by s². That is what was run.
- Units of κ. s² is the mean over all stint rows before the cutoff of w·e² at the duncan2 solution at that cutoff.
  So an average row counts 1, and a game of recency weight 1 counts κ times its log loss. Game weights are
  0.5^(age/365) with no possession factor. Every game with stint rows before the cutoff is included.
- Solver. scipy L-BFGS-B with analytic gradients, started from duncan2's own solution (its lsqr θ and b), with
  (a, β) started from a weighted logistic fit on duncan2's margins. The ratings are reparametrised by the Cholesky
  factor of the ridge Hessian, a fixed linear change of variables that leaves the minimiser unchanged. Every solve
  converged; the mean was 9 to 12 iterations.
- Reference. duncan2's lsqr is only accurate to about 1e-3 in p, so κ = 0 solved tightly (`a1_k0`) is also saved
  as a secondary reference. It was not a candidate in the tuning grid.

### Sanity check (first tuning block, 2021-01-21, before tuning)

| check | result |
|---|---|
| exact dense duncan2 vs lsqr at 1e-12 | max abs Δθ 4.9e-7 |
| duncan2 lsqr (1e-7) vs exact | max abs Δθ 1.8e-2 |
| κ = 0 L-BFGS from duncan2's lsqr solution vs exact | max abs Δθ 3e-17 (2 iterations) |
| objective: algebraic form vs direct sparse evaluation, κ = 0.25 to 16 | equal to 9 significant digits |
| analytic vs finite-difference directional gradient | agree to about 1e-8 relative |
| κ = 0 arm vs saved duncan2 p | max abs Δp 1.5e-3 (duncan2's own lsqr error) |

### Tuning blocks (2020-21 and 2021-22, 15 blocks, 1,853 games)

duncan2 0.62512. Differences are arm − duncan2.

| κ | log loss | Δ log loss (95% CI) | Δ stint R² | margin RMSE | rms rating change (net, pts/100) |
|---|---|---|---|---|---|
| 0 (exact duncan2, not a candidate) | 0.62510 | −0.00002 (−0.00015 to +0.00012) | +0.000007 | 13.931 | 0 |
| 0.25 | 0.62483 | −0.00029 (−0.00081 to +0.00021) | +0.000009 | 13.926 | 0.02 |
| 1 | 0.62459 | −0.00052 (−0.00231 to +0.00111) | −0.000010 | 13.917 | 0.09 |
| 4 | 0.62763 | +0.00251 (−0.00268 to +0.00719) | −0.00032 | 13.941 | 0.33 |
| 16 | 0.64393 | +0.01882 (+0.00854 to +0.02891) | −0.00209 | 14.177 | 1.0 |

Per tuning season (2020-21, 2021-22), arm − duncan2: κ 0.25 −0.0007, +0.0000; κ 1 −0.0022, +0.0009; κ 4 −0.0023,
+0.0067; κ 16 +0.0124, +0.0245.

Frozen κ = 1. The tuning margin over κ = 0.25 is small (0.00024) and both tuning CIs include 0. With κ ≥ 4 the
game term pulls the ratings far enough to hurt the stints and the games; the internal β roughly doubles (0.14 to
about 0.3 at κ 16).

### Test blocks (2022-23 to 2025-26, 29 blocks, 4,204 games)

Log loss A1 0.61424, duncan2 0.61494, darko_cal 0.61111. Differences are A1 − reference:

| reference | Δ log loss (95% CI) | Δ stint R² (95% CI) | Δ margin RMSE (95% CI) |
|---|---|---|---|
| duncan2 (primary) | −0.00070 (−0.00110 to −0.00031) | +0.0000086 (−0.0000100 to +0.0000273) | −0.018 (−0.025 to −0.012) |
| duncan2, exact solve (`a1_k0`) | −0.00070 (−0.00110 to −0.00032) | +0.0000100 (−0.0000081 to +0.0000280) | −0.018 (−0.025 to −0.012) |
| darko_cal | +0.0031 (−0.0026 to +0.0087) | +0.00081 (+0.00044 to +0.00118) | −0.182 (−0.273 to −0.093) |

Stint R²: A1 0.0070221, duncan2 0.0070134. Margin RMSE: A1 14.071, duncan2 14.089, darko_cal 14.253.
The exact-solve reference matches duncan2 (Δ log loss +0.0000001, −0.00009 to +0.00009), so the gain is not a
solver artefact.

Per season:

| season | games | blocks | A1 | duncan2 | darko_cal | A1 − duncan2 | blocks where A1 is better |
|---|---|---|---|---|---|---|---|
| 2022-23 | 970 | 7 | 0.64189 | 0.64192 | 0.63852 | −0.0000 | 3 of 7 |
| 2023-24 | 1,081 | 7 | 0.60234 | 0.60361 | 0.59601 | −0.0013 | 6 of 7 |
| 2024-25 | 1,074 | 8 | 0.61477 | 0.61577 | 0.60982 | −0.0010 | 7 of 8 |
| 2025-26 | 1,079 | 7 | 0.60076 | 0.60120 | 0.60289 | −0.0004 | 4 of 7 |

A1 − darko_cal per season: +0.0034, +0.0063, +0.0050, −0.0021.

### Diagnostics (mean over blocks, fit at b0)

| | tuning blocks | test blocks |
|---|---|---|
| rms net rating change vs exact duncan2, players on court in the test block (pts/100) | 0.095 | 0.042 |
| internal β, A1 / duncan2's own logistic fit | 0.160 / 0.147 | 0.152 / 0.149 |
| in-sample weighted game log loss before the cutoff, A1 / duncan2 | 0.6058 / 0.6181 | 0.5986 / 0.6026 |
| s² (mean row w·e²) | 7,551 | 3,435 |
| L-BFGS iterations at b0 | 11.7 | 9.4 |

The rating changes are small: about 0.04 points per 100 net on the test blocks. The effective strength of a fixed κ
also falls over time. s² is a mean over all rows, and as the history grows, more old, decayed rows lower it, so one
game counts for less relative to the stint term (the rating change halves from the tuning to the test seasons). The
gain is consistent across 2023-24 to 2025-26, but it is about a tenth of the 50/50 DUNCAN–DARKO blend's gain
(−0.0065), and A1 stays above darko_cal in log loss.

### Verdict

Improves. The primary CI is entirely below 0 (−0.00110 to −0.00031) and the stint R² change is not significantly
negative (−0.0000100 to +0.0000273). The effect is small. Under the `DUNCAN_NEXT.md` shadow rules, A1 can become a
shadow version only after it is registered in court-live HOLDOUT.md; that has not been done here.

## A4. Archetype pooling — does not improve

Code: `next3_a4.py`. Frozen: `results/next3/a4_frozen.json` (commit 4b4dd5d, pushed before any test block). Test
summary: `results/next3/a4_test.json`.

A cell term is added to every player's SPM prior m, which is the prior of the final fit. The plain-RAPM target ridge
is unchanged. At each cutoff (the validation cutoff and b0 separately):

- Players with at least 300 decayed box minutes are clustered by k-means (k = 10) on their box features
  (`box_features` at the cutoff), standardised by those players' mean and sd. Every other player is assigned to the
  nearest centroid, including players with no game before the cutoff, whose features are the league-shrunk defaults.
- Age bands at the cutoff are < 23, 23–27, 28–31 and ≥ 32, plus unknown as a fifth band. Ages come from `bio.parquet`
  at season resolution, as in N2. A cell is cluster × age band, so there are 50 cells.
- Per side (offense o and defense d separately, in raw units) and per player, the residual is r_i = RAPM target −
  box prior. The weight P_i is the player's possessions on that side in all rows before the cutoff, with the ridge's
  recency weights (possessions × 0.5^(age / 365 days)).
- n_c = Σ_cell P_i / 1000. The cell mean is Σ_cell P_i r_i / Σ_cell P_i, and 0 for an empty cell.
- Each player gets m_i += n_c / (n_c + K) × the cell mean, per side.

Implementation choices the protocol leaves open:

- k-means is `sklearn.cluster.KMeans(n_clusters=10, random_state=0, n_init=10)`.
- Possessions are recency-weighted, with the same weights the RAPM target was fit with, rather than raw counts.
- The cell term goes to every player, whatever his minutes.
- The box prior and RAPM target are recomputed in the script exactly as in `ms_spm.Data._spm_prior`. Check: with
  K = 10^18 the code reproduces duncan2, largest |Δp| 5e-8 on the first tuning block.

On average about 40 of the 50 cells are non-empty. The median n_c is 27 on tuning blocks and 35 on test blocks, so at
K = 25 a typical cell keeps about 50–60% of its mean residual. The possession-weighted RMS of the cell term over
players is 0.17 (offense) and 0.16 (defense) points per 100 on test blocks.

Tuning (15 blocks, 1,853 games). All three K were worse than duncan2 (0.62512), and every CI excluded 0:

| K | log loss | Δ vs duncan2 (95% CI) | stint R² (duncan2 0.00504) |
|---|---|---|---|
| 1 | 0.62725 | +0.0021 (+0.0008 to +0.0034) | 0.00491 |
| 5 | 0.62680 | +0.0017 (+0.0006 to +0.0028) | 0.00492 |
| 25 | 0.62612 | +0.0010 (+0.0003 to +0.0017) | 0.00496 |

Frozen K = 25: the weakest pooling in the grid, chosen by the harness criterion even though it is still worse than
none.

Test blocks (4,204 games):

| arm | log loss | Δ vs duncan2 (95% CI) | Δ vs darko_cal (95% CI) | margin RMSE | stint R² |
|---|---|---|---|---|---|
| A4 (K = 25) | 0.61533 | +0.0004 (+0.00004 to +0.0007) | +0.0042 (−0.0016 to +0.0098) | 14.100 | 0.00695 |
| duncan2 | 0.61494 | | | 14.089 | 0.00701 |
| darko_cal | 0.61111 | | | 14.253 | 0.00621 |

Against duncan2, margin RMSE changes by +0.011 (+0.005 to +0.017) and stint R² by −0.00006 (−0.00010 to −0.00003).

Per season, A4 minus duncan2 is −0.0001 (2022-23), +0.0008 (2023-24), +0.0008 (2024-25) and +0.0001 (2025-26).

Verdict: A4 does not improve. The primary CI is entirely above 0, and stint R² is significantly worse. On the tuning
blocks, loss rose steadily with pooling strength: K = 1 worst, then 5, then 25, then no pooling. The box prior is already a ridge on the same features, so the
remaining residual by archetype × age cell is mostly noise. Pulling every player toward it hurts.

## A3. Shared-skill mechanism ratings

N5's six mechanism ratings (turnovers, free-throw points, rim makes, three-point makes, other two-point makes,
offensive rebound rate), with each side's deviations from the mechanism priors limited to rank r: Θ − M = U Vᵀ
(players × 6 = (players × r)(r × 6)), with separate U and V for offense and defense (`next3_a3.py`). Rows, weights,
targets, priors, intercept and home terms, mover pull and the composition map are all as in N5, with N5's frozen
lambdas (turnovers 10000, free throws 300, rim 10000, threes 3000, other twos 3000, offensive rebounds 10000).
A3 replaces duncan2. A3h is duncan2 + 0.5 (A3 − duncan2), with no free parameter. Frozen in da7cc4d before any test
block.

How the lambdas carry over to the factor: the penalty stays N5's penalty on the deviations,
Σ_k lam_k |U v_k|² = Σ_i u_iᵀ (Vᵀ diag(lam) V) u_i. That is a ridge on each player's factor row, with metric
Vᵀ diag(lam) V. The fit alternates exact U steps (both sides and the 12 intercept and home terms jointly) and exact V
steps (per mechanism). It starts from the rank-r SVD of N5's solution and runs 20 iterations. V has no penalty of its
own. Its step minimises the same objective, where the lambda term depends on V only through U v_k. Under this
reading both steps lower the objective and r = 6 is exactly N5. If the V step instead dropped that term, the two
steps would minimise different objectives and r = 6 could not reproduce N5. This reading was recorded in the script
and the frozen json before any test block.

Sanity check (tuning block 1, 2021-01-21): with r = 6, the objective falls from N5's lsqr solution (34983.968) to
34983.889 after one iteration and then stays flat. The difference is N5's solver tolerance. The ratings match N5's
with correlation 0.9997 on the deviations. The largest rating difference is 0.003, against deviations up to 0.05.
Block log loss is 0.63917, against 0.63937 for N5.

Objective trace, block 1 at b0 (N5 = 34983.97):

| r | start (SVD) | iter 1 | iter 2 | iter 5 | iter 10 | iter 20 |
|---|---|---|---|---|---|---|
| 1 | 35159.53 | 35158.76 | 35158.73 | 35158.72 | 35158.72 | 35158.72 |
| 2 | 35073.67 | 35071.62 | 35070.83 | 35070.00 | 35069.81 | 35069.80 |
| 3 | 35029.48 | 35025.47 | 35024.48 | 35024.25 | 35024.25 | 35024.25 |

Tuning blocks (1,853 games). duncan2 0.62512, N5 (frozen lambdas) 0.61913.

| r | A3 log loss | A3h log loss |
|---|---|---|
| 1 | 0.63161 | 0.62381 |
| 2 | 0.62711 | 0.62184 |
| 3 | 0.62884 | 0.62247 |

Frozen rank: r = 2. On the tuning blocks every rank was already worse than both duncan2 and N5.

Test blocks (4,204 games). Differences are arm − duncan2:

| arm | log loss | Δ log loss (95% CI) | Δ stint R² (95% CI) | Δ margin RMSE (95% CI) | Δ log loss vs darko_cal (95% CI) |
|---|---|---|---|---|---|
| A3 | 0.62659 | +0.01165 (+0.00713 to +0.01618) | −0.00096 (−0.00131 to −0.00062) | +0.272 (+0.194 to +0.353) | +0.0155 (+0.0084 to +0.0224) |
| A3h | 0.61804 | +0.00310 (+0.00066 to +0.00559) | −0.000027 (−0.000221 to +0.000165) | +0.075 (+0.031 to +0.119) | +0.0069 (+0.0005 to +0.0131) |

Reference values: duncan2 log loss 0.61494, stint R² 0.00701, margin RMSE 14.089. darko_cal 0.61111, 0.00621,
14.253. A3 stint R² 0.00605, A3h 0.00699.

Per season (2022-23 to 2025-26), arm − duncan2:

- A3: +0.0050, +0.0063, +0.0161, +0.0185.
- A3h: +0.0003, −0.0000, +0.0056, +0.0062.

Against round 2's N5 (secondary, same test games):

| comparison | Δ log loss (95% CI) | Δ stint R² (95% CI) | per season |
|---|---|---|---|
| A3 − N5 | +0.01259 (+0.00835 to +0.01686) | −0.00062 (−0.00090 to −0.00037) | +0.0034, +0.0104, +0.0188, +0.0169 |
| A3h − N5h | +0.00424 (+0.00189 to +0.00658) | +0.000013 (−0.000149 to +0.000159) | −0.0002, +0.0031, +0.0077, +0.0059 |

Factor loadings (unit-norm columns of V, mean over test blocks):

| mechanism | offense 1 | offense 2 | defense 1 | defense 2 |
|---|---|---|---|---|
| turnovers | −0.01 | −0.05 | +0.02 | +0.02 |
| free throws | +1.00 | +0.04 | +1.00 | −0.06 |
| rim makes | +0.02 | −0.53 | +0.02 | +0.75 |
| threes | −0.07 | +0.03 | −0.06 | −0.05 |
| other twos | −0.01 | +0.84 | −0.05 | −0.57 |
| offensive rebounds | +0.04 | −0.07 | +0.04 | +0.32 |

Composition map (mean over test blocks, points per 100 per unit of each mechanism's rate): free throws 95, rim
makes 375, threes 453, other twos 235, turnovers −96, offensive rebounds +30.

The factors follow the size of the raw deviations, not shared skill. Free throws have the smallest lambda (300), so
their deviations are the largest, and they take the whole first factor on both sides. The second factor is a
rim-versus-mid-range split. Three-point ratings and turnovers get almost no loading, so at rank 2 they collapse to
their priors. The composition map partly compensates by scaling threes up, but it cannot restore player differences
that are gone.

Verdict: neither arm improves. A3 is significantly worse than duncan2 on log loss, stint R² and margin RMSE. It is
also worse than N5 and darko_cal, and the gap grows each season. A3h is also significantly worse on log loss
(+0.0031) and margin RMSE, with stint R² unchanged. It is worse than N5h too. Limiting the six mechanism ratings to
two shared factors discards real per-mechanism signal, mainly three-point and turnover skill, rather than reducing
noise. This is a negative result.

## C2. Surprise-absence benchmark

Test-block regular-season games 2022-23 to 2025-26. A surprise absence is a player with at least 24 minutes in each of
his team's previous 3 games (the last within 4 days) who has no minutes in this game and is still with the team. Games
with at least one: 1179 (1557 absences; 71 candidates excluded as moves: 70 whose next appearance was for another team, 1 with a trade or waiver in between). Expected margins use
each team's previous-3-game minutes shares, with and without the absent players, ratings at the block's b0. D is the
predicted cost of the absence (with minus without, toward the team missing the player). Slope is the regression of the
realised shortfall (with-margin minus final margin) on D: 1 means the model values the absent players right, below 1
that it overvalues them, above 1 that it undervalues them. MSE difference is DUNCAN minus DARKO for final margin minus
the without-margin (negative favours DUNCAN), paired game bootstrap, 2,000 draws.

| set | games | DUNCAN slope [95% CI] | DARKO slope [95% CI] | DUNCAN mean D | DARKO mean D | MSE diff [95% CI] |
|---|---|---|---|---|---|---|
| all | 1179 | 1.15 [0.69, 1.63] | 1.01 [0.52, 1.50] | 0.75 | 0.93 | -4.00 [-7.95, -0.06] |
| top 50 by minutes | 459 | 1.50 [0.79, 2.22] | 1.14 [0.40, 1.86] | 1.18 | 1.44 | -6.78 [-13.16, -0.34] |
| placebo (player played) | 1179 | -0.02 [-0.62, 0.55] | -0.14 [-0.74, 0.48] | 0.30 | 0.39 | -7.37 [-11.04, -3.33] |
| season 2023 | 269 | 0.47 [-0.44, 1.42] | 0.32 [-0.58, 1.29] | 0.95 | 1.14 | 5.00 [-3.79, 13.71] |
| season 2024 | 296 | 1.44 [0.51, 2.35] | 1.33 [0.36, 2.28] | 0.69 | 0.89 | -6.84 [-15.50, 1.96] |
| season 2025 | 324 | 1.25 [0.36, 2.13] | 1.60 [0.74, 2.48] | 0.78 | 0.93 | -3.02 [-9.20, 3.55] |
| season 2026 | 290 | 1.53 [0.37, 2.78] | 0.81 [-0.40, 2.00] | 0.59 | 0.78 | -10.57 [-18.84, -2.22] |

| set | DUNCAN MSE without | DARKO MSE without | DUNCAN MSE with | DARKO MSE with | MSE diff, same home edge [95% CI] |
|---|---|---|---|---|---|
| all | 197.00 | 201.00 | 203.23 | 206.58 | -4.09 [-7.98, -0.25] |
| top 50 by minutes | 194.64 | 201.41 | 207.08 | 210.64 | -6.06 [-12.32, 0.25] |
| placebo (player played) | 195.36 | 202.73 | 193.85 | 201.20 | -6.46 [-10.00, -2.80] |
| season 2023 | 181.78 | 176.77 | 184.84 | 179.67 | 0.40 [-7.78, 8.21] |
| season 2024 | 206.31 | 213.15 | 214.15 | 220.67 | -5.88 [-14.21, 2.51] |
| season 2025 | 194.49 | 197.50 | 200.23 | 204.55 | -1.50 [-7.56, 4.85] |
| season 2026 | 204.42 | 214.99 | 212.48 | 219.41 | -9.34 [-17.47, -0.90] |

### Interpretation

Both models value absent players about right on average. The slope of the realised shortfall on the predicted cost is
1.15 for DUNCAN and 1.01 for DARKO, and both 95% intervals (about 0.5 to 1.6) contain 1 and overlap almost entirely,
so this test cannot tell the two apart on how much a missing player matters. The placebo behaves as it should: when
the same kind of player did play, the cost either model would have assigned him does not predict the result (slopes
-0.02 and -0.14, both intervals around 0).

DARKO assigns larger costs to absences (mean 0.93 points against 0.75 for DUNCAN; absent players' mean net rating 1.25
under DARKO, 1.62 under DUNCAN, but DUNCAN's ratings of their replacements are also higher). Neither model overvalues
stars: for absences of top-50-minutes players the slopes are 1.50 (DUNCAN) and 1.14 (DARKO), above 1 for both, with
intervals that still include 1. If anything both models undervalue the loss of a heavy-minutes player, DUNCAN
slightly more, but the evidence for that is weak.

DUNCAN's expected margin after removing the absent players has lower squared error than DARKO's (-4.0, CI -8.0 to
-0.1; -6.8 for top-50 absences, CI -13.2 to -0.3; similar with the same home edge for both models). This is not
specific to absences: on the placebo games DUNCAN's advantage is as large or larger (-7.4), and the season-by-season
differences vary in sign. The gain from accounting for the absence (MSE with minus MSE without) is 6.2 for DUNCAN and
5.6 for DARKO, close to each other. So the lower error is DUNCAN's general margin advantage carried over, not a better
read of missing players. The intercepts (about 0.7 to 0.8 points) appear in the placebo too, so they reflect a general
offset of these share-weighted margins rather than an extra absence effect.

