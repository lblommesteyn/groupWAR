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
