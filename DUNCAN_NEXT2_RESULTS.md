# DUNCAN next, round 2: results

Results for the items pre-registered in `DUNCAN_NEXT2.md` (commit 0c803d0). Negative results are kept. The harness is
round 1's (`next_common.py`, `next_ref.py`; see `DUNCAN_NEXT_RESULTS.md`): 15 tuning blocks (2020-21, 2021-22), 29 test
blocks (2022-23 to 2025-26, 4,204 games), reference arm `duncan2` with test log loss 0.61494. Every CI is a paired game
bootstrap, 2,000 draws, seed 0, 95%. Frozen choices are in `results/next2/{arm}_frozen.json`, each committed and pushed
before that arm's test blocks were computed.

## N6. Learned DUNCAN–DARKO blend — improves on duncan2, but does not beat the 50/50 blend

Code: `next2_n6.py`. Frozen: `results/next2/n6_frozen.json` (commit 9e8c5f0). Test summary: `results/next2/n6_test.json`.

The blend is logit p = c0 + c1·logit p_duncan2 + c2·logit p_darko. The two inputs are round 1's calibrated block
probabilities (`results/next/duncan2` and `results/next/darko`, the latter being `darko_cal`). c was fit once by
unpenalised maximum likelihood on all 1,853 tuning-block games.

**Frozen c = (0.025, 0.441, 0.616)**, with asymptotic SEs 0.052, 0.133 and 0.124. The weights sum to 1.06, so the fit
is close to an equal-weight logit average with slightly more weight on DARKO. On the tuning games its log loss was
0.61821. The 50/50 probability blend had 0.61857 there, duncan2 0.62512 and darko_cal 0.62143.

Implementation choices the protocol leaves open:

- Probabilities are clipped to [1e-6, 1 − 1e-6] before the logit.
- For margin RMSE (secondary), the margin prediction is an OLS of the final margin on (1, duncan2 margin prediction,
  DARKO margin prediction), fit on the same tuning games and frozen with c: (0.29, 0.660, 0.417).
- N6 changes no rating, so it has no stint prediction. The verdict's stint R² condition is vacuous, as it was for
  round 1's 50/50 blend.

**Test blocks (4,204 games):**

| arm | log loss | Δ vs duncan2 (95% CI) | Δ vs darko_cal (95% CI) | margin RMSE | Δ margin RMSE vs duncan2 (95% CI) |
|---|---|---|---|---|---|
| N6 | 0.60884 | −0.0061 (−0.0095 to −0.0025) | −0.0023 (−0.0048 to +0.0002) | 14.076 | −0.013 (−0.050 to +0.025) |
| 50/50 probability blend | 0.60845 | −0.0065 (−0.0093 to −0.0036) | −0.0027 (−0.0056 to +0.0002) | — | — |
| duncan2 | 0.61494 | | | 14.089 | |
| darko_cal | 0.61111 | | | 14.253 | |

N6 minus the 50/50 blend is +0.0004 (−0.0007 to +0.0015). N6's margin RMSE is 0.177 below darko_cal's (−0.240 to
−0.116).

Per season, N6 minus duncan2 is −0.0048 (2022-23), −0.0093 (2023-24), −0.0068 (2024-25) and −0.0034 (2025-26). N6
minus the 50/50 blend is positive in all four seasons (+0.0003, +0.00002, +0.0006, +0.0007).

**Verdict:** by the primary rule N6 *improves* on duncan2: the CI is entirely below 0, and the stint condition does not
apply. But the protocol's own comparison goes the other way: the learned weights do not beat the fixed 50/50
probability blend, and are slightly worse in every test season. So the 50/50 blend stays the candidate, and fitting
the weights adds nothing. The live forecasts already publish that blend as `blend_p`.

## N4. Garbage-time downweighting — does not improve

Code: `next2_n4.py`. Frozen: `results/next2/n4_frozen.json` (commit 731cd0c). Test summary: `results/next2/n4_test.json`.

A stint row is flagged when it starts in the 4th quarter or overtime (t0 ≥ 2,160 s) with a score margin of at least 20
at its start. This is the g20 rule of `pop_familiar.garbage_flags`. Flagged rows get weight w_g × (possessions × recency
decay) in both ridge fits of duncan2: the plain-RAPM target of the SPM prior and the final fit toward that prior.
Everything else is unchanged: λ 3000, the half-strength luck target, the box features, the mover pull, and the block
calibration. The flag covers 4.9% of possessions (20,922 of 470,894 stint rows).

Implementation choices the protocol leaves open:

- The flag logic is copied from `pop_familiar.garbage_flags`, which also reads the 2026-27 stint file. The copy reads
  only the three fixed 2020-26 files, which give the same rows in the same order as the harness.
- Garbage-time stints are still predicted and scored: in the calibration games, the test games and the stint SSE.
  Only the fit weights change.
- Check: with w_g = 1 the code reproduces duncan2 exactly (largest |Δp| 0 on the first tuning block).

**Tuning (15 blocks, 1,853 games).** All three weights were slightly better than duncan2 (0.62512), and every CI
included 0:

| w_g | log loss | Δ vs duncan2 (95% CI) | stint R² (duncan2 0.00504) |
|---|---|---|---|
| 0 | 0.62487 | −0.00025 (−0.00176 to +0.00128) | 0.00490 |
| 0.25 | 0.62478 | −0.00033 (−0.00144 to +0.00079) | 0.00495 |
| 0.5 | 0.62481 | −0.00031 (−0.00104 to +0.00043) | 0.00499 |

**Frozen w_g = 0.25.**

**Test blocks (4,204 games).** Differences are N4 − duncan2:

| | value | 95% CI |
|---|---|---|
| log loss | 0.61467 (duncan2 0.61494) | |
| Δ log loss | −0.00027 | −0.00091 to +0.00034 |
| Δ stint R² | −0.000017 | −0.000071 to +0.000034 |
| Δ margin RMSE | −0.015 (14.074 vs 14.089) | −0.027 to −0.003 |
| Δ log loss vs darko_cal | +0.0036 | −0.0022 to +0.0091 |

Per season, N4 − duncan2 is −0.0003 (2022-23), −0.0001 (2023-24), −0.0016 (2024-25) and +0.0010 (2025-26).

Descriptive split: games with any flagged possession in their realised stints (1,392 games) gained 0.0009 in mean
log loss. The other 2,812 games moved by +0.00006.

**Verdict:** N4 does not improve, because the primary CI includes 0. This is a negative result. The margin RMSE gain
(0.015 points, CI below 0) is small and secondary.
