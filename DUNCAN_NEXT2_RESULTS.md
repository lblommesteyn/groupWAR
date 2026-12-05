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
