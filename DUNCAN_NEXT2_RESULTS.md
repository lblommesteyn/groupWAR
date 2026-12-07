# DUNCAN next, round 2: results

> **Audit note (2026-12-07, AUDIT.md):** the realised-stint harness added b0 × (home − away possessions) to DUNCAN margins only. Without it, or scored pregame, duncan2 beats DARKO (−0.0044 to −0.0049 log loss) and most realised gains shrink (NEXT3-C1 −0.0037 → −0.0007 pregame, CI includes 0). Verdicts marked not robust in AUDIT.md (block-clustered CI or Holm across 42 arms): W4, M1a, A1, N1, W2.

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

## N3. Nonlinear box prior — does not improve (N3a level, N3b worse)

Code: `next2_n3.py`. Frozen: `results/next2/n3_frozen.json` (commit b863cb4). Test summary: `results/next2/n3_test.json`.

Only the SPM prior's map from box features to the RAPM target changes. Everything else is duncan2: the half-luck
target, λ 3000 and the 0.5 mover pull. The parts of `ms_spm._spm_prior` that stay the same:

- The RAPM target: a plain ridge at λ 3000 on all rows before the cutoff.
- The 15 box features, the player set (more than 50 decayed minutes) and the weights (min(decayed minutes, 3000)).
- The fill for players outside the set.
- One model for offense o and one for defense −d.

The two arms:

- **N3a:** a linear ridge on the standardised box features plus the 6 pairwise products of usage, true shooting,
  assist rate and minutes per game, with α from {1, 10, 100}.
- **N3b:** histogram gradient boosting on the standardised box features. The settings are fixed: max depth 3, 200
  iterations, learning rate 0.05, minutes-weighted.

Implementation choices the protocol leaves open:

- Usage is FGA + 0.44 FTA + TOV per 36 and assist rate is AST per 36, both from `box_features`, as in round 1's M2u.
- The products are formed from the standardised features and then standardised again.
- For N3b: `early_stopping=False` (the sklearn default would switch it on for large samples), `random_state=0` and
  the sklearn defaults for everything else. The sample weights are the linear prior's minute weights.
- Check: with the original linear map, the code reproduces duncan2 exactly (largest |Δp| 0 on the first tuning
  block).

**Tuning (15 blocks, 1,853 games).** Every variant was worse than duncan2 (0.62512):

| arm | log loss | Δ vs duncan2 (95% CI) | stint R² (duncan2 0.00504) |
|---|---|---|---|
| N3a α=1 | 0.62575 | +0.00063 (−0.00007 to +0.00140) | 0.00499 |
| N3a α=10 | 0.62567 | +0.00055 (−0.00014 to +0.00129) | 0.00499 |
| N3a α=100 | 0.62539 | +0.00028 (−0.00036 to +0.00095) | 0.00501 |
| N3b | 0.62854 | +0.00343 (+0.00145 to +0.00527) | 0.00481 |

**Frozen α = 100 for N3a.** N3b has no free parameter.

**Test blocks (4,204 games).** Differences are arm − duncan2:

| arm | log loss | Δ log loss (95% CI) | Δ stint R² (95% CI) | Δ margin RMSE (95% CI) | Δ log loss vs darko_cal (95% CI) |
|---|---|---|---|---|---|
| N3a α=100 | 0.61507 | +0.00013 (−0.00027 to +0.00059) | −0.000020 (−0.000057 to +0.000014) | −0.002 (−0.009 to +0.006) | +0.0040 (−0.0019 to +0.0095) |
| N3b | 0.61619 | +0.00126 (+0.00016 to +0.00230) | −0.00031 (−0.00039 to −0.00022) | +0.035 (+0.016 to +0.053) | +0.0051 (−0.0008 to +0.0107) |

Per season (2022-23, 2023-24, 2024-25, 2025-26), arm − duncan2:

- N3a: +0.0002, +0.0000, −0.0000, +0.0003.
- N3b: +0.0020, +0.0018, +0.0006, +0.0007.

**Star bias diagnostic.** As in round 1, this is the mean of (ours net − DARKO net) over the 50 players with the most
decayed minutes at b0, averaged over blocks, in raw points per 100. The table also gives the same quantity for the
prior alone, before any plus-minus update, and the correlation of each arm's prior with duncan2's prior (over all
players, offense and defense stacked).

| | final ratings, test blocks | prior only, test blocks | final ratings, tuning blocks | prior only, tuning blocks | corr with duncan2 prior (test) |
|---|---|---|---|---|---|
| duncan2 | +0.35 | −0.56 | +0.21 | −0.68 | 1 |
| N3a α=100 | +0.36 | −0.51 | +0.24 | −0.61 | 0.974 |
| N3b | +0.42 | −0.28 | +0.30 | −0.39 | 0.836 |

The linear prior rates heavy-minute players below DARKO; the plus-minus update then lifts them above DARKO. A
nonlinear map moves the prior for stars up, by half a point with boosting. That carries through to the final ratings
and widens the gap to DARKO. It does not help any game or stint metric. Boosting fits the RAPM target more flexibly but
predicts held-out stints worse: its stint R² loss is significant and its tuning-block loss was already significant.

**Verdict:** neither arm improves. N3a is level with duncan2 (the primary CI includes 0). N3b is significantly worse
on log loss, stint R² and margin RMSE. These are negative results.

## N1. Per-stat memory

Each box stat in the prior gets its own half-life and league shrinkage K (minutes), instead of one 365-day half-life.
Grid per stat: half-life {30, 60, 120, 240, 480} days × K {50, 150, 400, 1000}. Search: coordinate descent over the
stats in `ms_spm.BOX` order, all 20 pairs per stat, starting from `comp_params.json`, at most 3 sweeps, on the tuning
blocks (`next2_n1.py`; frozen in ed9de9d before any test block).

**Tuning blocks (1,853 games).** Start point 0.62390, frozen 0.62244, duncan2 0.62512: −0.00268 (−0.00395 to
−0.00142). This is after up to 660 evaluations on the same blocks, so the tuning gain is optimistic.

**Frozen (half-life days, K):** pts (60, 1000), fga (30, 400), fg3a (30, 1000), fta (60, 50), oreb (480, 1000),
dreb (30, 50), ast (60, 50), stl (60, 1000), blk (60, 1000), tov (60, 50), pf (480, 150). Every stat but offensive
rebounds and fouls gets a much shorter memory than 365 days; the noisy ones (points, threes, steals, blocks) get heavy
shrinkage to compensate.

**Test blocks (4,204 games).** Differences are N1 − duncan2:

| | N1 | duncan2 | darko_cal | Δ vs duncan2 (95% CI) | Δ vs darko_cal (95% CI) |
|---|---|---|---|---|---|
| log loss | 0.61395 | 0.61494 | 0.61111 | −0.00099 (−0.00181 to −0.00013) | +0.0028 (−0.0029 to +0.0084) |
| stint R² | 0.006957 | 0.007013 | 0.006214 | −0.000056 (−0.000124 to +0.000013) | +0.00074 (+0.00038 to +0.00112) |
| margin RMSE | 14.079 | 14.089 | 14.253 | −0.010 (−0.024 to +0.004) | −0.174 (−0.267 to −0.088) |

Per season (2022-23, 2023-24, 2024-25, 2025-26), N1 − duncan2: +0.0004, −0.0008, −0.0016, −0.0018.

**Verdict:** improves under the protocol rule. The log-loss CI is entirely below 0 and the stint R² change is not
significantly negative. The gain is small: about a third of the tuning gain survives, it is one seventh of the 50/50
DUNCAN–DARKO blend's gain, and N1 still trails darko_cal on log loss (not significantly). It is consistent with the
earlier ABLATE.md result (−0.0016 in 5 of 6 seasons on a different reference). N1 is a candidate shadow version
under the `DUNCAN_NEXT.md` rules; nothing is registered until the user decides.

## N2. Age-dependent drift

Players under 24 at the cutoff get a recency half-life of 365·h days on their plus-minus rows and box features
(`next2_n2.py`). Frozen in 99d85b5 before any test block.

**Solver deviation (recorded before the test blocks).** A row is shared by ten players with different half-lives, so
N2 solves the ridge's estimating equations with a dense solver. At h = 1 this should reproduce duncan2, but it
differed by up to 1.45e-3 in win probability on the first tuning block. `n2_solver_check.py` shows why: duncan2's
lsqr (atol/btol 1e-7) stops early. Run to 1e-12, lsqr agrees with the dense solve to 4e-8, while the 1e-7 run is
1.45e-3 away. So N2 is the more exact solve. The test therefore also saves duncan2 solved exactly by the same dense
solver (`n2_exact_ref`) as a secondary reference; the primary comparison is still against duncan2 as registered.

**Tuning blocks (1,853 games).** duncan2 0.62512.

| h | log loss | Δ vs duncan2 (95% CI) |
|---|---|---|
| 0.33 | 0.62219 | −0.00293 (−0.00431 to −0.00162) |
| 0.5 | 0.62291 | −0.00220 (−0.00309 to −0.00135) |
| 0.75 | 0.62404 | −0.00107 (−0.00147 to −0.00070) |

**Frozen h = 0.33** (young half-life 120 days).

**Test blocks (4,204 games).** Differences are N2 − reference:

| reference | Δ log loss (95% CI) | Δ stint R² (95% CI) | Δ margin RMSE (95% CI) |
|---|---|---|---|
| duncan2 (primary) | −0.00037 (−0.00129 to +0.00059) | −0.000024 (−0.000106 to +0.000056) | −0.007 (−0.023 to +0.010) |
| duncan2, exact solve | −0.00036 (−0.00128 to +0.00061) | −0.000023 (−0.000103 to +0.000055) | −0.006 (−0.023 to +0.011) |
| darko_cal | +0.0035 (−0.0023 to +0.0090) | +0.00078 (+0.00040 to +0.00114) | −0.170 (−0.262 to −0.081) |

Per season (2022-23 to 2025-26), N2 − duncan2: +0.0009, −0.0017, −0.0004, −0.0002.

**Drift diagnostic** (points per 100 per side, possession-weighted over players on court in the test block, mean over
blocks). "Realised" is how much young players beat their month-old duncan2 rating in the test block's stints.

| | tuning blocks (2020-22) | test blocks (2022-26) |
|---|---|---|
| realised young drift | −1.58 | −0.02 |
| duncan2's monthly change, young / older | +0.03 / +0.05 | +0.05 / +0.02 |
| N2's monthly change, young / older | +0.05 / +0.05 | +0.06 / +0.03 |
| drift left unexplained, duncan2 / N2 | −1.51 / −1.56 | −0.04 / −0.09 |

The tuning seasons' young-player drift is driven by a few small late-season blocks (one or a few young players,
realised around −10). In the test seasons there is essentially no young drift for a faster memory to catch, and N2's
faster memory mostly adds noise. The solver difference is not what separates the arms: the exact-solve reference
gives the same answer.

**Verdict:** does not improve (primary CI includes 0). Negative result.

## N5. Mechanism-decomposed ratings

Separate offense and defense ridge ratings for six possession mechanisms (turnovers, free-throw points, rim makes,
three-point makes, other two-point makes, offensive rebound rate), each with its own SPM prior and lambda, composed
to points per 100 by a linear map fit on pre-cutoff rows (`next2_n5.py`). N5 replaces duncan2; N5h is duncan2 +
0.5 (N5 − duncan2), with no free parameter. Frozen in 1dfc514 before any test block.

**Tuning blocks (1,853 games).** duncan2 0.62512. Every one of the 4^6 = 4,096 lambda combinations was scored.

| | log loss |
|---|---|
| N5, best combination (frozen) | 0.61913 |
| N5h, same lambdas | 0.62063 |
| N5, every lambda 3000 (no search) | 0.62302 |
| N5h, every lambda 3000 | 0.62353 |
| N5, worst combination | 0.64335 |

**Frozen lambdas:** turnovers 10000, free throws 300, rim 10000, threes 3000, other twos 3000, offensive rebounds
10000.

**Test blocks (4,204 games).** Differences are arm − duncan2:

| arm | log loss | Δ log loss (95% CI) | Δ stint R² (95% CI) | Δ margin RMSE (95% CI) | Δ log loss vs darko_cal (95% CI) |
|---|---|---|---|---|---|
| N5 | 0.61400 | −0.00094 (−0.00311 to +0.00117) | −0.00034 (−0.00055 to −0.00013) | +0.023 (−0.015 to +0.061) | +0.0029 (−0.0026 to +0.0082) |
| N5h | 0.61380 | −0.00114 (−0.00235 to +0.00006) | −0.000040 (−0.000164 to +0.000081) | −0.000 (−0.021 to +0.021) | +0.0027 (−0.0028 to +0.0080) |

Per season (2022-23 to 2025-26), arm − duncan2:

- N5: +0.0016, −0.0041, −0.0027, +0.0016.
- N5h: +0.0004, −0.0031, −0.0020, +0.0003.

**Composition map** (mean over test blocks, points per 100 per unit of each mechanism's rate): free throws 98,
rim makes 347, threes 376, other twos 240, turnovers −5, offensive rebounds +11. Accounting weights would be
100 / 200 / 300 / 200. The shot terms get extra weight because the shrunken mechanism ratings understate real
differences, and the map scales them back up.

**Verdict:** neither arm improves. N5's log-loss CI includes 0, and its stint R² is significantly worse: splitting
the target six ways makes each part noisier on stints. N5h is a near miss (upper CI +0.00006). It helps in 2023-24
and 2024-25 and is flat in the other two seasons. These are negative results. Most of N5's tuning gain came from the
search over 4,096 combinations and did not survive.

## Round 2 summary

| idea | Δ log loss vs duncan2, test (95% CI) | verdict |
|---|---|---|
| N1 per-stat memory | −0.00099 (−0.00181 to −0.00013) | improves (small) |
| N2 age-dependent drift | −0.00037 (−0.00129 to +0.00059) | no |
| N3a pairwise prior | +0.00013 (−0.00027 to +0.00059) | no |
| N3b boosted prior | +0.00126 (+0.00016 to +0.00230) | no (worse) |
| N4 garbage-time weight | −0.00027 (−0.00091 to +0.00034) | no |
| N5 mechanism ratings | −0.00094 (−0.00311 to +0.00117) | no (stint R² worse) |
| N5h half-weight mechanisms | −0.00114 (−0.00235 to +0.00006) | no (near miss) |
| N6 learned blend | −0.0061 (−0.0095 to −0.0025) | improves, but 0.0004 worse than the 50/50 blend |

Among changes to DUNCAN itself, only N1 passes, by a small margin. Against darko_cal every single-model arm still trails on log loss (by
+0.0027 to +0.0035, none significant) and beats it on margin RMSE and stint R². The fixed 50/50 DUNCAN–DARKO
blend (−0.0065 vs duncan2 in round 1) remains far ahead of any change to DUNCAN alone.
