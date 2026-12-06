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
