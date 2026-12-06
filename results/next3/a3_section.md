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
