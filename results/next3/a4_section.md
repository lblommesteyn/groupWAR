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
