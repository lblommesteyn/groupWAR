# DUNCAN next: results

Results for the items pre-registered in `DUNCAN_NEXT.md` (commit 2e5eb53). Negative results are kept.

## S1–S3 interim report (2026-12-04, live games 2026-11-27 to 2026-12-03)

Interim only. Nothing here is a decision metric, and none of it changes duncan-2. The pre-registered verdict is
still log loss at season end (court-live `HOLDOUT.md`). The S1 and S3 results that count are the ones computed at that
same season-end date. Code: `live_signal.py`. Numbers: `results/live_signal/s123.json`. Every CI comes from a
paired game bootstrap: 2,000 draws, seed 0, 95%.

### S1. Stint level

**Frozen maps.** Each model got its own linear map from ratings to points per 100. The inputs are an intercept, a
home flag, the sum of the five offensive ratings and the sum of the five defensive ratings. The maps were fit on
12,548 stint sides: 209 games played 2026-10-28 to 2026-11-26, about 40,400 possessions. They were frozen in
`results/live_signal/maps.json` (sha256 `2db4ff01…`), committed and pushed as 0a3db65 before any live stint was
scored. The ratings used for the fit:

- **DUNCAN:** duncan-2 refit at every game day in the window. The cutoff is that day, so only earlier games are used,
  with the `live_forecast.py` algorithm (spm_lpit_h, λ 3000, 0.5 mover pull). Players with no stint before the cutoff
  get 0, as in the live forecasts. One deviation: DARKO's saved tables start on 2026-11-27, so they cannot supply a
  player's current team for the mover pull. Here the current team is the team of the player's latest stint before
  the cutoff. Check: the refit at 2026-11-25 reproduces the published `court-live/data/ratings/2026-11-25.npz` at
  r 0.99994 (largest difference 0.45).
- **DARKO:** no DARKO tables were saved before 2026-11-27. The point-in-time values come from
  `results/benchmarks/darko_history.json` (the latest row strictly before the day; unrated players get −1). That copy
  has no values after 2026-11-18, so cutoffs from 11-19 to 11-26 use values up to 8 days old. It is also the
  recomputed history described in DARKO_HISTORY.md. Both points affect only DARKO's map, not its live inputs.

| map | intercept | home | offense sum | defense sum |
|---|---|---|---|---|
| DUNCAN | 112.05 | 2.57 | 1.158 | 1.154 |
| DARKO | 113.54 | 2.42 | 1.015 | −1.308 |

**Live scoring.** The live set is 3,037 stint sides from 51 games played 2026-11-27 to 2026-12-03, about 9,700
possessions. Those are all live games in `ms2_stints_2627.pkl`; 4 games scored on the scoreboard have no stints yet.
DUNCAN's ratings come from `court-live/data/ratings/{date}.npz`. 11-28 and 12-01 have no file, so those days use the
latest file published before them (11-27 and 11-30), which are the ratings the cloud backups used. One caveat: the
DUNCAN ratings published from 11-27 to 12-01 only include games through 11-25, as recorded in each forecast's
`ratings_through`. DARKO comes from that day's `data/darko/{date}.json.gz`. The fit window's own stints are never
rescored. Errors are possession-weighted. R² is measured against the live set's mean.

| target | DUNCAN R² | DARKO R² | DUNCAN − DARKO R² (95% CI) | DUNCAN − DARKO MSE (95% CI) |
|---|---|---|---|---|
| points per 100 | 0.00009 | 0.00209 | −0.00200 (−0.00442 to +0.00047) | +9.1 (−2.1 to +20.4) |
| luck-adjusted (`YL`, as `ms_stint_eval`) | −0.00445 | −0.00198 | −0.00247 (−0.00548 to +0.00070) | +6.4 (−1.8 to +14.1) |
| luck-adjusted, point-in-time at each game date (sensitivity) | −0.00422 | −0.00178 | −0.00244 (−0.00545 to +0.00072) | +6.4 (−1.9 to +14.0) |

So far DARKO is ahead at the stint level, but every CI includes zero. In the backtest, stint R² was about 0.003, so
51 games are far too few to separate the two models. The luck-adjusted R² values are negative because the maps were
fit to raw points: this sample's luck-adjusted mean sits away from the frozen intercept, and both models pay for that
equally.

### S2. Margin RMSE

Only games that `score.py` counts are used (duncan-2, receipt before tip). The morning and evening runs are reported
separately.

**A data issue that affects the live scoreboard.** The Game Pulse finals that `score.py` reconstructs
(`final()` in `data/stats/{gid}.json.gz`) disagree with ESPN's final scores on 3 of the 55 games:

| game | score.py home-away | ESPN home margin | stint file home-away |
|---|---|---|---|
| 0022600302 MEM v LAL | 88–91 | −8 | 95–103 |
| 0022600309 POR v NOP | 63–72 | +3 | 112–108 |
| 0022600337 MIA v WAS | 123–121 | +4 | (no stints yet) |

For 0022600309 the scoreboard has the wrong winner: Portland won. The table below uses ESPN's final margins as the
primary truth. The figures from score.py's own finals follow it. Nothing in court-live was changed.

| run | games | DUNCAN | DARKO | DUNCAN − DARKO (95% CI) | DUNCAN inj | DARKO inj | inj difference (95% CI) |
|---|---|---|---|---|---|---|---|
| morning | 55 | 12.80 | 12.64 | +0.17 (−0.40 to +0.78) | 12.68 | 12.74 | −0.07 (−0.62 to +0.52) |
| evening | 50 | 12.68 | 12.51 | +0.17 (−0.46 to +0.81) | 12.50 | 12.65 | −0.15 (−0.78 to +0.48) |

With score.py's finals: morning +0.20 (−0.39 to +0.81), inj −0.04 (−0.61 to +0.55); evening +0.22 (−0.41 to +0.87),
inj −0.08 (−0.72 to +0.56). Either way the two models are statistically level. DARKO is slightly better on raw
margins and DUNCAN is slightly better once the injury report is applied.

### S3. Market benchmark

DraftKings closing spreads come from ESPN's public JSON. `court-edge/fetch_odds.py` was extended to 2026-12-03 and
found a close for all 55 counted games. The market margin is the negative of the home closing spread. Final margins
are ESPN's.

| run | model | RMSE | RMSE − market (95% CI) | β in final − market = β(model − market) (95% CI) | corr(model, market) |
|---|---|---|---|---|---|
| morning (market 12.24) | DUNCAN | 12.80 | +0.57 (−0.47 to +1.53) | −0.21 (−1.50 to +1.09) | 0.896 |
| | DARKO | 12.64 | +0.40 (−0.80 to +1.64) | +0.21 (−0.72 to +1.17) | 0.878 |
| | DUNCAN inj | 12.68 | +0.44 (−0.53 to +1.37) | −0.16 (−1.54 to +1.31) | 0.923 |
| | DARKO inj | 12.74 | +0.50 (−0.70 to +1.72) | +0.13 (−0.82 to +1.03) | 0.896 |
| evening (market 12.17) | DUNCAN | 12.68 | +0.51 (−0.55 to +1.59) | −0.09 (−1.42 to +1.16) | 0.894 |
| | DARKO | 12.51 | +0.34 (−0.95 to +1.72) | +0.27 (−0.68 to +1.20) | 0.875 |
| | DUNCAN inj | 12.50 | +0.34 (−0.53 to +1.24) | −0.10 (−1.53 to +1.50) | 0.934 |
| | DARKO inj | 12.65 | +0.48 (−0.65 to +1.67) | +0.13 (−0.79 to +1.00) | 0.904 |

Part (c), DUNCAN − DARKO in (a), covers the same games and finals as S2: morning +0.17 (−0.40 to +0.78), evening
+0.17 (−0.46 to +0.81). Both models do slightly worse than the closing line, and no β is distinguishable from 0, so
neither model has yet shown information the close lacks. With score.py's finals the market RMSE is 12.53 (morning)
and 12.49 (evening). The β values move by less than 0.1 and every conclusion is unchanged.
