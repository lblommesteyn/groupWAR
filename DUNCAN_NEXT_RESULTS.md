# DUNCAN next: results

> **Audit note (2026-12-07, AUDIT.md):** the realised-stint harness added b0 × (home − away possessions) to DUNCAN margins only. Without it, or scored pregame, duncan2 beats DARKO (−0.0044 to −0.0049 log loss) and most realised gains shrink (NEXT3-C1 −0.0037 → −0.0007 pregame, CI includes 0). Verdicts marked not robust in AUDIT.md (block-clustered CI or Holm across 42 arms): W4, M1a, A1, N1, W2.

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

## M1–M3, M5 backtests (2026-12-04)

Code: `next_common.py` (harness), `next_ref.py` (reference arms), `next_m2.py`, `next_m5.py`, `next_m3.py`,
`next_m1.py`. Per-block outputs: `results/next/{arm}/{b0}.npz`. Frozen choices: `results/next/m{1,2,3,5}_frozen.json`;
each one was committed and pushed before its test blocks were computed. Test summaries: `results/next/m*_test.json`.

**Harness (same for every arm).** These are the 44 `ms_bench` blocks. The 15 tuning blocks are 2020-21 and 2021-22;
the 29 test blocks are 2022-23 to 2025-26, with 4,204 test games. Each block follows `ms_spm`/`ms_duncan2`:

- Ratings are fit at the start of the 30-day validation window.
- A logistic calibration (C = 1e4) is fit on the validation games' realised-stint margins.
- Ratings are refit at b0, and the block's games are predicted from their realised stints.

Only the fixed 2020–26 stint files are loaded, so no game on or after 2026-11-27 enters anything. Metrics:

- **Primary:** pooled calibrated log loss, arm minus reference. The paired game bootstrap uses 2,000 draws with seed 0,
  and the same draws serve every metric.
- **Stint R²:** a linear map from each arm's stint prediction to points per 100, fit on the validation stints, as in
  `ms_duncan2`/`ms_stint_eval`. The bootstrap CI is over the same games.
- **Margin RMSE:** a linear map from the raw margin to the final margin, fit on the validation games. This choice was
  mine; the protocol does not fix it.

**Reference arm `duncan2`.** It is spm_lpit_h at λ 3000 with movers pulled halfway to the box prior. In the backtest
there is no DARKO team table, so a mover follows `trk_bench.py`: the team with the player's most offensive
possessions in the 120 days before the cutoff differs from a team he plays for in the window being predicted (the
validation window for the validation fit, the block for the b0 fit).

Without the pull, the harness reproduces `ms_duncan2.py`'s `duncan2_3000_1.0.npz` exactly (largest |Δp| 4e-16 on the
blocks checked). The `duncan2` key stored inside the `msb_*.npz` files is a different, older fit: it differs by up to
0.18 in p. `darko_pub_rescore.py` used that key, which explains why its 168-game duncan2 log loss (0.4465) is not the
0.4366 below.

On the test blocks:

| | log loss | stint R² | margin RMSE |
|---|---|---|---|
| duncan2 | 0.61494 | 0.007013 | 14.089 |
| darko_cal | 0.61111 | 0.006214 | 14.253 |

duncan2 minus darko_cal:

- Log loss: +0.0038 (−0.0020 to +0.0094).
- Stint R²: +0.00080 (+0.00043 to +0.00117).
- Margin RMSE: −0.164 (−0.256 to −0.077).

For free parameters the protocol gives no tuning criterion except for M3. I used the primary metric throughout:
pooled calibrated game log loss on the tuning blocks.

### M2. Role-scaled shrinkage — does not improve

Each player's penalty is λ_i = 3000·exp(−a·z_i), the same on offense and defense, applied by column scaling in the
same lsqr solver. The mover pull stays on top.

- **M2m:** z is standardised log1p(decayed minutes).
- **M2u:** z is the mean of that and standardised usage per 36 (FGA + 0.44 FTA + TOV, from `box_features`).

Implementation choices:

- z is standardised over players with more than 50 decayed minutes (the SPM prior's set), unweighted, and clipped to
  ±3.
- z is computed point-in-time at each cutoff.

**Tuning.** Every a was worse than duncan2 on the tuning blocks (Δ log loss, M2m: +0.00002 / +0.00020 / +0.00069 for
a = 0.25 / 0.5 / 1; M2u: +0.00020 / +0.00041 / +0.00121). The grid has no a = 0, so the smallest value was frozen for
both arms: **a = 0.25** (commit 4cb101f).

**Test blocks.** Differences are arm − duncan2:

| arm | log loss | Δ log loss (95% CI) | Δ stint R² (95% CI) | Δ margin RMSE (95% CI) | Δ log loss vs darko_cal (95% CI) |
|---|---|---|---|---|---|
| M2m a=0.25 | 0.61476 | −0.00018 (−0.00055 to +0.00017) | −0.000002 (−0.000028 to +0.000026) | −0.0003 (−0.0060 to +0.0055) | +0.0036 (−0.0022 to +0.0091) |
| M2u a=0.25 | 0.61478 | −0.00016 (−0.00061 to +0.00033) | +0.000029 (−0.000005 to +0.000063) | +0.0025 (−0.0046 to +0.0098) | +0.0037 (−0.0021 to +0.0092) |

**Star bias.** This is the mean of (ours net − DARKO net) over the 50 players with the most decayed minutes at b0. Ours
net is θ_o − θ_d and DARKO net is o_dpm + d_dpm, both raw points per 100 with no scale map, averaged over the test
blocks. It is +0.35 for duncan2, +0.49 after M2m and +0.52 after M2u. On the tuning blocks it is 0.21, 0.37 and 0.39.

DUNCAN already rates these heavy-minute players above DARKO. Shrinking them less pushes them further up, and the game
and stint metrics do not move.

**Verdict:** neither M2 arm improves; the primary CIs include 0. This is a negative result.

### M5. Schedule context in the calibration — does not improve on log loss; helps margin RMSE

The model is p = σ(α + β·margin + γ·f), with these features:

- Rest days for home and for away, capped at 3.
- A back-to-back flag for home and for away.
- The away team's travel since its previous game, in great-circle km / 1000.
- The away team's time-zone shift in hours, signed with east positive, using the US DST rule and no DST in Phoenix.

Arena coordinates are hardcoded in `next_m5.py`. Two special cases: the Raptors' 2020-21 home games are in Tampa, and
the Clippers play at Intuit Dome from 2024-25. Game dates and teams come from the `GAMES_FILES` tables. There are no
free parameters: the spec was frozen at commit 994896a.

Implementation choices the protocol leaves open:

- α and β stay the model's usual 30-day block calibration. γ is fit with the calibrated logit as an offset, without
  an extra intercept.
- γ is fit on the test games of every earlier `ms_bench` block, the games before the cutoff that have an
  out-of-sample forecast. That pool is rolling and point-in-time, with about 2,000 to 6,000 games by the test
  blocks.
- Features are standardised on that pool, with L2 at C = 1.0 (sklearn convention).
- For margin RMSE, the margin prediction gets a ridge correction (α 1) on the same features and pool.
- Neutral-site games are placed at the home team's arena.
- Play-in games are absent from the tables, so they are missing from rest and travel.
- With no game in the previous 30 days, rest is 3 and travel starts from the team's own arena.

Stint R² is unchanged by construction.

**Test blocks:**

| arm | log loss | vs | Δ log loss (95% CI) | Δ margin RMSE (95% CI) |
|---|---|---|---|---|
| duncan2_sched | 0.61449 | duncan2 0.61494 | −0.00045 (−0.00269 to +0.00178) | −0.036 (−0.066 to −0.007) |
| darko_sched | 0.61057 | darko_cal 0.61111 | −0.00054 (−0.00268 to +0.00154) | −0.035 (−0.066 to −0.006) |

duncan2_sched minus darko_cal is +0.0034 (−0.0027 to +0.0095).

**Mean γ per SD over the test blocks (duncan2):** home rest +0.082, away rest −0.045, home back-to-back −0.022, away
back-to-back +0.057, away travel −0.042, away time-zone shift −0.078. The rest and back-to-back terms are collinear.
The signs of rest, travel and time zone are the expected ones.

On the tuning blocks the pools are small (the first block has none) and the arm is worse: +0.0029 (−0.0018 to
+0.0075). That is reported only for completeness.

**Verdict:** M5 does not improve, because the primary CI includes 0 for both models. Schedule features do sharpen the
margin prediction for both models (CIs below 0). That is a secondary result only.

### M3. Context-aware DUNCAN/DARKO blend — does not improve, and loses to the plain 50/50 probability blend

The blend is r_i = w_i·ours_i + (1 − w_i)·darko_i on both the offense and the defense rating, with
w_i = σ(g0 + g1·mover_i + g2·log1p(min_i/1000)):

- ours = the duncan2 ratings, pull included.
- mover = the duncan2 mover flag.
- min = decayed minutes at the cutoff.

DARKO o/d (dated before the cutoff, unrated −1) is put on DUNCAN's scale with the `ms_stint_eval` maps fit on the
validation stints. DARKO's sum-o and sum-d coefficients are divided by DUNCAN's prediction coefficient. Then each side
is shifted by a constant so that its possession-weighted lineup sum on the validation rows matches DUNCAN's. One map
serves the blend at both the validation cutoff and b0.

g was fit on the tuning blocks: a grid over −3..3, then Nelder–Mead.

- **Frozen g = (−0.454, −25.67, 0.566)** (commit b171fe3). Movers get w ≈ 0, which is pure DARKO; the likelihood is
  flat once g1 is below about −5.
- Non-movers get w = 0.39 with no minutes, 0.48 at 1,000 decayed minutes and 0.58 at 3,000.
- The minutes-weighted mean w over test blocks is 0.52.
- On the tuning blocks M3 had log loss 0.62179 against duncan2's 0.62512.

**Test blocks:**

| arm | log loss | Δ vs duncan2 (95% CI) | Δ vs darko_cal (95% CI) | Δ stint R² vs duncan2 (95% CI) | Δ margin RMSE vs duncan2 (95% CI) |
|---|---|---|---|---|---|
| M3 | 0.61623 | +0.0013 (−0.0007 to +0.0033) | +0.0051 (+0.0001 to +0.0098) | +0.00007 (−0.00012 to +0.00025) | +0.048 (+0.014 to +0.081) |
| 50/50 probability blend (duncan2, darko_cal) | 0.60845 | −0.0065 (−0.0093 to −0.0036) | −0.0027 (−0.0056 to +0.0002) | — | — |

M3 minus the 50/50 blend is +0.0078 (+0.0054 to +0.0101). The tuning gain did not carry over: the player-level mix is
slightly worse than duncan2 alone, and clearly worse than averaging the two models' probabilities. The 50/50 blend is a
registered comparator, not an M arm. It is the same blend the live forecasts already publish as `blend_p`.

**Guard, as-published DARKO.** This uses the 168 games of block 2026-03-20 that qualify in `darko_pub_rescore.py`,
with ≥ 90% of seconds by players who have a published value. M3 was recomputed with each published player's o and d
both shifted by half the gap between the published net DPM and the reconstructed one. Only net DPM is published, so the
split was my choice.

| | log loss |
|---|---|
| M3 (as-published DARKO) | 0.4366 |
| M3 (reconstructed DARKO) | 0.4388 |
| duncan2 | 0.4366 |
| darko_cal | 0.4617 |

M3_pub minus duncan2 is +0.00002 (−0.0106 to +0.0104). So hindsight in DARKO's history is not hiding an M3 gain.

**Verdict:** M3 does not improve. This is a negative result.

### M1. Composed lineup-fit delta on duncan2 — M1a improves (realised lineups); M1b (pregame) does not

At each cutoff (validation start and b0) the Part-4 pieces were fit only on rows before that cutoff:

- skills: `additivity_deep.skills10`;
- the six mechanism models: additive ridge plus pair10 terms with `additivity_more.LAM` / `RIDGE_LAM`, via
  `additivity_more.fit_block`;
- the two composition maps (without and with the pair terms) on the last 3 seasons.

The fit delta of a stint row is composed(fit) − composed(add), in points per 100. Its possession-weighted SD on test
rows is 1.32.

**M1a** adds s × delta to duncan2's stint prediction on both the validation and test rows. The block calibration is
then refit.

**M1b** works in the `ms_fit.Pregame` harness, where the players are those who played and each player's minutes are
the mean of his previous 10 games:

- The adjusted margin is duncan2's pregame margin + s × (F_home − F_away).
- F_team is the seconds-weighted mean of the net unit fit (`additivity_more.unit_fit` with the fit composition,
  offense minus defense, vs an average opponent) over the team's 5-man units from its previous 10 games, keeping only
  units whose five all played this game.
- The previous 10 games can fall inside the block. That matches the harness's minutes, which are also known pregame.
- F is 0 when a team has no qualifying unit.
- M1b is compared with duncan2 and DARKO run in the same harness on the same games.

To keep holdout games out entirely, the role events, shooting events and mechanism rows come from the 2020–26 files
only.

**Tuning** (Δ log loss vs duncan2 for s = 0.5 / 1):

- M1a: −0.0016 / −0.0014. **Frozen s = 0.5.**
- M1b: −0.0023 / −0.0029. **Frozen s = 1.0.**

Both choices were frozen at commit 3061dff.

**Test blocks** (4,204 games):

| arm | log loss | Δ vs duncan2 (95% CI) | Δ stint R² vs duncan2 (95% CI) | Δ margin RMSE vs duncan2 (95% CI) | Δ log loss vs darko_cal (95% CI) |
|---|---|---|---|---|---|
| M1a s=0.5 | 0.61385 (duncan2 0.61494) | **−0.00108 (−0.00212 to −0.00010)** | +0.00021 (+0.00011 to +0.00031) | −0.028 (−0.044 to −0.012) | +0.0027 (−0.0032 to +0.0086) |
| M1b s=1.0 | 0.60773 (duncan2 pregame 0.60601) | +0.00172 (−0.00017 to +0.00375) | — | +0.015 (−0.015 to +0.044) | −0.0027 (−0.0075 to +0.0022) vs DARKO pregame 0.61038 |

M1a by season, Δ log loss: 2022-23 −0.0003, 2023-24 −0.0016, 2024-25 −0.0022, 2025-26 −0.0002. M1a is ahead in all
four seasons, but the gain is small and the CI's upper end is close to 0. Its stint R² against darko_cal is +0.0010
(+0.0006 to +0.0014).

In the pregame harness, duncan2 minus DARKO is −0.0044 (−0.0088 to +0.00001).

**Verdict:**

- **M1a improves** under the protocol rule: its primary CI is entirely below 0 and its stint R² gain is significantly
  positive. That makes it a candidate shadow version. One caveat matters for that use: M1a scores realised lineups,
  while the live forecasts are pregame.
- **M1b does not improve.** It is the pregame form of the same idea, and its tuning gain reversed on the test blocks.
  This is a negative result.
- Before any M1a shadow is registered, it needs a way to forecast which lineups will play.
