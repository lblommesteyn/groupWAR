# DUNCAN next: more signal, five model ideas — protocol (recorded 2026-12-04, before any of these results)

Eight items: three new ways to score the live test (S1–S3) and five model ideas (M1–M5). Everything below is fixed
before the corresponding result is computed. Nothing here changes `duncan-2`, its forecasts, its calibration or the
pre-registered final verdict in court-live `HOLDOUT.md` (log loss, season end).

**What has already been seen (2026-12-03):** the duncan-2 scoreboard through 55 morning / 50 evening games, including
log loss, Brier, accuracy, margin r and running margin RMSE (loss-curve figures). Stint-level, market-relative and
every M1–M5 result have not been computed.

## Data rules (all items)

- **Holdout:** no game on or after 2026-11-27 is used to fit, tune, select or calibrate anything. Live games are only
  ever *scored* (S1–S3, and shadow versions after their first forecast).
- **Backtest harness:** the 44 `ms_bench` blocks (`results/latent/msb_*.npz`, 2020-21 to 2025-26), realised stints,
  the block's own pre-cutoff window for lambda and calibration, as in `ms_spm.py`.
  - **Tuning blocks:** 2020-21 and 2021-22 (15 blocks). Every free parameter of M1–M3, M5 is chosen here, then frozen.
  - **Test blocks:** 2022-23 to 2025-26 (29 blocks). Reported once, after the parameters are frozen.
- **Reference arm:** `duncan2` = spm_lpit_h with lambda 3000 and the 0.5 mover pull (as `ms_duncan2.py` / `ms_shrink.py`).
- **Primary backtest metric:** pooled calibrated game log loss on the test blocks, arm minus `duncan2`, paired game
  bootstrap (2,000 draws, seed 0), 95% CI. **Secondary:** held-out stint R² (as `ms_stint_eval.py`), margin RMSE, and
  the same comparison against `darko_cal`.
- **Verdicts:** an arm *improves* only if the primary CI is entirely below 0 **and** its stint R² gain is not
  significantly negative. An improving arm becomes a candidate shadow version (next section); otherwise it is recorded
  as a negative result. No arm is re-tuned after test results are seen.

## Live scoring (S1–S3): new evidence about duncan-2 vs DARKO, reported separately from the verdict

These score the same frozen forecasts with more power. They never replace the pre-registered log-loss verdict and
never trigger a change to duncan-2.

**S1. Stint-level.** For every live game from 2026-11-27 with stints in `ms2_stints_2627.pkl`, each stint side is
predicted from the ten players on the floor using the ratings dated for that game: DUNCAN from that day's published
ratings (`court-live/data/ratings/{date}.npz`), DARKO from that day's saved table (`data/darko/{date}.json.gz`,
o_dpm/d_dpm, missing −1 as live). Each model gets its own linear map to points per 100 (intercept, home, offense sum,
defense sum), fit **once, now**, on 2026-27 stints from 2026-10-28 to 2026-11-26 with the ratings of each of those
days' cutoffs, then frozen. Metrics: possession-weighted SSE and R² of stint points per 100 (and of the
luck-adjusted target), DUNCAN minus DARKO, paired game bootstrap. Interim reports allowed (no decision depends on
them); the S1 result of record is at the same season-end date as the verdict.

**S2. Margin.** Margin RMSE of `ours_margin` vs `darko_margin` (and the `_inj` pair) against final margins, paired game
bootstrap. Already partly seen (running RMSE), so it is reported as secondary only, never as a decision metric.

**S3. Market benchmark.** DraftKings closing spreads from ESPN's public JSON (`court-edge/fetch_odds.py`, extended to
the live dates; research data only, no betting). For each model: (a) margin RMSE vs the market's (−close spread);
(b) encompassing regression `final − market = β (model − market) + e`, β with game-bootstrap CI (β > 0 = the model
knows something the close does not); (c) DUNCAN minus DARKO in (a). Reported at the same times as S1.

## Model ideas (M1–M5)

**M1. Composed fit on real DUNCAN-2.** The Part-4 additivity result (`additivity_more.py points`, `direct_fit` =
plain points + composed mechanism fit delta) used hindsight lineups and plain ridge. Here: `duncan2` ratings plus the
composed fit delta, with mechanism models and the composition map fit only on rows before each cutoff.
- M1a (realised lineups): fit delta added to each held-out stint's prediction; game log loss via the block calibration.
- M1b (pregame): each team's expected fit delta = minutes-weighted mean over its 5-man units of the previous 10 games
  restricted to players who played this game, added to the pregame margin (`ms_fit.py` pregame harness, last-10
  minutes); compared against `duncan2` in the same harness. Mechanism lambdas as Part 3 (`additivity_more.LAM`);
  the one free scale `s` on the delta (grid 0, 0.5, 1) is chosen on tuning blocks.

**M2. Role-scaled shrinkage (stars).** Per-player ridge penalty `lam_i = 3000 · exp(−a · z_i)`, so heavy-minute /
high-usage players are shrunk less toward their box prior. Implemented by column scaling (same solver).
- M2m: z = standardised log decayed minutes (point-in-time, as `box_features`).
- M2u: z = mean of standardised log minutes and standardised usage per 36 (FGA + 0.44 FTA + TOV).
- a ∈ {0.25, 0.5, 1.0}, chosen per arm on tuning blocks. Diagnostic reported with it: the star bias (mean
  ours − DARKO for top-50-minute players) before and after.

**M3. Context-aware blend.** Player-level mix of DUNCAN and DARKO ratings (DARKO mapped to DUNCAN's scale by the
`ms_stint_eval` linear map, pre-cutoff): `r_i = w_i·ours_i + (1 − w_i)·darko_i`,
`w_i = σ(g0 + g1·mover_i + g2·log1p(minutes_i / 1000))`, mover = team changed within 120 days (as the duncan-2 pull).
g fit by game log likelihood on tuning blocks, frozen. Compared to `duncan2`, `darko_cal` and the plain 50/50
probability blend. Caveat stated with it: DARKO history is reconstructed and may be partly hindsight-recomputed
(DARKO_HISTORY.md), which would flatter M3; as a guard, M3 is also scored on the 168 as-published games.

**M4. IGGY minutes.** Already registered: `AVAIL_BENCH.md` (retrospective pregame benchmark with its reproduction
gate) then `IGGY_SHADOW.md` (prospective shadow series `iggy-b2-shadow-1`). Neither has run. This item is to run them
exactly as written; nothing in them changes.

**M5. Schedule context.** Game features: rest days for each team (capped at 3), back-to-back flags, away team's travel
distance since its previous game (arena coordinates, great-circle km / 1000), time-zone shift. Added to the logistic
calibration: `p = σ(α + β·margin + γ·features)`, γ fit on all games before each block's cutoff (rolling,
point-in-time). Arms for both models: `duncan2_sched`, `darko_sched`, vs the same models' calibration without
features. No free parameters beyond γ (ridge C fixed at 1.0 on standardised features).

## Shadow versions

An improving arm (M1–M3, M5) may run as a new shadow version in court-live (`forecasts/shadow/`), registered in
HOLDOUT.md with its frozen parameters and code hash before its first forecast, scored only on later games, never
pooled with duncan-2. One decisive look per shadow at 400 scored games, primary metric log loss vs duncan-2 on the
same games. duncan-2 stays the live model for the verdict regardless.

## Order of work

S1/S2/S3 scorers first (frozen maps fit before any live stint is scored); then M4 (gate → freeze → shadow); then
M2, M5, M3, M1 backtests on the PC, one job at a time. Results go in `DUNCAN_NEXT_RESULTS.md`; negative results kept.
