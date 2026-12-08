# Early-season signal: does tracked shot quality predict the rest of the season better than box-score results? — protocol (recorded 2026-12-08, before any result)

## Why

Every payoff question so far needed more than one season. These questions are different. Early in a season the box
score is mostly luck, and tracked shot quality should settle faster. If it does, tracking gives better forecasts within
weeks. That is useful early in 2026-27, and it can be checked live.

## Data

- 2025-26 tracked shots (`results/embed/shots_xfg.jsonl`: every field-goal attempt in 656 tracked games).
- Cross-fitted expected FG% per shot:
  - **x_trk** uses location, shot type and defender geometry at release (available for 65% of shots, otherwise the
    location-only value);
  - **x_loc** uses play-by-play location and shot type only, no tracking.
- Box scores from `results/latent/gamelogs.parquet`. Regular season only unless stated.

## Part 1: players

- **Early window:** each player's first 15 tracked regular-season games. **Rest:** all his regular-season games
  (tracked or not) after the date of the 15th.
- **Players:** ≥ 15 tracked games, ≥ 100 early FGA, ≥ 100 rest FGA.
- **Outcome:** rest eFG%, weighted by rest FGA.
- **Models** (weighted least squares; every predictor from the early window's games only):
  - **B0 box:** early eFG%, 3PA share of FGA, FTA per FGA.
  - **B1 + location:** B0 + early expected eFG% from x_loc + early shot-making (eFG minus x_loc expected eFG).
  - **B2 + tracking:** B0 + early expected eFG% from x_trk + early shot-making against x_trk.
- **Primary:** leave-one-out weighted squared error, B2 against B0, with a player bootstrap (2,000, seed 0) CI of the
  difference. Pass = CI entirely below 0.
- **Secondary:**
  - B2 against B1 (tracking beyond location);
  - early windows of 5, 10 and 25 games;
  - including the box score from before the window (season to date), to see whether the edge survives a realistic
    prior.

## Part 2: teams

- **Early window:** each team's first 10 tracked regular-season games. **Rest:** all its regular-season games after the
  10th.
- **Outcome:** rest net rating per 100 possessions. Possessions are FGA + 0.44 FTA − OREB + TOV, averaged for the two
  teams.
- **Models** (OLS, 30 teams, early-window games only):
  - **T0:** early actual net rating;
  - **T2:** early expected net rating = (Σ x_trk-expected shot points + FT points) for, minus against, per 100
    possessions;
  - **T1:** the same with x_loc.
- **Primary:** leave-one-out squared error, T2 against T0, with a team bootstrap CI. Pass = CI below 0.
- **Secondary:** T2 against T1; T0 + T2 together; early windows of 15 and 20 games.
- With 30 teams this test is underpowered. It is mainly a check before the live version.

## Then

If Part 1 passes, the B2 player model and the T2 team model are frozen and applied to 2026-27 as dated forecasts. They
are scored as games arrive, under their own protocol, written before any forecast is made.
