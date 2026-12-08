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

## Results (2026-12-08; `results/stabilize/summary.json`)

### Players

Leave-one-out weighted squared error of rest-of-season eFG%; the differences are ×10⁻⁴, and negative means better.

| early window | players | +tracking vs box (B2−B0) | +location vs box (B1−B0) | tracking vs location (B2−B1) |
|---|---|---|---|---|
| **15 games (primary)** | 168 | **−0.11 (−1.04, +0.86), −0.5%** | −0.17 (−1.06, +0.75) | +0.06 (−0.20, +0.35) |
| 10 games | 110 | −0.86 (−3.16, +1.29) | −1.34 (−3.88, +0.93) | +0.48 (−0.10, +1.13) |
| 25 games | 69 | +1.08 (+0.49, +1.80), worse | +1.02 (+0.51, +1.62) | +0.06 (−0.12, +0.26) |
| 15 games + season-to-date box | 168 | +0.01 (−0.63, +0.66) | +0.05 | −0.03 |
| 5 games | 8 | not interpretable (8 players pass the ≥ 100 FGA rule) | | |

- **The primary fails.** Over 15 games, tracked shot quality does not improve rest-of-season eFG% forecasts.
- Location-only shot quality does no better.
- With 25 games, adding either measure makes forecasts worse (overfitting with 69 players).

### Teams (30)

Correlation with rest-of-season net rating:

| early window | actual net | expected net (location) | expected net (tracking) | T2 − T0 error |
|---|---|---|---|---|
| **10 games (primary)** | **0.85** | 0.63 | 0.65 | **+21.8 (+8.4, +35.5), worse** |
| 15 games | 0.86 | 0.67 | 0.68 | +19.5 (+4.7, +36.4) |
| 20 games | 0.78 | 0.61 | 0.60 | +19.2 (+3.3, +36.7) |

- **The primary fails in the wrong direction.** Actual net rating forecasts much better than shot-quality "deserved"
  net rating.
- Adding expected net to actual net also makes forecasts worse (+11%).
- Throwing away shot-making throws away real skill, as the tracking-target result in the paper already found.

### Caveat on "early"

- The 2025-26 tracking starts on 19 January. These windows are mid-season, after about 45 games of team identity
  that the box results already carry.
- A true early-season test needs 2026-27 from opening night: 247 tracked games from 20 October, which needs the shot
  alignment and xFG port.
