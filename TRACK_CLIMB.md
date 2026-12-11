# Tracking hill-climb, round 1: protocol (recorded 2026-12-11, before any result)

Five untried uses of the two tracked seasons (2025-26 from January; 2026-27 to 2026-11-26). Frames come from the
half-court frames (holes.py), with the same frozen field in both seasons. Each study has one primary claim. Nothing
here changes DUNCAN-2 or a live forecast.

## A. Physical decline and availability (IGGY)

- **Per player-game:** from the half-court frames where the player is on court (≥ 300 frames):
  - p95 speed (ft/s);
  - p95 acceleration (|Δv| over consecutive 0.2 s frames).
- **Decline at game g:** the mean of the player's p95 speed over games g−2..g, minus his mean over all earlier games
  that season (≥ 5 earlier games required). Positive means slower. The same is computed for acceleration.
- **Outcome:** the player misses at least one of his team's next 5 games (no box-score row while the team plays).
  - Rows are dropped if the next 5 games run past the data window, or if he changes teams within them.
  - Regular season only.
- **Controls:** age, minutes per game over g−2..g, and games missed so far that season.
- **Primary:** logistic coefficient on speed decline (per ft/s slower) > 0, with a player-cluster bootstrap CI above
  0.
- **Secondary:**
  - the acceleration decline;
  - held-out AUC with vs without decline, using 5 player-grouped folds.

## B. Role vacancy with tracking style

- **Rows:** STAR_ABSENCE player-seasons for 2025-26 (≥ 200 star-out possessions). The player and the star both need
  ≥ 300 holding runs in the 2025-26 tracking.
- **Style vector:** the player's shares of drive, post-up, isolation, ball-screen handler and handoff, as in
  SCHEME_FP F3, z-scored over players. Similarity is the cosine of the player's and the star's vectors.
- **Primary:** WLS of Δ_p on style similarity, coefficient > 0, with a team cluster bootstrap CI above 0.
- **Secondary:**
  - box-score similarity (STAR_ABSENCE P2c) on the same rows;
  - both together.

## C. Athletic aging (pilot)

- **Rows:** players with ≥ 15 tracked 2025-26 games and a DUNCAN-2 rating in both the 2026-04-19 snapshot and the
  latest live ratings before 2026-11-27.
- **Outcome:** the change in net rating between those two.
- **Regressors:**
  - age and age²;
  - the 2025-26 p95 speed level (z);
  - the within-season speed trend (OLS slope of game p95 speed on game number, z).
- **Primary:** speed-trend coefficient > 0 with a bootstrap CI above 0. Reported as a pilot whatever the result:
  it is one season transition.

## D. Scheme-relative decision grades

- **Team-demeaned DQ:** a player's mean DQ minus his team-season's mean DQ over all of that team's decisions. Done
  for pass target and shot/pass, per season (2025-26 cross-fit; 2026-27 frozen transfer).
- **Primary:** for movers between the seasons, r(2025-26, 2026-27) of team-demeaned DQ > 0 with a bootstrap CI
  above 0, for either decision type, Holm across the two.
- **Secondary:** the same for stayers.

## E. Holes field: defender attribution

- **Cover:** def_cover_j is the value-weighted open space that appears if defender j is removed from the field. It
  is already stored per frame.
- **Context-adjusted cover:** cover minus a cross-fit GBM baseline (5 game folds) built from:
  - the defender's rim distance and distance to the ball;
  - his assigned attacker's (matchups.py) rim distance and distance to the ball;
  - whether he guards the holder;
  - the shot clock.
- **Player-season trait:** mean adjusted cover, players with ≥ 2,000 frames.
- **E1:** split-half (odd/even games) r per season, and cross-season r. Reported.
- **E2:** cross-season r for stayers vs movers (scheme vs player). Reported.
- **E3 (primary):** possession-level validation. For each tracked half-court possession, the sum of the five
  defenders' trait values (leave-one-game-out, so no possession scores its own game) against the possession's
  outcome (calibrated EPV at the last offensive hold). Controls are the five defenders' DREB, BLK and STL per 36
  (season box) and the offense five's DUNCAN-2 offensive ratings. The coefficient must be < 0 (more cover, fewer
  points) with a game-cluster bootstrap CI below 0, in 2025-26.

## Not claimed

- A: missed games mix injury, rest and illness. Injury-report reasons are not used here.
- B and C are small: one tracked season of star absences, one season transition.
- E: cover is a spatial quantity from a model of reachability, not an observed defensive action.

## Results

To be added below this line after the runs, without changing anything above.

## Results (2026-12-11, after the protocol above; `results/track_climb/{A,B,C,D,E}.json`)

| study | primary | result |
|---|---|---|
| **A physical decline → misses next 5 games** | speed decline coef > 0 | **pass:** +0.16 log-odds per SD of decline (CI +0.10, +0.24); acceleration +0.12 (CI +0.04, +0.20); held-out AUC 0.614 → 0.621; 7,848 rows, 445 players |
| **B role vacancy, tracking style** | style-similarity coef > 0 | **pass:** +1.55 pts/100 per unit cosine (CI +0.42, +2.51; 219 player-seasons). Box similarity on the same rows: +0.70 (CI −0.78, +2.21). With both in the model, tracking keeps the effect (+1.62) and box goes to −0.24. |
| C athletic aging (pilot) | speed-trend coef > 0 | fail: −0.03 (CI −0.08, +0.03). Not pre-registered as primary: speed level +0.08 per SD (CI +0.02, +0.14). |
| D team-demeaned DQ, movers | movers r > 0 | fail: pass target r 0.23 (CI −0.05, +0.46; 52 movers); shot/pass −0.01 (CI −0.54, +0.54; 15) |
| E holes defender cover | E3 coef < 0 | fail: −0.0008 pts/poss per SD (CI −0.0019, +0.0003). Split-half 0.49 / 0.47; cross-season r 0.63; stayers 0.67 vs movers 0.52. |

- A and B are tracking results that box scores cannot reproduce: speed decline predicts availability, and tracking
  style beats box-score similarity for role replacement. Both belong to IGGY.
- C, D and E are null.
