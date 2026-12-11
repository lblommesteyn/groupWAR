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
