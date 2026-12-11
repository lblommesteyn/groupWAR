# Spatial skills for DUNCAN: protocol (recorded 2026-12-11, before any result)

## Why

DUNCAN has no direct measure of how well a player understands space. The tracking gives positions only, not body
orientation, so "understanding space" is measured as spatial behaviour: where a player stands and moves relative to
open space, the ball, the rim and his man. The holes field (user's ACB paper, ported to the NBA frames) gives that
space for every frame. Earlier attempts put tracking descriptions straight into the rating and made it worse.
SCHEME_SEASON showed many tracking traits belong to the team. So each skill here must pass three gates in order.

## Skills (fixed now)

All are per player-season, from half-court frames sampled every 2nd frame. Each is the mean of the raw value minus
a cross-fit GBM spot baseline (5 game folds), so a player is not credited for where the play puts him.

| skill | raw value | baseline features |
|---|---|---|
| OFF1 finds space | off_reach_i: the value-weighted space only he reaches first, off-ball frames only (not the holder) | his rim distance, his ball distance, the ball's rim distance, shot clock, number of teammates within 10 ft of him |
| OFF2 open at catch | open_i at the first frame of each holding run that follows a pass | catch location (rim distance, \|y\|), passer's rim distance, pass length, shot clock |
| DEF1 cover | def_cover_j (TRACK_CLIMB E, context-adjusted) | as TRACK_CLIMB E |

Minimum: 2,000 sampled frames (OFF1, DEF1) or 150 catches (OFF2) per player-season.

## Gates (fixed now)

- **G1, player-owned.**
  - The split-half (odd/even games) r must be ≥ 0.5 in 2025-26.
  - Players who change teams between 2025-26 and 2026-27 must keep it: movers' cross-season r > 0 with a bootstrap
    CI above 0, and not more than 0.3 below stayers' r.
- **G2, worth points.** Possession-level, 2025-26, as TRACK_CLIMB E3. Each possession's outcome (calibrated EPV at
  the last offensive hold) is regressed on the sum of the five players' leave-one-game-out skill. OFF skills are
  summed over the offense five, DEF over the defense five.
  - Controls: the offense five's DUNCAN-2 offensive ratings and the defense five's DUNCAN-2 defensive ratings
    (2026-04-19 snapshot), plus box rates for the skill's side: offense 3PA, AST and FTA per 36; defense DREB, BLK
    and STL per 36.
  - The game-cluster bootstrap CI must exclude 0 in the right direction: + for OFF, − for DEF.
  - Note: the DUNCAN ratings include the same games, which makes the test harder, not easier.
- **G3, forecast.** Only for skills passing G1 and G2.
  - The skill enters duncan-2's box prior as one extra feature for the tracked seasons, with players without
    tracking at 0.
  - Diagnostic scoring is on the 2026 test blocks (02-18, 03-20, 04-19), pregame log loss and stint R², as in the
    next5 harness.
  - Because every block with tracking is a diagnostic test block, a G3 pass makes a live-shadow candidate scored
    only on 2026-27 games after 2026-11-27. DUNCAN-2 is not changed.

## Not claimed

- No body orientation is measured.
- The holes field is a reachability model, so its space is modelled, not observed.
- OFF skills partly reflect the team's spacing design. G1's movers test is there to catch that.

## Results

To be added below this line after the runs, without changing anything above.
