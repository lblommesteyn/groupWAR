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

## Results: G1 and G2 (2026-12-11, after the protocol above, 89fba15; `results/spatial/gates.json`)

**Implementation note:** the first G2 run was stopped because its possession loop used slow pandas lookups. It was
rerun with dictionary lookups; the values are unchanged.

| skill | spot-baseline R² | split-half 2025-26 | r stayers | r movers (CI) | G1 | G2: pts per possession per SD (CI) | G2 |
|---|---|---|---|---|---|---|---|
| OFF1 finds space | 0.26 | **0.81** | 0.83 | **0.76** (0.67, 0.85) | **pass** | **+0.0046** (+0.0033, +0.0060) | **pass** |
| OFF2 open at catch | 0.41 | **0.75** | 0.81 | **0.75** (0.57, 0.86) | **pass** | **+0.0017** (+0.0005, +0.0028) | **pass** |
| DEF1 cover | 0.19 | 0.49 | 0.67 | 0.52 (0.39, 0.64) | fail (split-half < 0.5) | −0.0007 (−0.0017, +0.0003) | fail |

107,008 tracked 2025-26 possessions. G2 controls for both fives' DUNCAN-2 ratings and the side's box rates, and
traits are leave-one-game-out.

**OFF1 and OFF2 pass G1 and G2.**
- Finding space off the ball and being open at the catch, both beyond what the spot gives you, belong to the
  player. Players who change teams keep them almost as well as players who stay (0.76 vs 0.83).
- They predict possession value beyond both DUNCAN-2 ratings and box rates. One SD of a five's summed "finds space"
  is worth about +0.46 pts/100 possessions.
- These are the first tracking traits in this project to be both player-owned and worth points beyond DUNCAN.
- **Caveat:** G2's outcome is EPV at the last offensive hold, a positional value. A five that finds space produces
  better-looking positions. Whether it also produces more points is a separate check (G2b below), and G3 tests it
  on real forecasts.

**DEF1 fails both** (see TRACK_CLIMB E: the same cover, same result). Defensive cover is fairly stable
(cross-season r 0.63) but not clearly player-owned (movers 0.52 vs stayers 0.67), and it does not predict
possession value beyond DUNCAN's defensive ratings and box defense.

**G2b (secondary, added before it was computed):** G2 with the possession's actual points as the outcome instead of
EPV, same controls. Its job is to check that the spatial skills produce points, not only better-looking positions.

## Amendment 1 (2026-12-11, after G1/G2, before any result for the skills below): separating skill from being left alone

**Why:** OFF1 correlates −0.54 with usage. Stars sit at the bottom, because defenders stay attached to them; non-
shooters whom defenses sag off sit near the top. So OFF1 mixes moving into space with being left alone. Two
variants try to isolate the skill. Both are new skills and go through G1 and G2 exactly as above; OFF1 and OFF2 are
unchanged.

| skill | raw value | baseline features |
|---|---|---|
| **OFF1b** finds space, ignore-adjusted | off_reach_i, off-ball frames | OFF1's features, plus his assigned defender's distance to him and that defender's distance to the ball (matchups.py; nearest defender if none is assigned) |
| **OFF3** moves into space | the change in off_reach_i over 1.0 s, off-ball, in windows where he moves ≥ 6 ft in that second (same possession, continuous frames) | at the window's start: his rim distance, his ball distance, the ball's rim distance, his defender's distance to him, and the shot clock |

Minimum per player-season: 2,000 frames (OFF1b) or 300 windows (OFF3).

**Reading fixed in advance:**
- If OFF3 passes G1 and G2 with less correlation to usage than OFF1, the skill is moving into space.
- If OFF1b loses OFF1's value, OFF1's value came from being left alone.

## Results: G3 for OFF1 + OFF2 (2026-12-11; `results/spatial/g3.json`; diagnostic, 2026 test blocks)

| block | players with skills | prior coefficients (OFF1, OFF2) | ridge R² on RAPM − prior | Δ stint R² ×10⁻³ | Δ pregame ll (sum) |
|---|---|---|---|---|---|
| 2026-02-18 | 65 | +0.005, −0.105 | 0.027 | +0.024 | +0.031 |
| 2026-03-20 | 264 | +0.006, −0.103 | 0.018 | −0.018 | +0.032 |
| 2026-04-19 | 339 | +0.017, −0.021 | 0.001 | +0.006 | −0.019 |
| **total** | | | | **+0.004** | **+0.00009 per game** |

**G3 is flat.** As prior features, the two skills explain 0–3% of what plus-minus says beyond the box prior, and
adding them changes neither held-out stints nor pregame log loss. No live shadow is warranted.

**How this fits with G2 passing:**
- G2 asked whether a five's summed spatial skill predicts possession value once DUNCAN's ratings are controlled
  for. It does.
- G3 asked whether the skills explain the part of a player's plus-minus that box score misses. They barely do.
- Both can hold: at possession level the skills carry a small real effect, which at rating level is a fraction of a
  point per 100 per player, below what plus-minus noise lets a prior use with one tracked half-season.
- It is the same pattern as SCHEME_SEASON and STAR_ABSENCE: real, player-owned tracking effects that are too small
  to move a rating or a pregame forecast measurably.

## Results: G2b, actual points (2026-12-11; `results/spatial/gates.json`)

| skill | G2 on EPV (per SD) | G2b on actual points (per SD) |
|---|---|---|
| OFF1 finds space | +0.0046 (+0.0033, +0.0060) | +0.0026 (−0.0058, +0.0120) |
| OFF2 open at catch | +0.0016 (+0.0004, +0.0028) | −0.0003 (−0.0081, +0.0083) |
| DEF1 cover | −0.0007 (−0.0018, +0.0001) | +0.0006 (−0.0062, +0.0078) |

**The points check is inconclusive.**
- Possession points are about seven times noisier than EPV, so the CIs are wide enough to include both zero and
  the EPV-sized effect.
- OFF1 keeps the EPV result's sign at about half its size. OFF2 does not.
- So the G2 result is confirmed as better positions. Whether it converts to more points is not established with
  one tracked half-season.

## Results: amendment 1 (2026-12-11; `results/spatial/gates_amend1.json`)

**Implementation note:** the first two runs were killed. They were thrashing in swap while sharing the 17 GB Mac with
another job. This run was alone, with OMP_NUM_THREADS=6. The code is unchanged.

| skill | split-half | r stayers | r movers (CI) | G1 | G2 per SD (CI) | G2 | G2b actual points (CI) | corr with usage |
|---|---|---|---|---|---|---|---|---|
| OFF1 (reference) | 0.81 | 0.83 | 0.76 | pass | +0.0046 (+0.0033, +0.0060) | pass | +0.0026 (−0.0058, +0.0120) | −0.54 |
| **OFF1b ignore-adjusted** | 0.75 | 0.75 | 0.72 (0.62, 0.82) | **pass** | **+0.0042** (+0.0030, +0.0054) | **pass** | +0.0031 (−0.0047, +0.0096) | **−0.30** |
| **OFF3 moves into space** | 0.68 | 0.79 | 0.58 (0.43, 0.72) | **pass** | **+0.0050** (+0.0036, +0.0063) | **pass** | −0.0032 (−0.0099, +0.0047) | −0.60 |

**Applying the pre-registered readings:**
- **OFF1b keeps OFF1's value** (+0.0042 against +0.0046) once the defender's sag is in the baseline, and its link to
  usage halves (−0.30 against −0.54). So OFF1's value did **not** come from being left alone: most of it is the
  player finding space beyond how much his defender helps off him.
- **OFF3 does not meet its reading.** It passes G1 and G2, but its correlation with usage is more negative (−0.60),
  not less. Moving into space off the ball is largely what low-usage, off-ball roles do; stars have the ball. So
  OFF3 mixes skill with role. Movers also keep it less well (0.58 against 0.79).
- **Actual points** (G2b) stay inconclusive for all three, as before. Possession points are about seven times
  noisier than EPV.

**Conclusion:** the ignore-adjusted "finds space" (OFF1b) is the cleanest spatial skill. It is player-owned, worth
possession value beyond DUNCAN-2 and box rates, and only weakly tied to usage.
