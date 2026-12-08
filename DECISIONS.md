# Decision quality from tracking: shots first, then passes, cuts, screens, rebounds — protocol (recorded 2026-12-08, before any result)

## Why

SHOT_DECOMP showed that tracking's information about shots is 93–99% about the moment (how open *this* shot was) and
little about the shooter. So the player skill tracking can uniquely show is what he *does* with the moment: which option
he picks from the ones available. Decisions behave like style, and style proved stable (0.8–0.95). Outcomes did not
(0.1–0.4).

## Framework (the same for every action type)

At each decision point:
1. List the options available at that frame.
2. Value each option with a model trained on held-out outcomes.
3. **Decision quality (DQ)** = value of the chosen option − value of the best available option. It is ≤ 0, and 0 means
   he picked the best.
4. **Player DQ** = his mean DQ, shrunk toward the league with k = 50 decisions.

**Every action type passes three gates, in order:**
- **G1, the value model is calibrated:** held-out predicted against actual in deciles, with a slope within 0.8–1.2.
- **G2, DQ is a trait:** split-half reliability (odd- against even-numbered games, players with ≥ 100 decisions) of
  at least 0.5. Benchmark: the same reliability for that action's outcome skill (for shots, made − expected).
- **G3, it is not just the box score:** partial correlation of player DQ with DUNCAN-2's offensive rating (as of
  2026-04-19), controlling for box usage (FGA/36), AST/36, TOV/36 and eFG%. The CI is by player bootstrap. This is
  reported as association only; it is not a forecast.

Order: shots (Part 1, now), then passes, cuts and screens, then rebounds. Each gets its definitions added here before
it runs. Presses need full-court frames and come last.

## Part 1: shot selection

**Decision point:** each aligned field-goal attempt with full tracking (`features.jsonl`, `trk_ok`), at the release
frame.

**Options:**
- **Shoot (chosen):** expected points from the full shot model (cross-fitted xFG × 2 or 3).
- **Pass to teammate j** (each of the four), available only if no defender is within 3 ft of the straight pass lane
  (shooter → j) and j is in the frontcourt half.
  - Value = (2 or 3 by j's spot) × g(j), where g is a catch-and-shoot model.
  - g is trained on catch-and-shoot shots (touch ≤ 1.2 s): gradient boosting on distance to the hoop, three or two,
    nearest-defender distance and second-defender distance, both 0.4 s before release (about the pass flight). It is
    cross-fitted by game (5 folds).
  - Each pass option is multiplied by 0.93, a fixed allowance for turnovers and lost time stated now.
- **DQ** = shoot value − max(shoot value, best pass value).
- Also recorded: whether a better pass existed by ≥ 0.2 points ("passed-up shot quality").

**G1:** g's calibration on catch-and-shoot shots held out by game.

**G2:** player DQ split-half reliability, against the reliability of shot-making (made − xFG) on the same players and
games.

**G3:** as above.

**Limits:**
- The pass options are idealised. A receiver's openness at release overstates what is left after the pass, and the
  0.93 allowance is a guess.
- DQ will correlate with role: bigs at the rim rarely have a better pass. G3 controls for box role, and the role link
  will also be reported directly.

**Part 1 implementation note (before results):** g uses distance, three/two and the nearest-defender distance 0.4 s
before release (`d1_prev`). The second-defender distance 0.4 s before release is not stored in `features.jsonl`, so it
is left out of g. Pass options are scored with each teammate's current nearest-defender distance, playing the role of
"0.4 s before his catch-and-shoot".
