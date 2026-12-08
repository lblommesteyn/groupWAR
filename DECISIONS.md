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

## Part 1 results (2026-12-08; `results/decisions/shot_summary.json`)

**Data:** 76,305 tracked shots with full-model xFG; 33,192 catch-and-shoot shots train g; 61,452 teammate options had
an open lane.

**G1, passes.** g's calibration slope on held-out games is 0.99.

**G2, passes, strongly.** Split-half reliability, 283 players with ≥ 100 shots:

| measure | r |
|---|---|
| **shot-selection DQ** | **0.77** |
| "a better pass existed by ≥ 0.2" rate | 0.66 |
| shot-making (made − expected) | 0.21 |
| the chosen shot's own expected value | 0.87 |

**G3, passes narrowly.** Partial correlation with DUNCAN-2 offense, given FGA/36, AST/36, TOV/36 and eFG%, is +0.135
(CI +0.003 to +0.253) over 274 players.

**What DQ mostly measures: role.**
- On average 5.7% of shots had a pass better by ≥ 0.2 points, and the mean DQ is −0.03 points per shot.
- DQ correlates −0.61 with FGA/36 and −0.41 with AST/36. The raw correlation with DUNCAN offense is *negative* (−0.22).
- The "worst" list is the league's lead creators: Gilgeous-Alexander, Dončić, Leonard, Embiid, Brown. They take the
  contested shots an offense is built to give them.
- The "best" list is bigs and finishers: Gobert, Mobley, Poeltl.
- **Only after box role is removed** do better decisions go with more offensive impact, and that link is modest.
- The raw list must not be read as "bad decision-makers". A role-relative version (DQ against players of the same
  usage) is the usable one.

---

## Parts 2–4: passes, cuts, screens — protocol (recorded 2026-12-08, before any Part 2–4 result)

**Shared:**
- **Data:** half-court frames at 5 Hz (`results/holes`, offense attacking +x, hoop at (41.75, 0)), defender
  assignments (`results/matchups`), and regular-season and playoff games of 2025-26.
- **Value:** g from Part 1 (the catch-and-shoot make model on distance, three or two, and nearest-defender distance),
  refit on all catch-and-shoot shots. Value of a spot = (2 or 3) × g.
- **The gates (G1–G3) are as in the framework.** G1 for parts that reuse g is Part 1's calibration.
- **G3 is also run role-relative.** DQ is first residualised on FGA/36, AST/36, TOV/36 and eFG%, and that residual
  is reported for each player.

### Part 2: passes

- **Decision point:** every completed pass. The holder changes from A to a teammate B in the same possession, with
  ≤ 2 s between A's last frame and B's first. It is scored at A's last frame.
- **Options:** each of A's four teammates j, valued at that frame at j's spot with j's nearest-defender distance.
  An option is available if no defender is within 3 ft of the lane A → j.
- **DQ** = V(B) − max(V(B), best available V(j)).
- **Players:** passers with ≥ 100 passes.

### Part 3: cuts

- **Decision point:** every 1 s, each off-ball offensive player who is ≥ 15 ft from the rim and outside the paint, with
  the ball held by a teammate ≥ 17 ft from the rim.
- **Options:**
  - **stay:** the value at his spot now;
  - **cut:** 2 × g at a point 4 ft in front of the rim, using the distance from that point to the nearest defender
    other than the ball handler's (help at the rim).
- **Chosen = cut** if within 1.2 s his rim distance falls by ≥ 8 ft at a mean speed ≥ 10 ft/s; otherwise stay.
- **DQ** = V(chosen) − max(V(stay), V(cut)).
- **Players:** ≥ 100 decision points.

### Part 4: screener action

- **Decision point:** every v3 ball screen (pnr_v3), scored at t0 + 0.4 s.
- **Options:**
  - **roll:** 2 × g at 4 ft in front of the rim, nearest defender other than DH;
  - **pop:** the screener's spot projected to 24 ft from the hoop along the hoop → screener line; 3 × g with the
    nearest-defender distance to that spot;
  - **stay:** the screener's own spot and value.
- **Chosen:** pnr.py's rule over the 1.6 s after t0 (roll: rim distance falls ≥ 8 ft and ends < 15 ft; pop: ends
  ≥ 20 ft; otherwise stay).
- **DQ** = V(chosen) − max of the three.
- **Players:** screeners with ≥ 100 screens.

### Not run now

- **Rebounds** (crash vs get back) needs each rebound's rebounder from play-by-play joined to the frames.
- **Presses** need full-court frames, which the half-court frames exclude.

Both get their own definitions before they run.

**Limits:** every option value is an idealised "if he caught it here, now" value. Defender reactions, timing and
skills other than catch-and-shoot are not modelled, so DQ is a decision index, not points lost.

**Correction (recorded before any Part 2–4 result, after Part 1's results).** The lane test measured each defender's
distance to the whole segment passer → receiver. That counts the passer's own defender (and, for shots, the
contesting defender) and the receiver's defender, who are by definition near its ends. Almost every lane read as
blocked: only 61,452 of 284,771 Part 1 options were "open", and contested shots looked as if they had no passing
option. The lane is now the interior of the segment, excluding 4 ft at the passer and 3 ft at the receiver. Lanes
shorter than 7.5 ft count as open. **Part 1 is re-run with the fix and reported as "Part 1 corrected" beside the
original.** The original stays as recorded.
