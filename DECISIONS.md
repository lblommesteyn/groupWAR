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

## Part 1 corrected (lane fix; 2026-12-08; `results/decisions/shot_summary.json`, original in `shot_summary_original.json`)

| | original | corrected |
|---|---|---|
| options with an open lane | 61,452 | 94,974 |
| shots with a pass better by ≥ 0.2 | 5.7% | 12.0% |
| G2 DQ reliability (vs shot-making 0.21) | 0.77 | 0.75 |
| G3 partial r with DUNCAN offense | +0.135 (+0.003, +0.253) | **+0.065 (−0.065, +0.188), fails** |
| DQ vs FGA/36 | −0.61 | −0.70 |

- Corrected, shot-selection DQ is still a stable trait but is not linked to offense beyond box role.
- The worst corrected selectors are high-usage shot creators: Gilgeous-Alexander, DeRozan, Flagg, Booker, Ingram.
- The best are low-usage wings and connectors: Draymond Green, Payton II, DiVincenzo, Anunoby.

## Parts 2–4 results (2026-12-08; `results/decisions/moves_summary.json`)

| | decisions | G2 reliability | G3 partial r (95% CI) | mean DQ | share not best |
|---|---|---|---|---|---|
| passes (target) | 159,361 | 0.63 ✅ | +0.03 (−0.08, +0.13) ❌ | −0.10 | 46% |
| cuts | 1,488,858 points (cut rate 5.9%) | 0.79 ✅ | −0.13 (−0.23, −0.02) ❌, wrong sign | −0.44 | 83% |
| screener action | 32,027 | 0.54 ✅ | −0.09 (−0.33, +0.15) ❌ | −0.41 | 76% |

- **All four decision measures repeat strongly** (0.54–0.79), but **none is linked to offensive impact beyond box
  role**.
- **The cut and screen option values are not calibrated, so those DQs do not measure decision quality.**
  - The idealised "rim" option (2 × catch-and-finish value 4 ft from the rim) is best in 89% of screens and most cut
    points. Players actually roll on 21% of screens and cut at 5.9% of points.
  - So those DQs mostly measure how often a player goes to the rim, a style, which is why they are stable.
  - The protocol's assumption that Part 1's g calibration covers them was wrong. g is calibrated for catch-and-shoot
    shots, not for "the value of cutting", which also needs the chance of receiving the ball, the defender's reaction
    and the timing.
- **Pass-target DQ** uses the same g as shots and is better grounded, but it also fails G3.

**Reading.** Tracking-defined decisions are stable player traits. As defined here, with idealised option values, they
do not carry offensive impact the box score lacks. The next version needs **learned action values**. For each action
(cut, roll, pop, pass to j), estimate what actually happens when players take it from similar states: did the ball
arrive, and the expected value of what followed. Then calibrate each against realised outcomes (G1 per option type)
before scoring decisions.

---

# Decisions v2: learned action values — protocol (recorded 2026-12-08, before any v2 result)

## Change

The idealised option values ("if he caught it here, now") are replaced by **learned action values**
Q(state, action) = E[what the possession is worth 3 s later | state, action].
- They are learned from what actually followed when players took that action from similar states.
- They are cross-fitted by game (5 folds), with gradient-boosted regression.

## Outcome Y (realised value of the action)

- The calibrated cross-fit EPV v3 at t + 3 s in the same possession.
- If the possession ends before t + 3 s, its points.
- Otherwise missing.
- **Exception:** for screens, the v3 `short` outcome (as PNR_COVERAGE v3).

## State features and actions

| decision | state (at the decision frame) | actions |
|---|---|---|
| cut | his rim distance, three or two, nearest-defender distance, own defender goal-side margin (rim(player) − rim(defender)), help at the rim (dhelp), the holder's rim distance and nearest-defender distance, shot clock | cut / stay |
| screener | contact and +0.4 s geometry (depth, gap, attach, tag), roll_d1, pop_d1, his own spot (rim distance, nearest defender), screener 3PA/36 and AST/36, handler three threat and FTA/36 | roll / pop / stay |
| pass target | per option: receiver rim distance, three or two, nearest-defender distance, lane (interior), receiver 3PA/36, shrunk 3P% and FTA/36 | which teammate |
| shot vs pass | shoot = the full shot model's expected points; pass to j = the pass-target Q at the release frame | shoot / pass to j |

- Box skills come from 2025-26 regular-season box scores, shrunk as before.
- **Pass Q** is fit on the chosen option's outcome, so options are compared through their features.

## Overlap

- A non-chosen action counts only if its cross-fitted propensity is ≥ 0.02. For passes, that is the option's
  probability of being chosen, from a classifier on option features.
- Otherwise it is excluded from the max.
- The share excluded is reported.

## DQ and gates

- DQ = Q(chosen) − max over available actions of Q.
- **G1 (now per action type):** the cross-fitted Q against realised Y in deciles, for each action separately. The
  slope must be within 0.8–1.2 for every action of a decision type, or that type's DQ is not scored.
- **G2 and G3** as before (split-half ≥ 0.5; partial correlation with DUNCAN-2 offense given box role, CI > 0).
- Role-relative lists as before.

## Limits

- Players choose actions using information the state does not have, so the Q of an action is the value when players
  *chose* it, which flatters rare actions.
- Overlap trimming limits this but does not remove it.
- DQ stays a decision index.

## v2 results (2026-12-08; `results/decisions/q_summary.json`)

**Data:**
- 159,361 passes (637,444 options);
- 1,488,858 cut decision points;
- 32,065 screens.

The realised outcome is present for 85% of cut points and 90% of screens, and for the chosen option of most passes.

| decision | G1 calibration slope (per action) | scored? | G2 reliability | G3 partial r (95% CI) |
|---|---|---|---|---|
| cut / stay | cut 0.82, stay 0.91 ✅ | yes | 0.81 ✅ | −0.11 (−0.22, +0.01) ❌ |
| screener roll / pop / stay | roll 0.62, pop 0.49, stay 0.67 ❌ | **no** (G1 fails) | — | — |
| pass target | 1.01 ✅ | yes | 0.65 ✅ | −0.01 (−0.11, +0.09) ❌ |
| shot vs pass | — | see below | 0.88 | −0.07 (−0.18, +0.03) ❌ |

- **Cuts.** With learned values, cutting is worth +0.05 over staying on average. 47% of non-chosen actions are excluded
  for overlap. Cut DQ is a stable trait but is not linked to offense beyond box role; the point estimate is negative.
- **Screens.** The learned values are not calibrated for any action (slopes 0.5–0.7, too spread), so screener DQ is
  not scored. That fits the PNR results: the short-horizon screen outcome is hard to predict at all.
- **Passes.**
  - Calibrated, stable, not beyond box.
  - 83% of passes look "suboptimal" and the mean DQ is −0.16. Some of that is the max of four noisy option estimates
    (winner's curse), so the size of DQ is overstated even though the ranking of players is not.
- **Shot vs pass is not a valid comparison as designed** (a design error, recorded). The pass value is possession EPV
  3 s later, which includes offensive rebounds and later actions. The shot value is the shot's expected points alone.
  That makes passing look better on 77% of shots. Its gates are reported for completeness but not interpreted.

**Overall reading (Parts 1–4, v1 and v2):**
- Every decision measure that passed calibration is a strongly stable player trait (0.65–0.88).
- None is linked to offensive impact beyond box role; all G3 CIs include 0, or the estimate is negative.
- Tracking cleanly shows *how* players decide: shoot vs pass, cut vs stay, whom they pass to. Over a season those habits
  do not add measurable offensive value that the box score lacks.
- This matches every other test in this line (PNR_COVERAGE, RESPECT, STABILIZE, SHOT_DECOMP).

## Shot vs pass, fixed — protocol (recorded 2026-12-08, before the fixed result)

- **The error:** the shoot value was the shot's expected points. The pass value was the possession's value 3 s later,
  which includes offensive rebounds and later actions.
- **The fix:** both use the same outcome, Y = the possession's value 3 s after the decision (points if it ended, else
  calibrated EPV at t + 3 s).
- **Q(shoot):** learned like the other actions. It is a cross-fitted (by game) gradient-boosted regression of Y on the
  shot model's expected points, three or two, distance and nearest-defender distance at release. It must pass G1
  (slope 0.8–1.2).
- **Pass options:** unchanged (the pass-target Q and its overlap rule).
- **Mapping each shot to its possession and time:** the release time comes from the raw frame at `release_idx`. The
  possession is the half-court frame within 400 ms with the shooter's team on offense. Shots that cannot be matched
  are dropped, and the count is reported.
- **Gates:** G1 for shoot, then G2 and G3 as before.

## Shot vs pass, fixed — results (2026-12-08; `results/decisions/q_shots_fixed.json`)

- 54,381 of 76,305 tracked shots were matched to a possession with an outcome (71%).
- The mean realised value 3 s after a shot is 1.34, against 1.13 for the shot's own expected points. The difference
  is offensive rebounds, putbacks and and-ones, which the original comparison left out.

| | as registered | sensitivity: + shooter skill in Q(shoot) |
|---|---|---|
| G1 shoot slope | 1.02 ✅ | 0.97 ✅ |
| shots with a better pass | 45% (was 77% in the invalid version) | 47% |
| G2 reliability | 0.89 ✅ | 0.88 ✅ |
| G3 partial r (95% CI) | −0.05 (−0.18, +0.07) ❌ | −0.05 (−0.20, +0.08) ❌ |
| DQ vs FGA/36 | −0.51 | −0.31 |

**The sensitivity is not pre-registered.** The registered Q(shoot) did not include the shooter's own skill, but the
pass options included the receivers' skills. That asymmetry marks elite shot-makers as poor selectors. With shooter
skill added (box 3P%, 3PA/36, 2P%, FTA/36), the role link halves. Durant and Ingram drop out of the worst
role-relative list, and Scottie Barnes, DeRozan, Bridges and Clarkson remain.

**Reading:**
- Fixed, shot-vs-pass decision quality is calibrated and the most stable decision trait measured (0.88–0.89).
- Like every other decision measure, it is not linked to offensive impact beyond box role.
- Decision v2 conclusions are unchanged.
