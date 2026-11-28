# Off-ball contributions in tracking: coverage audit, two measures, frozen evaluation

Scope: whether 2025-26 tracking captures useful off-ball contributions beyond existing statistics and
role/context. Data: the 2025-26 archive (regular season 2026-01-19 to 2026-04-12, 5 Hz half-court frames from
holes.py). This is **retrospective development evidence**: these games were already used to build holes, EPV v3,
gravity, BOWEN and the NAV test (whose test window P3 is reused here). Nothing touches DUNCAN-2, live forecasts, the
2026-27 season or any prospective holdout. No production integration. The earlier NAV result (SCREEN_NAV.md)
concerns one screen-navigation proxy and is not evidence about tracking-derived skill in general.

Terms used: *observed positioning* = where players are; *predicted / typical positioning* = what a model trained
on league frames expects (BOWEN's scheme spot, the MAE ghost); *predicted outcome* = EPV or openness, model values of
what may happen; *optimal positioning* = where a defender should be to minimise opponent value. Nothing here
estimates optimal positioning; typical is never called ideal.

## 1. Coverage audit

### Off-ball defense: help, roller tags, recoveries, threat coverage
- **Existing:** `tracking_metrics.py`: drive help (help_n, help_move = raw ft moved toward the rim), closeouts
  (co_n, speed, distance, outcome residual), beaten. `holes_metrics.py` def_cover (space a defender denies, model).
  `epv_offball.py` defensive ghost credit (EPV with vs without a typical defender; split-half r 0.44).
  BOWEN (`world_model.py`): observed defender position vs typical (scheme-conditioned) position, execution depth
  split-half r 0.83 and following movers across teams (r 0.67); full-season only, so not usable as a point-in-time
  feature here. pnr.py: coverage labels; roller tags are not measured.
- **Proposed:** context-adjusted help response on drives (how far an off-ball defender collapses toward the driver
  relative to what geometry, his assignment and his man's threat predict). Roller tags: 2,700–5,000 rolls a season,
  one or two tag opportunities per defender per week; too sparse for a player test at this sample.
- **Data:** drive detection (holder ≥ 20 ft → ≤ 10 ft from rim within 3 s), assignments (matchups.py), fresh
  coordinates for driver and helpers, man's shooting threat from earlier games.
- **Confounders:** scheme (team help rules), the helper's man (leaving a shooter is costly, leaving a non-shooter is
  correct), helper's starting spot, driver quality, lineup, and assignment errors. More help is not better help.

### Positioning relative to ball, basket, teammates, threats
- **Existing:** BOWEN execution depth (observed vs typical position), gravity (defense's extra lean toward an
  attacker vs the MAE ghost; split-half 0.90), holes openness/reach (offense), def_cover (defense), offball EPV credit.
- **Proposed:** nothing new. Area is already covered by observed-vs-typical measures; a genuinely optimal-positioning
  model would need a counterfactual value model validated against outcomes, which is not available.
- **Confounders:** typical ≠ optimal; scheme and role define most of the position; ghost blur biases distances by spot.

### Cutting: timing, separation, defender reactions, opportunities for teammates (incl. unfed cuts)
- **Existing:** `tracking_metrics.py` cuts (≥ 10 ft closer to the rim within 1.2 s, ending ≤ 8 ft) and cut_fed
  (cutter gets the ball within 1 s). Gravity and the offball ghost credit capture general attention and value, not
  per-cut effects. Nothing measures what an unfed cut does for teammates.
- **Proposed:** cut decoy value: change in teammates' open space (holes open_i, excess space within 5 ft of each of
  the other four attackers) from cut start to 0.4 s after the cut ends, relative to what the situation predicts;
  plus defenders drawn toward the cutter and separation at the rim (descriptive).
- **Data:** holder sequence, cutter and defender coordinates, the holes field (a model value: predicted openness,
  not realized outcome), assignments.
- **Confounders:** where the cut starts, ball location, team spacing (regression to the mean of open space),
  play calls (designed cuts), the defender's scheme, and the fact that openness is a model of space, not points.

### Passing sequences: earlier pass creating an advantage realized by a later pass
- **Existing:** `epv_credit.py` already credits every pass with its EPV change (move credit lands on the passer),
  pot_ast (pass → shot within 3 s, with xFG), drive_kick, holes h_create (space created during a touch).
- **Proposed:** not implemented. A "hockey-assist advantage" measure (pass k raises openness, pass k+1 realizes
  it) overlaps almost entirely with the EPV move credit of pass k plus pot_ast of pass k+1, and needs reliable pass
  detection through ball dropouts (ball fully observed in only 57% of sampled frames).
- **Confounders:** play design, receiver skill, ball-tracking gaps, and possession length.

### Selected (at most two)
1. **CUT**: cut decoy value (offense; mechanism: a hard cut pulls defenders and opens teammates even unfed).
2. **HELP**: context-adjusted drive help response (defense; mechanism: collapsing on a drive protects the rim at a
   cost; the measure is observed tendency beyond context, not optimal help).

## 2. Automated input checks (`offball.py`, `offball_quality.py` → results/offball/quality.json; no outcomes read)

| Check | CUT (31,326 cuts) | HELP (18,839 drives, 75,356 helper rows) |
|---|---|---|
| team/possession consistency (actors in the right lineups, both teams resolved) | 87.4% (failures: cutter's defender unassigned 12.6%) | 100% |
| response frame in the same contiguous run | 87.7% | by construction (drive end inside the holding segment) |
| implausible movement (> 35 ft/s between frames) | 0.3% (p99 23 ft/s) | 0.2% |
| actors directly observed at all key frames | cutter 99.2%, his defender 95.4% | driver and helper 89.5% |
| assignment posterior (median) / assignment = nearest | 0.75 / 70% | 0.87 / 72%; helper assigned to driver 3.9% (excluded) |
| detected at 2.5 Hz | 84% | 82% |
| player mean response, 2.5 vs 5 Hz (P1+P2) | r 0.92 (176 players) | r 0.97 (323) |
| player mean, high-confidence assignment only vs all | r 0.88 | r 0.98 (nearest-attacker assignment: 0.95) |
| player mean, fully observed frames only vs all | r 1.00 | r 0.98 |
| eligible after checks | 23,974 | 72,310 |

Pass sequences (28 sampled games): implied ball speed between same-team holders median 27 ft/s, p99 54 ft/s
(plausible), but 25% of holder changes inside an offensive possession go to a defender (deflections or nearest-player
holder errors). This is why the passing-sequence measure is not attempted. Only 1.4% of detected cuts are fed within
1 s: the holder rule (ball within 3.5 ft and below 8 ft) misses many catches at the rim, so `fed` is not used.

**Limits of automated validation.** These checks establish internal consistency (lineups, timing, plausible motion,
stability to sampling, assignment and interpolation). They cannot establish that a detected "cut" is what a coach
would call a cut, that a defender's move was a help decision rather than a rotation call, or which help was correct.
Results are about the measures as defined by these rules.

## 3. Frozen evaluation (committed before any outcome, reliability or player-level measure value is computed)

Periods (regular season, by date): P1 2026-01-19 – 02-28; P2 03-01 – 03-22; P3 03-23 – 04-12. P3 was already
the test window of SCREEN_NAV (a different measure); it is reused, and all periods were used to build the inputs.

**Eligibility.** CUT: team-consistent, response frame present, cutter's defender assigned, max speed ≤ 35 ft/s.
HELP: team-consistent, max speed ≤ 35 ft/s, helper not assigned to the driver.

**Measures** (computed only from games in the feature window W):
- CUT: expected `space` from gradient boosting on c_rim, c_y, c_speed, h_rim, ball_x, ball_y, c_gap, d_paint,
  mates_open0, A0, shot clock, period, seconds into possession (5 game folds, cross-fit inside W); residual → ridge on
  one-hot cutter, cutter's defender and holder (penalty by game-fold CV from {3, 10, 30, 100, 300});
  CUT = cutter coefficient (units of teammates' open space).
- HELP: expected `collapse` from gradient boosting on j_drv, j_rim, j_side, j_y, man_rim, man_corner, man_gap,
  drv_speed, drv_rim0, dur, shot clock, period, seconds into possession, the man's 3PA per 36 (game logs before W
  ends) and the defending team's mean collapse in W excluding the player; residual → ridge on one-hot helper,
  driver and man; HELP = helper coefficient (ft collapsed beyond expectation). Not "good help": an observed tendency.

**Prediction (claim 1).** Rows: CUT = one per eligible cut; HELP = one per drive with ≥ 3 eligible helper rows.
Primary target: calibrated cross-fit EPV v3 change from event start (cut start / drive start) to +2 s (nearest EPV
frame within 0.4 s; model-predicted outcome, not realized). Secondary: possession points (realized), and the
event's own response (space / mean collapse).
- A: event context (the measure's context features; HELP: driver speed, rim distance, duration, shot clock and the
  helpers' mean j_drv, j_rim, man_gap) + actors' existing statistics from W: DARKO (o_dpm for cutter, holder and
  driver; d_dpm for helpers; last value before W ends), box per 36 (cutter: pts, ast, fg3a, fga, oreb, mpg; helpers:
  stl, blk, dreb, pf, mpg; driver: pts, fta), existing tracking rates (cutter: cuts per 100 off-ball frames,
  cut_fed share, off-ball gravity, off-ball EPV credit; helpers: help_move per help, beaten per game, closeout
  residual per closeout, defensive off-ball EPV credit), opportunity (log 1 + events in W, events per game).
  HELP drive rows use the mean over the helpers.
- B: A + the measure (cutter's CUT; mean HELP of the drive's helpers). Players without W events get 0.
- Fit on P2 rows with W = P1; test on P3 rows with W = P1+P2. Ridge on standardized features, scaler and penalty
  ({1, 10, 100, 1000}, game-fold CV) fit on training rows only; missing values filled with training means.
- Metric: ΔMSE = MSE(B) − MSE(A) on P3; paired bootstrap over P3 games (2,000, seed 0). Minimum useful: ΔMSE ≤
  −0.1% of MSE(A) with upper CI < 0.
- Negative control preserving team and role: B with each player's measure replaced by that of a random other
  player on the same team in the same role tercile (CUT: cuts per game in W; HELP: dreb per 36), 20 permutations.
  B must beat the control mean ΔMSE.

**Repeatability (claim 2), P1+P2 only.** Each player's games alternated into halves; measure per half (expected
model cross-fit on all P1+P2 events, ridge per half with the full-window penalty). Pearson r over players with ≥ 25
cuts (CUT) or ≥ 60 helper rows (HELP) in each half; bootstrap over players (2,000, seed 0). Comparators: raw mean
response; placebo preserving team and role context (CUT: cut credited to a random other off-ball attacker on the
floor; HELP: helper labels shuffled among the drive's eligible helpers), 20 draws; team-centred measure.
Chronological: W = P1+P2 vs W = P3 measure, same thresholds (computed with the test).

**Transfer (claim 3), P1+P2.** Measures computed separately on two fixed opponent-team groups (seed-0 split);
CUT: with the player's most frequent holder vs other holders; HELP: drives by high- vs low-assist drivers (driver's
ast per 36 in P1+P2 above / below the median). r over players with ≥ 15 cuts / ≥ 40 helper rows in each part.
Across teams: players meeting the threshold on two teams; "insufficient" if fewer than 10.

**Redundancy.** R² of the P1+P2 measure regressed (ridge, 5-fold CV over players) on the same player's existing
features listed in A (players with ≥ 50 cuts / ≥ 120 helper rows).

**Verdict rules (per measure).**
- *Unreliable*: split-half r lower CI ≤ 0.2, or r exceeds the placebo mean by ≤ 0.2.
- *Redundant*: reliable, but cross-validated R² on existing features ≥ 0.5.
- *Useful descriptive information*: reliable and not redundant, but fails any of: primary prediction criterion,
  beating the team/role control, opponent transfer CI lower > 0, chronological r CI lower > 0.
- *Promising enough for a separate DUNCAN-prior experiment*: all of the above pass.
No other measures, targets, windows or model classes will be tried.

## 4. Results (`offball_eval.py`; dev → eval_dev.json, test run once → eval_test.json)

Implementation note: the first dev run stopped with an error before any result (some per-game off-ball credit
entries lack the defensive keys); missing keys now count as 0. No other change to the frozen protocol.
Eligible events: CUT 8,402 / 7,358 / 8,214 and HELP rows 25,384 / 21,992 / 24,934 in P1 / P2 / P3.

| | CUT (cut decoy space) | HELP (drive help beyond context) |
|---|---|---|
| split-half r, P1+P2 (95% CI, players) | 0.26 (0.07, 0.44; 91) | **0.49** (0.34, 0.60; 161) |
| raw response, no context | 0.41 (0.22, 0.57) | 0.72 (0.63, 0.78) |
| placebo preserving team/role (mean, range) | 0.22 (−0.09, 0.38) | 0.10 (0.00, 0.20) |
| team-centred | 0.16 (−0.05, 0.36) | 0.50 (0.37, 0.61) |
| chronological P1+P2 → P3 | 0.23 (0.02, 0.43; 96) | **0.53** (0.42, 0.63; 172) |
| transfer: opponent-team groups | 0.33 (0.20, 0.45; 166) | 0.43 (0.32, 0.53; 231) |
| transfer: main holder vs others / high- vs low-assist drivers | 0.21 (0.02, 0.39; 78) | 0.41 (0.28, 0.52; 256) |
| transfer across teams | insufficient (0 players) | insufficient (2 players) |
| redundancy: CV R² on existing player features | −0.06 (107 players) | 0.47 (185 players) |
| P3 ΔMSE, primary (EPV change over 2 s) | −0.010% (CI −0.04% to +0.02%) | +0.004% (CI −0.05% to +0.06%) |
| beats team/role control | yes, by a negligible margin | no |
| P3 ΔMSE, possession points | −0.012% (CI spans 0) | +0.057% (CI spans 0) |
| P3 ΔMSE, the event's own response | −0.22% (CI spans 0) | −0.27% (CI −0.67% to +0.13%) |

Neither measure meets the minimum predictive improvement (−0.1% with the CI below 0) on any target.

## 5. Verdicts

- **CUT: unreliable.** The context-adjusted residual is barely more repeatable than a placebo that credits the
  same cuts to a random teammate on the floor (0.26 vs 0.22), and loses most of it when centred on team. Raw cut
  space is moderately stable (0.41), which is mostly where and with whom a player cuts. No predictive value.
- **HELP: useful descriptive information.** A player's tendency to collapse on drives beyond what geometry, his
  assignment, his man's shooting threat, the driver and team help level predict is repeatable (split-half 0.49,
  forward in time 0.53), survives team-centring, and transfers across opponents and driver types. About half of it
  is already explained by existing features (R² 0.47, near the 0.5 redundancy line). It adds nothing to predicting
  the drive's EPV change or points beyond the baseline, and does no better than swapping in a same-team, same-role
  player's value. It describes a consistent behaviour, not shown to be valuable, and not shown to be good help
  (help has a cost on the man left open, which this measure does not value).
- **Qualification (added later, HELP2.md "Action definition audit"):** `collapse` is relative closure; on 2025-26 its
  mean is mostly the driver's movement (+5.9 ft vs the defender's own −0.7 ft). HELP describes how much drivers end up
  closer to a defender plus his own movement toward them, not purely a help action. The numbers above are unchanged.
- Neither is a candidate for a DUNCAN-prior experiment. Positioning (BOWEN, gravity) and passing (EPV move credit)
  were judged already covered or not measurable reliably (holder errors), so this is not a verdict on tracking-derived
  skill in general, and the NAV result remains specific to that one screen proxy.

Limits: automated checks only (no human labels); one season of development data reused across many analyses;
EPV is a model value, and points per possession are too noisy at this sample for any per-event baseline to beat a
constant by much; no causal or optimal-positioning claim is made.
