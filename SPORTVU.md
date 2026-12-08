# SportVU 2015-16: two tracking tests on an independent system — protocol (recorded 2026-12-07, before any result)

## Data

- The 2015-16 SportVU public release (636 games, 27 Oct 2015 – 23 Jan 2016; `D:\sportvu-2015`, sealneaward mirror).
- Converted by `convert_sportvu.py` to the archive layout every tracking script reads:
  - 5 Hz frames, moments deduplicated by timestamp;
  - centre-court coordinates;
  - `metadata.json` with the home and away team ids.
- The conversion must pass the TRACKING_FORMAT.md checks before either test runs.
- Ratings, stints and box scores: the 2013-16 files from FRESH1516 (scores rebuilt; `stint_checks.py` passes).
- No live data and no 2019+ data are used.

## Test A: the duncan-3 mover rule on the 2016 trade deadline (run now)

**Event.** 2016 deadline, cutoff 2016-02-18:
- Movers are flagged at transaction time, as `corrected_movers.py`: last team = the team with the most
  possessions (≥ 300) in the 300 days before the cutoff; current team from `transactions.json`, which starts
  2015-07-01.
- Post window: the cutoff to the end of 2015-16, playoffs included (as the other deadline events).

**Tracking inputs (all SportVU tracking is before the cutoff).**
- BORIS: possessions from `archetypes.py` on the SportVU archive. The offensive mixture is refit on them
  (`archetype_mix.prep` / `fit`, same K). Each player's mix = his mean membership over ≥ 60 possessions.
- BOWEN: trajectories from `traj_export.py`. Attacker descriptors use `chrono_reps.py`'s recipe, with box rates from
  `gamelogs_1316` before the cutoff (rim attempts are not in those logs and are set to 0 for everyone).
  `world_model.py` is run with `WM_CUT=2016-02-18`, cross-fit within SportVU, default settings.
- Team scheme depth, role crowding and the z-scores: exactly as `corrected_movers_trk.py`.

**Ratings and arms.**
- duncan-2 refit at the cutoff on 2013-16 stints, at λ 3000 and at the point-in-time λ (as the original).
- Arms:
  - flat (k = 0.5, duncan-2);
  - trk (the frozen rule, b = 0.15 / 0.15);
  - placebo (b = −0.15);
  - DARKO.

**Primary (as registered for the 2027 test).** trk − flat stint R² on post-deadline stints with a transaction-time
mover, λ 3000, game bootstrap 95% CI (2,000 draws, seed 0). The rule earns evidence only if the CI is entirely above 0.
Secondary: the same at point-in-time λ, the eligible-mover stratum, placebo − flat, and each vs DARKO.

**What it means.**
- This is a third event for a rule that rests on two (2026 deadline and offseason), on a different tracking system.
  It does not replace the registered 2027 test.
- A pass is supporting evidence.
- A fail with the placebo no worse than trk counts against the rule.
- With one event, a CI that spans 0 is the likely outcome.

## Test B: does tracking add to the rating? (specified now, run after a port)

**Question.** The paper's tracking-prior test asks whether tracking-described skills explain what the box prior
misses: multi-season RAPM minus the box prior, regressed on tracking descriptions, then added to duncan-2's prior.

**Porting needed first.** Its descriptors (`metrics2.describe2`, `player_games.py`) need shot and event alignment from
the live feed's stats events, which SportVU lacks in that form. A port maps the release's play-by-play CSVs to those
events; it will be checked on its own before use.

**Primary.** Stint R² gain of duncan-2 + tracking prior over duncan-2:
- cutoffs from 2016-01-01 to 2016-01-23, with descriptors from tracked games before each cutoff;
- test stints: 2016-01-23 to 2016-04-13, so the test window is after all the tracking;
- block bootstrap; pass if the CI is above 0.

The exact cutoffs and the port's checks will be added here before it runs.

## Limits

- One event (Test A).
- A different tracking vendor and rate from the systems BOWEN and BORIS were built on.
- No 2015-16 rim-attempt counts.
- Tracking ends four weeks before the deadline.
- 2015-16 has been used twice before (FRESH1516, HILLCLIMB), both times for ratings, never for tracking.

## Test A results (2026-12-07; `results/sportvu/d3_2016.json`)

Inputs: 631 converted games, 111,548 tracked possessions; BORIS mix for 417 players, descriptors for 455; the scheme model
predicted every tracked possession and gave all 30 teams a scheme. 22 transaction-time movers (17 eligible); 22 with a
scheme change, 21 with a role-crowding score. The point-in-time λ came out at 3000, so the two λ rows are identical.

Stint R² gains in units of 1e-3, mover stints (primary stratum):

| arm | vs flat (95% CI) | vs DARKO (95% CI) |
|---|---|---|
| **trk (frozen rule)** | **+0.035 (−0.065, +0.142)** | −1.19 (−3.17, +0.81) |
| placebo | −0.049 (−0.156, +0.052) | −1.27 (−3.32, +0.70) |
| flat | — | −1.22 (−3.27, +0.77) |

Eligible-mover stratum: trk − flat +0.001 (−0.102, +0.105); placebo − flat −0.014 (−0.117, +0.088).

- **Primary fails** (CI spans 0). As expected for one event with 22 movers.
- trk lands above flat and placebo lands below it, the direction the rule predicts, but both are within noise. This is
  not evidence against the rule, and not evidence for it.
- The effect is tiny next to the gap to DARKO on these stints (about 1.2e-3, CI spanning 0): the mover rule moves the
  rating by a few hundredths of what DARKO's edge on movers is here.
