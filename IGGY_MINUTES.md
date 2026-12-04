# IGGY v0: minutes redistribution when players are absent (2026-11-27)

Code `iggy_minutes.py` (+ `iggy_failures.py`); outputs `results/iggy/` (minutes.json, examples.json, failures.json,
failure_summary.json, minutes_predictions.parquet on the PC). Provenance in minutes.json.

## Task and rules

- **Unit:** (game, team), regular season. **Candidates:** players with a game for the team in the previous 30 days.
- **Rotation player:** ≥ 10 min/game over the team's previous 10 games *of the same season* (0 for games missed).
- **Absence:** a rotation player who did not play. The realised absent set is supplied as a scenario input.
  It includes information unavailable in a genuine pregame forecast; the size of that advantage is unmeasured.
- **Conditional evaluation:** histories use games before the date, but rotation absences are inferred from actual participation, not archived pregame reports. This is not an end-to-end pregame forecast. The first 10 games of each season are not covered
  (there is no in-season rotation to start from; no preseason data).
- **Feasible rotation:** absent players 0; 0 ≤ m ≤ min(44, max(recent, 10) + 14); total 240 regulation minutes
  (overtime games rescaled); water-filling projection.
- **Split (season end years):** train 2021-24, select on 2025, test 2026 + 2027 to date.

## Results (test, mean absolute minutes error per non-absent candidate)

| Model | No absence (7,496) | One absence (11,442) | Two or more (15,328) |
|---|---|---|---|
| B0 recent minutes, renormalised | 5.42 | 5.64 | 6.47 |
| B1 + availability, start rate, rank, absent minutes | 4.04 | 4.52 | 5.66 |
| B2 + own history in past games without the same teammate | 4.04 | **4.50** | 5.58 |
| B3 + role similarity (box-score role vectors) | 4.03 | 4.51 | 5.59 |

- B2 − B1 on absence games: −0.050 min (95% CI −0.065..−0.036). Absence history helps, a little.
- B3 − B2: +0.0029 (−0.0062..+0.0118). **No detectable improvement from player roles** at this stage.
- Selected by the pre-set rule (validation single + multi MAE): B3, by 0.01 over B2. They are statistically
  indistinguishable, so **B2 is the working baseline**: simpler, and it needs no role vectors in scenarios.

## Team results conditional on observed absences (2025-26, 822 games)

| Minutes used with point-in-time DUNCAN ratings | Log loss |
|---|---|
| naive: recent minutes, absent players still in | 0.5885 |
| B0: absent removed, renormalised (simple additive baseline) | 0.5772 |
| **B2 working baseline** | **0.57086** |
| B3 selected rotation | 0.57074 |
| realised minutes (*diagnostic upper reference only, not pregame*) | 0.5741 |

The corrected run scores each model separately (details below). Realised minutes are not an upper bound here: they include garbage time
(the trailing team empties its bench), so they partly encode the result.

## Failure analysis (test, non-absent candidates; `failure_summary.json`)

| Failure | Rows | Share of total error | MAE |
|---|---|---|---|
| predicted ≥ 5 min but did not play (coach's decision, or an injury below the rotation threshold / not reported) | 2,630 | 14.4% | 9.2 |
| big upward swing (actual ≥ predicted + 12) | 1,502 | 14.9% | 16.6 |
| big cut (actual ≤ predicted − 12: blowout, foul trouble, in-game injury) | 623 | 5.9% | 15.8 |
| no recent minutes (new arrival, return from injury) | 98 | 0.8% | 13.1 |

Blowouts matter little on average (MAE 4.83 for games decided by 0–10, 5.02 for 20+). Next fixes, in order:
injury-report availability for non-rotation players; a returning-player rule; a playing-time prior for new arrivals.
No synergy terms until this baseline is improved (per the goal).

## Example predictions

`results/iggy/examples.json`: 40 test team-games with each player's recent minutes, prediction and actual minutes.
`failures.json`: the 40 largest errors.

## Corrected evaluation (2026-11-27)

Role normalization is now fitted only on training-period vectors (before 2024-08-01), not the validation/test period.
The development dataset is capped before 2026-11-27 to protect prospective games. Original outputs were preserved
in `review/fixes-20261127/` on both machines. The selected B3 arm and working B2 baseline are scored separately.

All numbers below are **conditional on observed rotation absences**, with rolling calibration on earlier blocks:

| Arm | Games | Log loss | Difference vs B0 (95% paired game-bootstrap CI) |
|---|---:|---:|---|
| B0: remove absent players, redistribute recent minutes | 822 | 0.57718 | — |
| B2: absence-history working baseline | 822 | 0.57086 | −0.00632 [−0.01097, −0.00174] |
| B3: role features, selected on validation | 822 | 0.57074 | −0.00644 [−0.01087, −0.00176] |

B3 minus B2: −0.00012 [−0.00072, +0.00051]. No clear incremental role-feature gain.
B2 single-absence minutes MAE remains 4.502; multiple-absence MAE 5.583.
These corrections preserve useful conditional predictive evidence. They do not validate future availability prediction,
causal absence effects, or unseen roster swaps. End-to-end performance requires archived pregame availability inputs.

## Pregame availability benchmark (AVAIL_BENCH.md, run 2026-12-04)

**Retrospective development evidence, not prospective validation.** Protocol fixed 2026-11-28 before any result;
run on the PC exactly as written (`avail_bench.py`, output `results/avail/avail_bench.json`, log `run.log`).

**Reproduction gate: passed.** The PC rebuild of frozen B2 reproduced `results/iggy/minutes.json` exactly: test rows
none 7,496 / single 11,442 / multi 15,328; MAE B0 5.415 / 5.642 / 6.465 and B2 4.035 / 4.502 / 5.583 (identical);
231,832 game/team/player keys unique on both sides, all matched one-to-one, max per-row difference 0.0 minutes.

**Coverage.** 687 report dates, all with a valid report (133 re-fetched to an earlier report); minimum as-of lead before
the first tip 45 minutes. Eligible games: validation 2024-25 1,013 of 1,071; test 2025-26 + 2026-27 (before 2026-11-27)
1,127 of 1,185. 31,657 listed rows matched to candidates (8 via the first-name fallback); unmatched listed rows: Out 13,939
(listed players with no matching candidate row: not in the 30-day candidate set or not matched by name; not broken down further), questionable 522,
available 285, doubtful 101, probable 84.

Team forecasts on the 1,127 test games (DARKO DPM ratings for every arm, logistic fit on validation):

| Arm | Log loss | Margin RMSE | Minutes MAE (all candidates) |
|---|---:|---:|---:|
| P_none (recent minutes, no report) | 0.59764 | 14.537 | 7.967 |
| P0 (proxy of live fixed-share rule) | 0.58915 | 14.331 | 5.181 |
| B2 (frozen IGGY B2, pregame Out set) | 0.59037 | 14.361 | 5.303 |
| L1 (new) | 0.59031 | 14.345 | 4.974 |
| L2 (new) | 0.59044 | 14.347 | 4.783 |

- **Primary, B2 − P0: +0.00122 [−0.00296, +0.00534]. B2 does not improve** on the fixed-share proxy pregame (CI
  includes 0; point estimate slightly worse).
- Secondary: P0 − P_none −0.00849 [−0.01538, −0.00120] (the injury report helps under fixed shares); L1 − P0 +0.00116
  [−0.00036, +0.00273]; L2 − B2 +0.00006 [−0.00356, +0.00365]. L1/L2 are new models, not evidence about B2.
- Status table (rotation players, test): listed Out play 0.1%, doubtful 1.1%, questionable 56.2%, probable 96.4%,
  unlisted 95.6%; train 2023-24 similar (questionable 54.4%, doubtful 2.6%).

The conditional gain of B2 (given realised absences, above) does not carry over to pregame win probabilities when the
absent set comes from the report. Limitations as in AVAIL_BENCH.md: report posting lag unmeasured (45-minute margin
assumed), DARKO history point-in-time status unverified (AUDIT I6), P0 is a proxy (DARKO projected minutes not
archived), and IGGY design choices were made on overlapping development data. The prospective test is the
`iggy-b2-shadow-1` series (IGGY_SHADOW.md).
