# Offensive scheme fingerprints from tracking: protocol (recorded 2026-12-11, before any result)

## Why

SCHEME_SEASON Part A found that the passing and gravity traits mostly belong to the team: players who move take on
their new team's level. To value players relative to their system, the system has to be measured first. This
turns every tracked half-court possession into a sequence of actions and builds a team fingerprint from them.

## Actions (fixed now)

Built from the half-court frames (holes.py, 5 Hz, offense attacking +x, rim at (41.75, 0)), the ball-holder
sequence in those frames, and existing event tables.

| token | rule |
|---|---|
| BS (ball screen) | pnr_v3 screens, at t0 |
| CUT | decisions_q cut decisions with cut = true |
| DRIVE | inside one holding run, the holder's rim distance falls by ≥ 8 ft within ≤ 3 s and ends ≤ 12 ft |
| POST | a holding run with the holder 4–16 ft from the rim for ≥ 1.5 s, mean speed < 4 ft/s |
| ISO | a holding run ≥ 5 s with no BS in it |
| OFFSCR (off-ball screen) | a non-holder S moving < 3 ft/s, within 4 ft of the defender assigned (matchups.py) to another non-holder C, with C moving > 8 ft/s within 6 ft of S. Consecutive frames form one event; the same S and C within 2 s is the same event. |
| DHO (handoff) | a pass (holder change within the team, ≤ 2 s gap) with passer and receiver ≤ 5 ft apart at release |
| PASS_ENTRY | other passes: receiver ≤ 15 ft from the rim, passer ≥ 18 ft |
| PASS_KICK | other passes: passer ≤ 12 ft, receiver ≥ 22 ft |
| PASS_SKIP | other passes: both ≥ 20 ft from the rim, \|Δy\| ≥ 25 ft |
| PASS_SWING | other passes: both ≥ 18 ft |
| PASS_OTHER | remaining passes |
| SHOT_RIM / SHOT_MID / SHOT_3 | aligned tracked shots (shot_times), zone from the shot features (three; distance ≤ 4 ft is rim) |

A possession's sequence is its tokens in time order.

## Fingerprint (fixed now)

For a team over a set of games:
- **(a)** the rate of each of the 15 tokens per 100 half-court possessions, standardised across team-sets in the
  same comparison;
- **(b)** transition probabilities between consecutive tokens among the 8 action groups (BS, DHO, DRIVE, POST, ISO,
  OFFSCR, CUT, PASS = any PASS_*), each row normalised. Rows with < 30 transitions are filled with the league
  row.

Distance between fingerprints: Euclidean on (a) concatenated with (b) multiplied by 3, so the two parts carry similar
weight. The weight is fixed here, not tuned.

## Claims

**F1 (primary): the action fingerprint captures more scheme than the box score.**
- Within each tracked season, split each team's games into odd and even halves.
- Identify each half among the 30 teams by nearest fingerprint, from the other half.
- Compare with the same identification using the nine box-score style stats of SCHEME_SEASON Part B on the same
  games.
- Pass if the fingerprint's accuracy exceeds the box-score accuracy in both seasons, with a paired bootstrap over
  teams (CI of the difference above 0) on the two seasons pooled.

**F2: what carries a scheme across seasons.** For each team, the distance between its 2025-26 and 2026-27
fingerprints, regressed on head-coach change (yes/no) and roster continuity (share of 2026-27 tracked minutes
played by players on the team's 2025-26 roster).
- The coach-change list comes from public coaching records, is compiled before F2 is computed, and is recorded in
  the results.
- Expected: a coach change increases the distance. Few teams change coaches, so this is reported with its CI and is
  likely underpowered.

**F3: player or scheme for action usage.** For each player with ≥ 300 holding runs in both seasons:
- his shares of holding runs that become DRIVE, POST, ISO or BS (as the handler), and the DHO share of his passes;
- for each share, Part A's stayers-vs-movers test (r difference, bootstrap CI) and the movers' new-team
  coefficient.

## Not claimed

- The token rules are hand-built and not validated against film. Synergy-style play types are not available to
  check them.
- 2025-26 tracking covers January to June and 2026-27 covers to 2026-11-22, so the two seasons' fingerprints come
  from different parts of the season. SCHEME_SEASON B2 shows style moves slowly within a season.
- Nothing here changes DUNCAN-2 or any live forecast.

## Results

To be added below this line after the runs, without changing anything above.
