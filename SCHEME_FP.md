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

## Results (2026-12-11, after the protocol above, cee016b; code e.g. actions.py, scheme_fp.py; `results/scheme/fp.json`)

**Implementation note, fixed before any result:** the ball holder drops out mid-dribble in about a quarter of frames,
so holding runs bridge gaps of ≤ 1 s when the same offensive player holds on both sides.

**Data:** 116,849 half-court possessions in 2025-26 and 53,801 in 2026-27. Tokens per 100 possessions in 2025-26:

| token | per 100 | token | per 100 | token | per 100 |
|---|---|---|---|---|---|
| PASS_SWING | 78 | OFFSCR | 13 | ISO | 8 |
| CUT | 66 | SHOT_MID | 13 | POST | 6 |
| DRIVE | 34 | SHOT_RIM | 12 | DHO | 5 |
| BS | 31 | PASS_KICK | 10 | | |
| PASS_OTHER | 27 | PASS_SKIP | 8 | | |
| SHOT_3 | 24 | PASS_ENTRY | 8 | | |

**F1 (primary) fails.** Identifying a team from half its games (odd vs even):

| | games per half | action fingerprint | box-score style |
|---|---|---|---|
| 2025-26 | 20 | 72% | 82% |
| 2026-27 | 9 | 40% | 25% |

Pooled difference +0.03 (CI −0.10 to +0.15). The action fingerprint identifies teams well above chance (3%), but no
better than nine box-score style stats. It does better with fewer games and worse with more.

**F2: team fingerprints do not carry across seasons.**
- Against the 30 teams of 2025-26, a team's own 2025-26 fingerprint is the closest match to its 2026-27 one for only
  7% of teams; its median rank is 11.5 of 30.
- Coach change: +0.24 on distance (CI −0.57 to +1.16). Roster continuity: −1.19 (CI −3.17 to +0.61). Neither is
  established.
- Six offseason coach changes: CHI, DAL, MIL, NOP, ORL, POR.
- **Caveat that may explain much of F2:** the two seasons come from different data providers (Game Pulse vs
  CourtSketch) and different parts of the season (January–June vs October–November). Token rates shift
  league-wide between them, so cross-season distance mixes scheme change with measurement change. F2 cannot
  separate them.

**F3: what a player does travels with him.** Shares of each player's holding runs and passes (≥ 300 runs in both
seasons; 163 stayers, 41 movers):

| share | r stayers | r movers | difference CI |
|---|---|---|---|
| ball screens as handler | 0.91 | 0.81 | −0.01 to +0.23 |
| DHO share of passes | 0.82 | 0.74 | −0.06 to +0.25 |
| drives | 0.80 | 0.83 | −0.14 to +0.10 |
| post-ups | 0.52 | 0.68 | −0.37 to +0.05 |
| isolations | 0.50 | 0.51 | −0.26 to +0.27 |

**What this says.**
- A player's action mix (how often he drives, posts, isolates, handles ball screens, hands off) belongs to the
  player. Movers keep it almost as well as stayers.
- Together with SCHEME_SEASON Part A, this splits the scheme question:
  - **what** a player does travels with him;
  - **how well his passing and shot-vs-pass decisions grade** (DQ) does not, and takes on the new team's level.
- The scheme shows up in the value of the options around a player, not in his own action choices.
- Team-level fingerprints are measurable within a season but not better than box-score style, and the cross-season
  test is confounded by the provider change.
- A scheme-aware value model should condition on the team's option structure (who is open, where, after which
  action), not on its action counts.
