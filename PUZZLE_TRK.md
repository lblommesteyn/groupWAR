# Pieces and puzzles from tracking: protocol (recorded 2026-12-11, before any result)

## Framing

- **Pieces:** players. A piece has a shape (its player-owned style) and a quality.
- **Puzzle:** a team's system, meaning the actions it calls.

Earlier work established the player-owned shape dimensions (SCHEME_FP F3, SPATIAL G1): drive, post, iso, ball-screen
handler and handoff shares; cutting; finding space; open at the catch. This study measures the puzzle from tracking
actions (actions.py tokens) and asks four questions:
- how systems adapt to the defense they face;
- how they evolve through a season;
- whether pieces that fit the puzzle play better;
- one coach-move case study.

## Data (fixed now)

- **Tracked games:** 2025-26 from 2026-01-19 (holes frames, 645 games) and 2026-27 to 2026-11-22 (245 games).
- The 59 live-captured games from 2026-11-28 on are reserved (HOLDOUT) and excluded.
- **Offense action mix per team-game:** the 15 actions.py tokens per 100 half-court possessions.
- **Defensive coverage scheme of a team-season:** from pnr_v3 ball screens the team defends:
  - mean screener's-defender depth (depth_c; drop > 0);
  - mean gap to the handler (gap_c);
  - mean on-ball attachment (attach_c).
  Computed leave-one-game-out when used for an opponent.
- **Possession value:** calibrated EPV at the last offensive hold (as SPATIAL G2), and the expected value from
  DUNCAN-2 ratings of the ten players (2026-04-19 snapshot for 2025-26; the 2026-11-25 live ratings for 2026-27).
  The residual is EPV minus that expectation.

## P1 (primary): offenses adapt their action mix to the coverage they face

- **Model:** for each team-game and each token, the deviation from the team's season mean (z within token),
  regressed on the opponent's three coverage measures (z). One pooled multivariate regression, 15 tokens × 3
  measures.
- **Statistic:** the sum of squared t-statistics across the 45 slopes.
- **Null:** permute opponents' coverage vectors across games within each season, 2,000 permutations.
- **Pass:** permutation p < 0.05 in 2025-26. 2026-27 is reported as a replication.
- **Secondary:** the largest individual slopes with CIs (e.g. ball screens and isos against deep drop).

## P2: some coaches adapt more, and does it pay

- **Team adaptiveness** (2025-26): the norm of the team's own P1 slopes. Ridge-shrunk toward league slopes, with λ
  fixed at the number of games per team.
- **Reliability:** split-half (odd/even games) r. Reported.
- **Payoff:** across teams, adaptiveness against the team's mean possession residual vs the coverage it faced.
  Exploratory, with 30 teams.

## P3: systems converge on what works

- For each team in 2025-26, an early window (games before 2026-02-28) and a late window (2026-03-01 to the end of
  the regular season).
- **Early value of each token:** mean possession residual on possessions containing it, minus the team's early
  mean.
- **Change:** late share − early share, per 100 possessions.
- **Primary for P3:** the pooled correlation across team × token between early value and change, with a team
  cluster bootstrap CI above 0 (teams do more of what worked).
- **Also:** league-wide regular-season to playoff change in the token mix (as SCHEME_SEASON B5, with all 15 tokens).

## P4: pieces that fit the puzzle

- **Demand:** for each tracked possession, the offense team's season demand vector (leave-one-game-out): ball-screen
  handler, drive, post, iso and DHO token rates per 100 possessions, plus cut rate.
- **Supply:** the five players' shape vector (leave-one-game-out): the summed per-player shares for the same
  dimensions, each scaled to rates with the player's own holding-run and pass counts.
- **Mismatch:** the Euclidean distance between the z-scored demand and supply vectors.
- **Primary for P4:** regress the possession residual (EPV − DUNCAN expectation) on mismatch, controlling for the
  five players' summed finds-space skill (SPATIAL OFF1), with a game-cluster bootstrap. The coefficient must be < 0
  with its CI below 0.

## P5: case study, Jamahl Mosley (ORL 2025-26 → NOP 2026-27)

Distance from NOP 2026-27's action fingerprint (SCHEME_FP's fingerprint) to ORL 2025-26 and to NOP 2025-26. The
provider change between seasons (SCHEME_FP F2 caveat) is shown by also reporting the same distances for all 28 other
teams. Descriptive only.

## Not claimed

- Tokens are hand-built (SCHEME_FP), and coverage is continuous geometry, not labelled schemes.
- The 2026-27 tracking comes from a different provider.
- With 30 teams, P2's payoff test is exploratory.
- Nothing here changes DUNCAN-2.

## Results

To be added below this line after the runs, without changing anything above.

## Results (2026-12-11, after the protocol above, 25a2687; `results/puzzle/summary.json`)

The first attempt was killed (swap thrashing alongside another job), then rerun alone with the code unchanged.

**P1 (primary) passes: offenses change their action mix with the coverage they face.**
- 2025-26: statistic 551 against a permutation-null median of 41, p < 0.0005, over 1,276 team-games.
- 2026-27 replication: 261 against 44, p < 0.0005, over 492 team-games.
- The largest slopes are on ball screens and off-ball screens, against screener-defender depth (+) and gap (−) in
  both seasons. Depth and gap are strongly collinear, so the individual slopes (±2–3 SD) offset each other and are
  not interpretable one by one. The joint test, which keeps that collinearity in its null, is the claim.

**P2:**
- Team adaptiveness has split-half r 0.38 across 30 teams. Some teams adapt consistently more than others.
- Its link to payoff is r −0.14 (exploratory): no sign that adapting more pays.

**P3 fails:**
- Teams do not shift toward the actions that worked for them early in the season: r −0.03 (CI −0.14, +0.08), 430
  team × token pairs.
- Regular season to playoffs, per 100 half-court possessions:

  | action | regular season | playoffs |
  |---|---|---|
  | ball screens | 30.5 | 36.5 |
  | isolations | 7.3 | 9.3 |
  | off-ball screens | 12.7 | 15.7 |
  | handoffs | 5.1 | 6.7 |
  | drives | 33.4 | 36.8 |
  | post-ups | 6.1 | 5.2 |
  | mid-range shots | 12.2 | 14.3 |

**P4 fails, in the wrong direction.**
- Lineup-system mismatch is +0.0020 per SD (CI +0.0005, +0.0035): more mismatch goes with slightly *better*
  possessions.
- Over the same possessions, the lineup's summed finds-space skill is +0.018 per SD.
- The mismatch measure is a distance, so it cannot tell a lineup with more creation than the system calls (likely
  good) from one with less (likely bad). A directional version (surplus vs deficit per action) would be a new,
  separately registered test.

**P5 (Mosley, descriptive):**
- NOP 2026-27's fingerprint is closer to Mosley's ORL 2025-26 (distance 5.06) than to NOP's own 2025-26 (5.63) or the
  median other team (5.84).
- ORL 2025-26 ranks 10th closest of 30, so this is a lean, with the provider change as a caveat.
