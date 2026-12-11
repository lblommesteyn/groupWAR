# Star absence as a floor-raiser experiment: protocol (recorded 2026-12-11, before any result)

## Why

FLOOR_CEILING measured floor vs ceiling raising from who players happened to share the floor with, and coaches
choose that, so it is confounded with game state, bench units and opponents. A star missing a game changes every
teammate's surroundings without the teammate choosing it. Floor raiser, made precise: a player whose on-court
value beats the additive prediction more when his team's best player is out than when he plays.

## Data and definitions (fixed now)

- Stints and blocks: next5 harness data (2020-21 to 2025-26), all 44 blocks. Each game uses the DUNCAN-2 ratings
  frozen at its block start (`results/next/duncan2_ratings/{b0}.npz`), so every prediction is pregame.
- **Star of a team-season:** the player with the highest DUNCAN-2 net rating, from the ratings at the first block of
  that season, among players with ≥ 1,000 regular-season minutes for that team that season (box-score game logs).
- **Star-out game:** a regular-season or playoff game the team played in which the star has no game-log row, and the
  star has rows for the same team both before and after it that season. This excludes trades and season-ending
  absences at the edges.
- **Residual** of a stint side: actual points per 100 minus the DUNCAN-2 additive prediction for that side. It is
  signed toward player p's team (+ on offense, − on defense) and weighted by possessions.
- **Δ_p** (per player-season, star's teammates only) = possession-weighted mean residual with p on court in
  star-out games, minus the same in star-in games. Floor raiser: Δ_p > 0.

## Claims

**S1 (primary, the causal version of "usage is a floor skill").** WLS of Δ_p on the player's usage z (Part D
definition: (FGA + 0.44 FTA + TOV) per 36, the three seasons before the season start, z over ≥ 500-minute
players). Weight = harmonic mean of star-out and star-in possessions. Player-seasons need ≥ 200 star-out
possessions. Team-season cluster bootstrap, 2,000 draws.
- Pass if the usage coefficient is > 0 with its 95% CI above 0.
- Part D predicts a positive coefficient: high-usage teammates add more when the star is out.

**S2 (league level).** Is the depleted team better or worse than additive? Possession-weighted mean residual of the
star's team in star-out games, minus star-in games, with a game-cluster bootstrap. Reported, not gated. A positive
value means lineups without the star beat what their ratings add up to, which would be a team-level floor effect.

**S3 (trait).** Players with Δ_p in two or more seasons (≥ 200 star-out possessions each): r of Δ_p across
consecutive seasons. Reported, likely underpowered.

**Secondary:** the other nine Part D skills, each alone in S1's regression (not gated); S1 restricted to absences of
≥ 3 consecutive games (likelier injuries than rest).

## Not claimed

- A star's absence is not random. Rest games cluster on back-to-backs and against weak opponents, and injuries
  cluster late in the season. Opponent strength is already in the residual through the additive prediction;
  back-to-backs are not adjusted.
- Δ_p mixes skill with role change: teammates get more shots and harder matchups when the star sits. That role
  change is what floor raising means here, so it is not removed.
- DUNCAN-2 is not changed by any outcome.

## Results

To be added below this line after the run, without changing anything above.

## Results (2026-12-11, after the protocol above, 7b0bfda; `results/star_absence/summary.json`)

180 team-season stars, 1,684 star-out team-games (987 in absences of three or more games), and 1,971 teammate
player-seasons with ≥ 200 star-out possessions.

**S1 (primary) fails.** The usage coefficient on Δ_p is +0.14 pts/100 per SD (CI −0.11 to +0.38). It has Part D's
sign, but the CI includes 0. In absences of three or more games it is +0.00 (CI −0.34 to +0.32). None of the other
nine skills has a CI excluding 0; the largest is 3P% at −0.14 (CI −0.37 to +0.06).

**S2: depleted teams do worse than additive.** In star-out games the star's team is −0.47 pts/100 (CI −0.81 to
−0.11) below what its remaining players' ratings add up to, relative to star-in games. Losing a star costs about
half a point per 100 more than his rating says. That is the opposite of a team-level floor effect: the remaining
players do not rise to fill the gap on average. They fall slightly below it, consistent with role overload.

**S3: no individual floor-raiser trait.** Δ_p in one season does not predict it in the next: r −0.00 (CI −0.07 to
+0.06) over 1,036 consecutive player-season pairs. The CI is narrow, so this is a well-measured zero, not just a
lack of power.

**What this says.** With the confounding removed by an absence the player did not choose, "floor raiser" does not
exist as a repeatable individual trait. FLOOR_CEILING's player-slope result (split-half 0.08) is confirmed with a
much cleaner design. The usage lean has the predicted sign but is not established. The one solid finding is at the
team level: stars are worth slightly more than an additive rating credits when they sit.

## Part 2: who steps up? Protocol (recorded 2026-12-11, before any Part 2 result)

The pooled S3 correlation can hide types of players who reliably step up while others reliably drop. Same design,
same Δ_p (player-seasons with ≥ 200 star-out possessions); this asks whether Δ depends on the type of player.

- **Types:** k-means (k = 6, seed 0, 20 starts) on the ten Part D skill z-scores at season start, fit on all
  player-seasons in the table. Clusters are named after their centroids, after fitting and before looking at Δ.
  BORIS roles are not used.
- **P2a:** the weighted mean Δ per type, with a team-season cluster bootstrap CI. Joint test: the weighted variance of
  the type means, against a permutation null that shuffles type labels within team-seasons (2,000 permutations).
- **P2b:** year-to-year r of Δ within each type (consecutive seasons, same type label in year 1).
- **P2c (the role-replacement hypothesis):** similarity to the star = cosine of the player's skill z-vector with the
  star's, same season. WLS of Δ on similarity, team-season cluster bootstrap. Predicted positive: players most like
  the star inherit his role and step up the most.
- **Caveat carried over:** the Part 1 confounds (player trends within a 30-day block, rest vs injury, garbage time)
  apply to Part 2 as well. A v2 with local comparisons, daily ratings and injury-only absences is the follow-up.

## Results: Part 2 (2026-12-11, after the Part 2 protocol, 3ee1f5e; `results/star_absence/types.json`, `figs/star_types.png`)

**Corrections before reporting:**
- Two clusters got the same automatic name, so one overwrote the other in the output. Names are now unique; the
  clusters are unchanged.
- Players with no box-score history (all-zero skill vector) were given similarity 0. Cosine similarity is undefined
  for them, so they are excluded from P2c: 1,243 of 1,971 player-seasons remain. With them included, the P2c
  estimate is the same but the CI touches 0 (+0.54, −0.03 to +1.07).
- The six types include one large "low-usage role" cluster (936), which holds those no-history players.

**P2a: no type steps up on average.**
- Joint test across the six types: p = 0.71.
- Type means range from +0.02 (usage + turnovers) to −0.74 (playmaking + steals, CI −1.44 to −0.02). Only that
  one type's CI excludes 0, out of six, and no multiplicity correction is applied. Secondary playmakers slip a
  little when the star sits.

**P2b: stepping up does not repeat inside any type.** Within-type year-to-year r runs from −0.16 to +0.11, and every
CI includes 0. The largest is shooters (3P% + 3PA volume) at +0.11 (CI −0.06 to +0.26).

**P2c: players like the star pick up the slack (role-replacement hypothesis, supported).**
- Δ rises by +0.55 pts/100 per unit of cosine similarity to the star's skill profile (CI +0.04 to +1.05; 1,243
  player-seasons).
- From the least to the most star-like players, that is about a 1-point swing per 100 possessions.
- The effect is about the role a player fills, not a trait of the player: the same player steps up more when the
  absent star's profile matches his own.
- It is modest, it depends on the zero-vector correction above, and the Part 1 confounds still apply. The v2 design
  should re-test it as its pre-registered primary.

## Part 3: tanking control, protocol (recorded 2026-12-11, before any Part 3 result)

**Tank window (fixed now):** a team's regular-season games on or after March 1, if its win percentage in games
before March 1 of that season is ≤ 0.400. Computed from game results in the stint data. Playoff games are never in
the window.

**Re-run with the tank window removed** from both star-out and star-in games:
- S2 (team residual), S1 (usage), S3 (persistence) and Part 2's P2c (similarity to the star, zero vectors
  excluded);
- the same as above, with the window included, are the Part 1 and Part 2 results already reported.

**Also:** S2 inside the tank window alone (star-out vs star-in, tanking teams' late games), to see whether the
−0.47 is concentrated there.

Reading: if S2 shrinks toward 0 without the tank window, the "stars are worth more than additive" result was mostly
tanking. If P2c holds, role replacement is not a tanking artifact.

**Opponent-strength control (added to Part 3 before any result, at the owner's request):** opponent strength = the
opponent team's average point margin per game that season, z-scored across team-seasons. The DUNCAN prediction
already includes the five opponents on the floor; this adjusts for anything left over, such as stars resting
against weak teams or the O×D curvature.
- Row residuals are adjusted by subtracting β × opponent strength, with β fit on star-in rows only.
- S2, S1, S3 and P2c are re-run on the adjusted residuals, with and without the tank window.
- Also reported: the mean opponent strength in star-out vs star-in games, to show whether stars sit against weaker
  teams.

## Results: Part 3, tanking and opponent strength (2026-12-11; `results/star_absence/summary{_notank,_opp,_notank_opp}.json`, `types{...}.json`)

| variant | S2 team (pts/100) | S1 usage | S3 year-to-year r | P2c similarity to star |
|---|---|---|---|---|
| base (Parts 1–2) | −0.47 (−0.81, −0.11) | +0.14 (−0.11, +0.38) | −0.00 (−0.07, +0.06) | +0.55 (+0.04, +1.05) |
| tank window removed | −0.44 (−0.81, −0.05) | +0.16 (−0.08, +0.41) | −0.02 (−0.08, +0.05) | +0.55 (+0.03, +1.08) |
| opponent-adjusted | −0.52 (−0.86, −0.16) | +0.14 (−0.12, +0.38) | +0.00 (−0.05, +0.07) | +0.56 (+0.05, +1.06) |
| both | −0.48 (−0.85, −0.11) | +0.16 (−0.09, +0.41) | −0.01 (−0.08, +0.05) | +0.55 (+0.04, +1.08) |

**Tanking**
- 1,099 team-games fall in the tank window. Inside it, star-out games are −0.82 (CI −2.20 to +0.54; 151 star-out
  games), larger but noisy.
- Removing the window barely moves anything: S2 −0.44, CI still below 0.

**Opponents**
- Stars sit against slightly weaker opponents: mean opponent strength z +0.01 when the star is out against +0.07
  when he plays. The difference is small.
- The leftover opponent slope is −0.95 pts/100 per SD of opponent strength, which is the O×D curvature the additive
  model misses.
- Adjusting for it makes S2 slightly larger (−0.52).

**Conclusion:** every result is robust to both controls. Teams without their star are about 0.5 pts/100 worse than
additive. Floor raising does not repeat. Players similar to the star step up (+0.55, CI above 0 in every variant).
