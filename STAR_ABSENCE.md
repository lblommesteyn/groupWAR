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
