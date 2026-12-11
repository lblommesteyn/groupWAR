# The coach as the puzzle: protocol (recorded 2026-12-11, before any result)

## Why

Players are pieces: a shape plus a quality. SCHEME_SEASON and SPATIAL established which parts of a player's shape
are his own. A coach's system is the puzzle. Before fitting pieces to puzzles, the puzzle has to exist as a
measurable property of the coach. This tests three layers of a coach's offensive style:
- the base style;
- adjustments to specific opponents;
- evolution through a season.

For each layer the question is whether it belongs to the coach.

## Data (fixed now)

- **Style:** the nine per team-game offensive style stats of SCHEME_SEASON Part B (`results/scheme/team_games.parquet`,
  2013-14 to 2025-26), z-scored within season. The style vector of a team-season is its regular-season mean.
- **Coaches:** the head coach of each team-season, with game ranges for mid-season changes, from public coaching
  records. The list is compiled and committed before any analysis below runs. Interim stints of fewer than 20 games
  are dropped.
- **Coach-season:** a team-season, or the part of one, coached by one head coach for ≥ 40 games.
- **Roster continuity (team, season s+1):** the share of the team's minutes in s+1 played by players who were on that
  team in s.

## C1 (primary): base style travels with the coach

**Coach moves:** coach K coached team A in season s (or his last season before a gap of ≤ 2 seasons) and team B in
season s+1 (or his first season back). B must have had a different head coach in s.

For each move and each style stat j, regress style_{B,s+1,j} on style_{A,s,j} (the coach's old team) and
style_{B,s,j} (the new team's old style), pooled across the 9 stats with stat fixed effects. Bootstrap by move.

**Pass:** coach coefficient > 0 with its 95% CI above 0.

**Placebo:** the same regression with a random other team's style in place of A's. Its coefficient should be ~0.

**Secondary:** the coach coefficient by stat, and the coefficient on the team's old style as a function of roster
continuity.

## C2: opponent adaptation

For each game, the deviation of a team's style from its own season mean (z), regressed on the opponent's
season-average defensive style allowed (the style stats opponents produce against that team, leave-one-game-out).
The slope is computed per coach-season and per stat: how much the coach's team bends toward or against what the
opponent allows.

- **League level:** the average slope per stat with a CI.
- **Coach trait:** coach-season adaptiveness = the mean absolute slope across stats. Its correlation between
  consecutive seasons of the same coach must be > 0 with a CI above 0.

## C3: in-season evolution

Per coach-season, the evolution = the distance between the style vector of games 1–25 and games 58–82, minus the
same distance expected from noise alone (random game splits with the same sizes).

- **League level:** the mean excess drift.
- **Coach trait:** the correlation of excess drift between consecutive seasons of the same coach, CI above 0.
- **Secondary:** whether drift is larger in seasons with a big roster change at the deadline (minutes share of
  players acquired after February 1).

## Not claimed

- Style stats are play-by-play based (shot mix, pace, assists, transition, rebounding), not play types.
- A coach move usually comes with roster change, which C1's controls handle only partly.
- C2 identifies a reaction to opponents' tendencies on average, not game plans against specific players.
- Defense is not covered here; it comes after.

## Results

To be added below this line after the runs, without changing anything above.
