# Scheme and the season: protocol (recorded 2026-12-11, before any result)

Two questions, asked before building scheme-aware value models.
- **Part A:** how much of each tracking trait belongs to the team's scheme rather than the player?
- **Part B:** when in the season does a team's offensive style become consistent, and how does its play-type mix
  change over the season?

## Part A: scheme share of the tracking traits

**Data:** per-player traits for 2025-26 (`results/floor_ceiling/tracking_traits.parquet`) and 2026-27
(`tracking_traits_2627.parquet`, frozen models; TRACK2627). The traits are cut DQ, gravity, shot/pass DQ, pass-target
DQ and respect, with the minimums from Part E.

**Team per player-season:** the team with the most minutes in that season's tracked window, from the box-score game
logs: 2026-01-01 to 2026-06-30 for 2025-26, and 2026-10-20 to 2026-11-26 for 2026-27. A **mover** is a player whose
team differs between the two seasons; everyone else is a stayer.

**A1 (primary).** For each trait, r(2025-26, 2026-27) for stayers minus the same r for movers, with a player
bootstrap (2,000 draws).
- A trait is called scheme-dependent if the difference's 95% CI is above 0.
- Holm correction across the five traits, on the bootstrap p for difference ≤ 0.

**A2.** Team share of each trait in each season: one-way random-effects ICC(1) of player values by team, with a team
bootstrap CI.

**A3 (movers only).** Regress the 2026-27 value on the player's own 2025-26 value and on his new team's 2026-27 mean
for the trait (other players only). Report the new-team coefficient with a bootstrap CI. A coefficient above 0 means
the player is pulled toward his new team's scheme.

**Expectations:**
- The decision traits (pass target and shot/pass, then cuts) are most likely to be scheme-dependent.
- Gravity is least likely.
- Movers number roughly 20–30% of players in both seasons, so power is limited, and a null difference is not
  evidence of no scheme effect unless its CI is narrow.

## Part B: team offensive style through the season

**Data:** play-by-play for 2013-14 to 2025-26 (13 full seasons, regular season and playoffs) plus 2026-27 to
2026-11-26. Dates come from the box-score game logs.

**Style stats per team-game (offense), fixed now:**
- pace (possessions per 48 minutes)
- 3PA share of FGA
- rim share (FGA ≤ 4 ft)
- mid-range share (2PA ≥ 5 ft)
- FTA per FGA
- assisted share of made field goals
- transition share (FGA within 8 s of gaining the ball after a defensive rebound, an opponent turnover or an
  opponent make)
- turnovers per possession
- offensive rebound rate

Possessions = FGA + 0.44 FTA + TOV − OREB. Shot distance is parsed from the play description; shots with no distance
are left out of the zone shares only.

**Analyses**

- **B1, stabilisation.** For each stat, season and k = 1..40, the cross-team correlation between a team's mean over
  its first k games and its mean over the rest of the regular season. k70 is the smallest k with r ≥ 0.7; report
  its median across seasons.
  - Also report the pure-measurement curve: random split-halves of the whole season, Spearman–Brown to k games.
  - When the first-k-vs-rest curve sits below the measurement curve at the same k, the style is changing rather
    than just being noisy.
- **B2, drift.**
  - League-wide monthly means per stat, with CIs over games.
  - Within team: similarity of 20-game windows (games 1–20, 21–40, 41–60, 61–82) at each lag, against the
    within-window split-half ceiling.
- **B3, identity.** Standardise all nine stats within season. From a team's first k games, classify it among the 30
  teams using rest-of-season centroids. Report accuracy against k; chance is 1/30.
- **B4, playoffs.** For playoff teams, the paired change from their last 20 regular-season games to their playoff
  games, per stat, with a team bootstrap CI.
- **B5, tracking action mix.** Per team-game:
  - ball screens per 100 possessions (`pnr_v3`)
  - cuts per 100 possessions (cut decisions taken)
  - passes per possession
  - drives per 100 possessions (`event_counts`)

  For 2026-27: B1's curve for k up to 8. For 2025-26 (January onward): split-half reliability, and the playoff
  change as in B4.

Part B is descriptive. The thresholds above are fixed here so that no curve is picked after looking at the data.
2019-20 (bubble) and 2020-21 (72 games, no crowds) are included and also reported separately.

## Results

To be added below this line after the runs, without changing anything above.

## Results: Part A (2026-12-11, after the protocol above, 7d7aa16; `results/scheme/partA.json`)

**A1. Season-to-season r, stayers vs movers**

| trait | stayers | movers | r stayers | r movers | difference (95% CI) | Holm p | scheme-dependent |
|---|---|---|---|---|---|---|---|
| shot/pass DQ | 74 | 15 | 0.78 | −0.08 | **0.86 (0.31, 1.18)** | 0.003 | **yes** |
| gravity | 136 | 35 | 0.72 | 0.24 | **0.48 (0.15, 0.85)** | 0.004 | **yes** |
| pass-target DQ | 185 | 52 | 0.56 | 0.20 | **0.36 (0.06, 0.68)** | 0.021 | **yes** |
| cut DQ | 277 | 101 | 0.78 | 0.69 | 0.10 (−0.01, 0.21) | 0.086 | no |
| respect | 86 | 18 | 0.38 | 0.38 | 0.01 (−0.36, 0.45) | 0.50 | no |

**A2. Team share (ICC1), 2025-26 / 2026-27:** shot/pass DQ 0.32 / 0.54; pass-target DQ 0.36 / 0.34; respect
0.19 / 0.11; gravity 0.12 / 0.08; cut DQ −0.02 / −0.01.

**A3. Movers: 2026-27 value on own 2025-26 value and the new team's mean**

| trait | movers | own coefficient | new-team coefficient (95% CI) |
|---|---|---|---|
| pass-target DQ | 52 | 0.07 | **1.22 (0.77, 1.52)** |
| gravity | 35 | 0.48 | **1.25 (0.73, 1.77)** |
| shot/pass DQ | 15 | −0.15 | **0.89 (0.05, 1.06)** |
| respect | 18 | 0.33 | 0.55 (0.04, 1.25) |
| cut DQ | 101 | 0.72 | −0.15 (−0.92, +0.56) |

**What this says**
- **The passing and shot-vs-pass measures are mostly the team, not the player.**
  - A third to a half of their variance sits between teams.
  - Players who change teams lose almost all of their old value and take on their new team's level. The
    new-team coefficient is about 1; the own-past coefficient is near 0 for pass target.
  - The cross-season stability of these traits in TRACK2627 P1 came from stayers staying in the same system.
- **Gravity is also mostly context.** Movers keep about half of it and take on their new team's level, and stayers
  keep it well.
  - The likely reason: the ghost defender does not know who else is on the floor, so a player on a team full of
    shooters draws less lean.
- **Cut decisions belong to the player.** There is no team share, movers keep them (0.69 against 0.78), and the
  new team adds nothing. Cut values did not transfer across seasons in TRACK2627 P2, so the cut *pattern* is the
  player's even though its point values are off.
- **Caveats**
  - "Team" here is everything that changes with a move: the coach's scheme, the teammates and the role. This test
    does not separate those.
  - The mover samples are small: 15 for shot/pass DQ and 35 for gravity.
  - 2026-27 traits come from about 16 games per team.
- **Consequence for valuation:** any player rating built on these passing or gravity measures would mostly be rating
  his team. They need a scheme adjustment (SCHEME_SEASON Part B, then the scheme fingerprints) before they can
  describe a player.
