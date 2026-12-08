# Floor raisers vs ceiling raisers — protocol (recorded 2026-12-08, before any result)

## Question

Is a player's value constant, or does it depend on how good the players around him are?
- **Floor raiser:** adds more when his teammates are weak (substitutes for missing talent).
- **Ceiling raiser:** adds more when his teammates are strong (multiplies talent).

There are three parts:
- **(A)** Do player-specific slopes exist and repeat?
- **(B)** Is lineup talent convex or concave league-wide?
- **(C)** Which skills mark each type?

## Data

- Stints and blocks as LINEUP.md and ms_bench: 44 blocks in 2020-21 to 2025-26.
- duncan-2 ratings saved at each block's start (`results/next/duncan2_ratings`). Nothing is fit on the block being
  scored.
- One row per stint per side (offense, defense):
  - y = offense points per 100 possessions;
  - weight = offense possessions;
  - pred = Σ offense o + Σ defense d (points scale), from the block-start ratings;
  - home flag.

## Quality measures (block-start ratings)

- **Player net n = o − d.**
- For player p in a lineup: **Q_mates(p)** = the sum of the other four teammates' n.
- **Q_lineup** = the sum of all five teammates' n.
- Both are standardised over all rows.

## Part A: player slopes

- **Model**, on all 44 blocks' test stints:

  y = a + b·pred + c·home + Σ_{p on offense} s_p^O · z(Q_mates(p)) + Σ_{p on defense} s_p^D · z(Q_mates(p))

  The defense terms enter with the sign that lowers points when his teammates are strong. The model is weighted ridge
  on the s, with a, b and c unpenalised. λ is chosen by 5-fold game cross-validation on the tuning blocks from
  {300, 1000, 3000, 10000, 30000}.
- **Player slope** s_p = s_p^O − s_p^D (net, in points per 100 per SD of teammate quality).
  - Negative means floor raiser.
  - Positive means ceiling raiser.
- **Gate A (does the trait exist?):** split-half reliability of s_p. The model is refit separately on odd- and
  even-numbered games, and the correlation is taken over players with ≥ 3,000 possessions in each half. It must be
  ≥ 0.3, with a player bootstrap CI above 0.
  - Below that, player-level floor and ceiling are reported as not measurable at this sample, and Part C uses only
    Part B's population shape.
- **Held-out check:** 5-fold game cross-validation weighted squared error with and without the s terms (difference and
  CI).

## Part B: league-wide shape

- The same rows. **Model:** y = a + b·pred + c·home + γ_O · z(Q_off lineup)² + γ_D · z(Q_def lineup)².
- γ_O > 0 means offensive talent is convex (stars stack). γ_O < 0 means diminishing returns.
- CIs come from a block bootstrap (2,000 draws).
- **Secondary:** the same with the opponents' lineup quality interacted (z(Q_off) × z(Q_def)), i.e. does talent matter
  more against good opponents.

## Part C: skills (run only if Gate A passes)

- Player slopes (≥ 3,000 possessions overall) are regressed on standardised career-window box rates per 36: usage
  (FGA + 0.44 FTA + TOV), AST, TOV, 3PA, shrunk 3P%, FTA, OREB, DREB, BLK, STL, plus minutes-weighted net rating n.
- The coefficients and the partial R² of each skill are reported.
- For 2025-26 players, the tracking traits from DECISIONS (shot-vs-pass DQ, cut DQ, pass DQ) and respect are added as
  a secondary model.

## Not claimed

- Slopes are adjusted associations. Coaches choose lineups (strong mates often come with strong opponents), which the
  opponent term in pred and Part B's secondary only partly address.

**Implementation note (before results):** "a, b, c unpenalised" is done in two steps. y is first residualised on
[1, pred, home] by weighted least squares, then the slope terms are fit by ridge on that residual. The lineup sums
used for Q are the block-start duncan-2 ratings of the five on the floor.
