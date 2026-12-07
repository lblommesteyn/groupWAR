# Lineups: does DUNCAN rank five-man units better than DARKO? — protocol (recorded 2026-12-07, before any result)

## Why

NEXT5 Part A: on held-out stints duncan-2's ratings carry about two thirds of the joint weight with DARKO's. Pregame
the two are level, because a game forecast averages over a whole rotation. Lineup questions do not average, so this is
where a stint-level edge should show. This is the first test of DUNCAN as a lineup tool.

## Data and ratings

- **Blocks:** the 44 ms_bench blocks.
- **Ratings:** duncan-2's saved at each block's start (`results/next/duncan2_ratings`), and DARKO o/d DPM at the
  same date. Nothing is fit on the block being scored.
- **Unit:** a team's five players. Per test block, each unit's realised possessions, points for and points against
  are summed over its stints (both ends).
- **Eligible:** units with at least 50 offensive and 50 defensive possessions in the block.

## Prediction

- **Unit net per 100 for model M:** (Σ offense ratings of the five) − (Σ defense ratings of the five, on the points-
  allowed scale).
- **Opponent adjustment, the same for both models:** the realised net is adjusted for the opponents the unit faced,
  using the average of the two models' opponent ratings (each standardised to its own player-level SD among rotation
  players, then rescaled to points with the pooled SD). Neither model gets its own opponent adjustment.

## Comparisons (fixed now)

- **Primary: within-team pairwise accuracy.** For every pair of eligible units of the same team in the same block,
  does the model order them as their adjusted realised nets order them? Pairs are weighted by the smaller unit's
  possessions. Score: DUNCAN − DARKO accuracy, block-cluster bootstrap (2,000 draws, seed 0), 95% CI. DUNCAN is
  better if the CI is entirely above 0.
- **Secondary:**
  - possession-weighted correlation of predicted and adjusted realised net over all eligible units (DUNCAN − DARKO);
  - the same accuracy restricted to closing units (units with at least half their possessions in the last 5 minutes
    of the 4th quarter or overtime with the margin within 10). Reported only if at least 200 pairs qualify.
- Tuning and test blocks are reported separately and pooled. Nothing is chosen, so all 44 count.

## Not claimed

Realised unit nets over 50 to 300 possessions are very noisy (about 15 points per 100 of noise at 200 possessions), so
accuracies will sit near 55%. A difference of one or two points is the plausible size.

## Results (2026-12-07; `results/lineup/summary.json`)

2,946 eligible units; 3,909 within-team pairs.

| | pairs | duncan-2 | DARKO | difference (95% CI) |
|---|---|---|---|---|
| **all 44 blocks (primary)** | 3,909 | 54.1% | 53.5% | **+0.6 pts (−1.0, +2.4)** |
| tuning blocks | 1,324 | 55.7% | 52.5% | +3.2 (−0.4, +7.1) |
| test blocks | 2,585 | 53.3% | 54.0% | −0.7 (−2.2, +0.9) |

Weighted correlation of predicted and opponent-adjusted unit net: duncan-2 0.346, DARKO 0.339 (difference CI
−0.005 to +0.021).

- **Inconclusive.** At the unit level the two order lineups about equally well: 54% against 53.5% of within-team
  pairs.
- **Noise sets the ceiling.** Over a 30-day block a unit plays 50 to 300 possessions, so even a perfect rating would probably
  order not much more than 60% of pairs correctly (a rough estimate, not computed).
- **Closing units:** only 5 units reach the 50-possession bar in late close games within a block, so this comparison
  is not reported. It would need whole seasons, not 30-day blocks.
- **The stint-level edge (NEXT5 Part A) does not show up as a measurable lineup-ranking edge at this sample size.**
  DUNCAN's lineup value is untested rather than refuted: a season-long version (units pooled over a season, ratings
  frozen at its start) would roughly double the possessions per unit.
