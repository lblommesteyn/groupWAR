# IGGY v2: the backup problem and archetypes (protocol, recorded 2026-11-30 before any v2 result)

Development benchmark only. DUNCAN-2, live forecasts, the IGGY shadow and every reserved holdout (games from
2026-11-27) are untouched. Code: `iggy_v2.py` (PC). Inputs: v1's `results/iggy_v1/rows.parquet` and `pairs.pkl`
(unchanged). Output `results/iggy_v2/`.

## Questions

1. **The backup problem.** In v1, when one rotation player is out the coach gives ~40% of his freed minutes to one
   teammate; every model gives that teammate 8–14% (IGGY_V1.md). Two causes are tested:
   - **Z2 (sees absent):** v1's pairwise net (Z) masks absent teammates out of message passing, so it never pairs
     player i with the player he replaces (the pair edge "j is absent" is only seen through pooled node features).
     Z2 lets absent teammates send messages (they still get no prediction and no loss).
   - **Z3 (share head):** Z2, but the output is split into a per-player baseline plus a share of the freed minutes:
     pred_i = b_i + F · softmax_i(s), the softmax over available players in the team-game, F = sum of absent
     players' base minutes. A softmax can put most of F on one player; a per-player regression has to learn that
     indirectly.
2. **Archetypes.** Do BORIS archetype mixes (6 offensive + 5 defensive shares per player, measured only from months
   before the game) improve minutes for arrivals, returners and season openers? Tracking exists only for 2025-26 and
   2026-27, so this is a separate, smaller design (below).

## Design for question 1

Same rows, features, split and projection as v1: train seasons ≤ 2024 (end years), validate 2025 (epoch choice,
early stopping as v1), test 2026 + 2027 (to 2026-11-26). Same seed, optimiser, width, loss (L1 on available
candidates), batch size and epoch budget as v1 Z.

| Arm | Change from v1 Z |
|---|---|
| Z1 | none (v1 Z refit; reproducibility reference) |
| Z2 | absent teammates included in message passing |
| Z3 | Z2 + share head (above) |

**Primary (decisive), test seasons:**
- Concentration: on one-absence team-games (v1 definition: freed ≥ 5 min, ≥ 5 candidates), the share of the
  arm's predicted positive gain given to the actual top gainer. Paired team-game bootstrap (2,000, seed 0) of the
  difference vs Z1. Z2 / Z3 "fix concentration" if the CI lower bound > 0.
- No-harm guard: MAE on v1 strata (a) and (b) must not be worse than Z1 by more than 0.05 min (CI upper bound
  of arm − Z1 < +0.05).
- An arm is adopted only if both hold. If both Z2 and Z3 pass, Z3 is preferred only if its concentration CI vs Z2
  is above 0.

**Secondary (reported, not decisive):** MAE on all five v1 strata; **target vs non-target error** (Jaden): in
one-absence games, MAE on the actual top gainer and MAE on every other available player separately; gain rank
correlation; the same concentration metric for v1's P2.

## Design for question 2

Tracking-era only: train on 2025-26 games (season 2026) from 2026-01-01 (first month with BORIS mixes) to
2026-03-31, validate 2026-04-01 to season end, test 2026-27 (season 2027) to 2026-11-26. Base model Z2 (chosen
now, before results, because it is the smallest change that can use pair information about absent players).

| Arm | Node features | Pair features |
|---|---|---|
| A0 | v1 P1 node features | v1 pair features |
| A1 | + 6 offensive and 5 defensive BORIS shares, a has-mix flag | + offensive-mix similarity and defensive-mix similarity of i and j |
| A1s | as A1, but each player's mixes replaced by a randomly chosen other player's (fixed permutation, seed 0): placebo for "more inputs" | as A1 with the shuffled mixes |

Mix used for a game on date d: mean of the player's monthly BORIS mixes for months strictly before d's month
(offseason/opener games: his 2025-26 season mix). Missing → zeros and flag 0.

**Primary (decisive), season 2027:** MAE on (d) arrival/returner rows and (e) season-opener rows combined, A1 − A0,
paired team-game bootstrap; archetypes "help" only if the CI upper bound < 0 **and** A1 − A1s also has CI upper < 0.
Secondary: (a), (c) and all rows; concentration.

## Limitations

- Conditional on realised participation (as v1). Test seasons 2026/2027 were used in v0 and v1 (re-used test data).
- The BORIS mixture model was fitted on possessions from both tracking seasons (AUDIT I3), so archetype definitions
  carry some information from the test season; the per-player mixes used are point-in-time.
- Question 2's sample is small (one test season, part of it); a null result there is weak evidence.
