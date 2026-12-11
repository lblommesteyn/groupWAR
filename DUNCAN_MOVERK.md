# DUNCAN mover pull strength: protocol (recorded 2026-12-10, before any result)

## Why

duncan-2 shrinks a traded player's plus-minus correction toward his box prior: theta = m + k (theta_ridge − m) with
k = 0.5 for movers and 1 for everyone else (nc.K_MV). NEXT5 Part A1 found movers' ratings are the most bunched of any
group on held-out stints (calibration slope 1.49, CI 1.15 to 1.80, against 1.15 for everyone else), which suggests
k = 0.5 pulls too hard. The transaction-time evaluation (`results/corrected/movers.json`) found some pull beats none.
This tests the strength once, in the NEXT5 harness. DUNCAN-2 is not changed; a pass makes a live-shadow candidate.

## Arms (fixed now)

Same ridge fit as d2 at each cut; only the movers' k changes. Mover flags as in d2 (nc.movers, same definition).

| arm | k for movers |
|---|---|
| d2 (reference) | 0.5 |
| K25 | 0.25 (stronger pull, the two-sided check) |
| K75 | 0.75 (weaker pull, the hypothesis) |
| K100 | 1.0 (no pull, anchor; expected to lose per the transaction-time result) |

## Harness

next5.py unchanged: the same 44 ms_bench blocks, test and validation games, pregame shares (ms_fit.Pregame), strata
(movers, short history) and scoring. Tuning blocks 2020-22 decide; test blocks 2022-26 are diagnostic only.

## Primary (fixed now)

An arm passes if, on tuning blocks:
- Δ stint R² vs d2 > 0 with block-bootstrap Holm p < 0.05 over the three arms, and
- Δ pregame log loss vs d2 ≤ 0 (point estimate).

**Secondary:** the movers stratum Δ stint R² with its CI; the movers' calibration slope per arm (A1's measure), where
closer to 1 is better. If K75 passes and K100 does not, the conclusion is "weaker, not none". If more than one arm
passes, the one with the larger tuning gain is the candidate; no further values are tried.

## Not claimed

- Movers are few (a block-mean count is reported), so a null is likely and is reported as a null.
- The mover flag uses the block's own rows (hindsight team), as every duncan-2 backtest has; live uses the current
  DARKO team. The difference is the same for every arm.

## Results

To be added below this line after the run, without changing anything above.
