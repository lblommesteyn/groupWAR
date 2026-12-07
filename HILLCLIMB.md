# Hill-climb duncan-2's settings on pregame log loss — protocol (recorded 2026-12-07, before any result)

## Why

Every duncan-2 setting was chosen in the realised-stint harness, which AUDIT.md found carried the b0 artefact, or
was carried over from it:
- λ 3000 (on game log loss);
- half-life 365 days;
- luck strength 0.5;
- mover pull 0.5;
- the 30-day calibration window;
- last-10-games minutes.

None was chosen on the pregame forecast we actually make. NEXT5 Part A shows the ratings beat DARKO's at the stint
level (two thirds of the joint weight) while pregame they are level. So the climb targets the pregame chain, not new
model ideas.

## Search (coordinate descent, tuning blocks only)

- **Objective:** pooled pregame log loss on the 15 tuning blocks (2020-21, 2021-22), scored as `nc.score_pregame`
  except for the calibration option below.
- **Start:** duncan-2's values.
- **Order:** the parameters in the order listed.
- **Each step:** try every value of one parameter with the others fixed, and move to the best value only if it
  improves log loss by at least 0.0003 (a noise guard).
- **Stop:** after a full pass with no move, or after 3 passes.
- **Logging:** every evaluated configuration is written to `results/hill/log.jsonl`.

| parameter | values | duncan-2 |
|---|---|---|
| calibration pool | block (this block's 30 validation days), 90d (the last three validation windows), expanding (every validation window since 2020-21 opened; point in time) | block |
| λ | 1000, 2000, 3000, 5000, 8000 | 3000 |
| half-life (days) | 180, 365, 730 | 365 |
| luck strength α | 0, 0.25, 0.5, 0.75, 1 | 0.5 |
| mover pull k | 0.25, 0.5, 0.75, 1 (1 = no pull) | 0.5 |
| pregame minutes | mean of last 5 / 10 / 20 games, or exponentially weighted (span 10) | last 10 |

**DARKO** is scored with every calibration pool and minutes option the search reaches, so a gain that helps both
models is not counted as a DUNCAN gain.

## Confirmation (once, after the frozen choice is committed to `results/hill/frozen.json`)

- **Primary:** frozen config − duncan-2, pregame log loss on the 29 test blocks (2022-23 … 2025-26), block-cluster
  bootstrap (2,000 draws, seed 0). Passes if the 95% CI is entirely below 0.
- **Secondary:**
  - the same on 2015-16 and 2014-15 (FRESH1516 harness; second use of those seasons);
  - frozen config vs DARKO, each under its own best calibration and minutes options from the same menu;
  - the d2+DARKO blend under the frozen options.
- **If it passes:** it becomes a candidate version registered as a live shadow in court-live HOLDOUT.md before its
  first forecast (sequential looks as DSTATE_SHADOW Amendment 1), not a replacement for duncan-2.
- **If it fails:** nothing changes.

## Limits

- **Selection noise:** about 70 configurations are tried on ~3,000 tuning games, so the tuning gain is optimistic by
  construction. Only the test-block number counts.
- **Minutes:** the pregame minutes in the backtest use players who actually played (as all pregame backtests here).
  Live minutes come from DARKO's projection, so the minutes option only transfers in part.
