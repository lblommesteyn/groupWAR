# IGGY playing-time upgrades: protocol (recorded 2026-12-07, before any result)

Retrospective development evidence in the AVAIL_BENCH.md harness (same reports, eligibility, DARKO point-in-time
ratings, calibration on 2024-25, test 2025-26 + 2026-27 before 2026-11-27). That test set was used once before
(AVAIL_BENCH results); this is a second look, so a pass here is a candidate for a live shadow, not a verdict.

## Why

AVAIL_BENCH: the injury report helps (P0 − P_none −0.0085 log loss, CI below 0), but no learned minutes model beat the
fixed-share rule P0 on log loss, although L2 had the lowest minutes error (MAE 4.78 vs P0 5.18). The four upgrades add
pregame information about *how many* minutes a player will get that recent minutes and the report do not carry.

## Arms (all gradient boosting as L2: same HGB settings, trained on seasons ≤ 2024, valid report states, zeros included)

- **L2** (reference, as AVAIL_BENCH).
- **L3 = L2 + four feature groups:**
  - **F1 return ramp.** Games played since the player's last absence ended (0–5, capped) and that absence's length
    in team games (0–20, capped), from the candidate rows' own `played` history before this game.
  - **F2 foul limits.** Personal fouls per 36 minutes over his previous 40 games (game logs, any team; NaN below
    100 minutes → league mean).
  - **F3 rest.** Team on the second night of a back-to-back; player's age (bio.parquet, season resolution); his share
    of back-to-back second nights not played in the past 365 days while on the rotation (≥ 10 minutes over his
    previous 10 games), with a count of such nights.
  - **F4 blowout risk.** |expected margin| of the game from P_none shares × DARKO ratings (pregame), and its product
    with his start rate.
- **Ablations (reported, not decisive):** L2 + each group alone.

## Comparisons (fixed now)

- **Primary:** L3 − P0, test log loss, paired game bootstrap (2,000 draws, seed 0), 95% CI; L3 passes only if the CI
  is entirely below 0.
- **Secondary:** L3 − L2 log loss; minutes MAE (test, all candidates, zeros included) for every arm; margin RMSE; the
  ablations. Ratings are DARKO only, as AVAIL_BENCH.

If L3 passes it becomes a candidate for a new shadow series registered in court-live HOLDOUT.md before its first
forecast; otherwise the result is recorded in IGGY_MINUTES.md and nothing changes. B2's live shadow is unaffected.

## Limitations

Second use of the test seasons; report posting lag and DARKO history caveats as AVAIL_BENCH.md; F3's rest share is
only as good as game-log DNP detection (a player with no row is treated as not playing).
