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

## Results (2026-12-07, after the protocol above, 78a8a6e; `results/avail_pt/avail_pt.json`)

Test 1,127 games (validation 1,013). Log loss, DARKO ratings, calibration on 2024-25.

| arm | minutes MAE | log loss | vs L2 (95% CI) |
|---|---|---|---|
| P_none | 7.97 | 0.59764 | |
| P0 (fixed shares) | 5.18 | 0.58915 | |
| L2 | 4.78 | 0.59044 | |
| L2 + F1 return ramp | 4.74 | 0.59026 | −0.0002 (−0.0012, +0.0008) |
| L2 + F2 foul limits | 4.79 | 0.59011 | −0.0003 (−0.0009, +0.0002) |
| L2 + F3 rest | 4.80 | 0.58954 | −0.0009 (−0.0019, +0.0000) |
| L2 + F4 blowout risk | 4.78 | 0.59040 | −0.0000 (−0.0006, +0.0004) |
| **L3 (all four)** | 4.75 | 0.58949 | −0.0010 (−0.0023, +0.0003) |

**Primary: L3 − P0 = +0.0003 (−0.0029 to +0.0035). Does not pass.** Every upgrade points the right way against L2,
rest the most, but none is distinguishable from zero, and no learned minutes model beats the fixed-share rule on
log loss. Better minutes (MAE 5.18 → 4.75) do not show up in win probabilities at this sample size: the extra minutes
mostly move between bench players whose ratings are close. Nothing is registered.
