# Fresh-season test: 2015-16 (and 2014-15) — protocol (recorded 2026-12-07, before any result)

## Why

Every DUNCAN design choice (λ, half-life, box prior, luck target, mover pull) was made on 2020-22 and checked on
2022-26. After the audit (AUDIT.md), the six-season pregame comparison has duncan-2 slightly ahead of DARKO:
−0.0032 log loss (block CI −0.0066 to +0.0002, 6,057 games). That estimate comes from seasons we looked at many times.
2013-16 has never been loaded by any DUNCAN script, so it is a clean check of whether the lead holds.

## Data (fixed now)

- Play-by-play 2013-14 to 2015-16 (`fetch_pbp.py`, TAG 1316, 3,946 games, regular season and playoffs) → stints with
  the unchanged `ms_stints.py` → `results/latent/ms2_stints_1316.pkl` (3,727 games reconcile with the final score;
  219 are dropped from the rating fits only).
- Box scores: `results/latent/gamelogs_1316.parquet` (`fetch_gamelogs_old.py`), used for the box prior and the
  pregame minutes, exactly as `gamelogs.parquet` is in the 2020-26 harness.
- DARKO: `darko_history.json` plus `darko_history_1316.json` (the same darko.app fetcher, for the 416 players in the
  2013-16 logs who were not in the first file).
- Nothing from 2019-20 onward is loaded. The model only sees 2013-16.

## Arms (nothing is tuned; every value is frozen as duncan-2)

- **d2**: duncan-2 refit at each cutoff on stints before it: λ 3000, half-life 365 days, half-strength point-in-time
  luck target, SPM box prior (learned at the cutoff, as always), movers pulled halfway to the prior. Movers are flagged
  point in time (team in the 10 days before the cutoff ≠ main team in the 120 days before; AUDIT.md `d2_nohs`).
- **darko**: DARKO's latest rating dated before the cutoff (`Pregame.darko`).
- **blend**: the mean of the d2 and darko probabilities (as the six-season audit).

## Blocks and scoring

- Blocks as `ms_bench.blocks`: the first starts 30 days after opening night, then every 30 days to the season's last
  game (playoffs included). Validation = the 30 days before each block.
- Games: every game in `games_1316.parquet` in the window whose box score is present (including the 219 games
  without stints). Outcome = home win from the final score.
- Pregame only (`nc.score_pregame` logic): margin = b1 + share-weighted ratings, shares from `ms_fit.Pregame` on
  `gamelogs_1316.parquet` (players who played, minutes = mean of their previous 10 games); the block's logistic map is
  fit on the validation games. DARKO the same way.
- **Primary: 2015-16, d2 − darko log loss**, block-cluster bootstrap (2,000 draws, seed 0), 95% CI.
  - CI entirely below 0: duncan-2 beats DARKO on a clean season.
  - CI entirely above 0: DARKO beats duncan-2; the six-season lead does not hold.
  - CI includes 0: inconclusive. With about 1,200 games this is the most likely outcome. We then report whether the
    point estimate has the same sign as the six-season estimate (−0.0032), and nothing more.
- **Secondary** (reported, not decisive): blend − darko and blend − d2 on 2015-16; the same three comparisons on
  2014-15; held-out stint R² for d2 and DARKO (validation linear map, as `Block.score` / `Block.darko`) on test games
  that have stints.

## What this is not

- Not a tuning set. If duncan-2 loses, nothing is refit on 2013-16 and nothing about the live model changes because of
  it.
- 2014-15 has one season of history for duncan-2 (data start October 2013), while DARKO has every season back to
  2001. It is a handicap for duncan-2, which is why 2014-15 is secondary.
- DARKO's 2013-16 history is today's DARKO model replayed on those dates (DARKO was not public then). Its parameters
  were set with data after 2016. duncan-2's were set on 2020-22, so both have later-data hindsight in their design,
  and neither has seen these games in its ratings.

Results go in this file under "Results"; the script is `fresh1516.py`.

## Amendment 1 (2026-12-07, after a first run that was invalid; before the valid run)

The first run (11:23 ET) scored duncan-2 at 0.648 log loss on 2015-16 against DARKO's 0.565, with stint R² of 0.02.
The sanity checks showed this was a data bug, not a result:
- Points per 100 possessions averaged 78 (the real 2015-16 league figure is about 105).
- 15,700 stints had negative points.

**Cause:** for 2013-16 the playbyplayv3 endpoint returns "0" scores on 82% of non-scoring events and on 8% of made
shots, and `ms_stints.py` reads "0 - 0" as the score. Lineups were fine: stint minutes match box minutes (r 0.996).

**Fix:** `clean_pbp_1316.py` rebuilds the running score from the events (made FG 2 or 3, made FT 1) →
`pbp_1316c.parquet`.
- 3,914 of 3,946 rebuilt finals match the official score.
- Stints were rebuilt from the cleaned file: 3,912 games, 34 dropped.
- Points per 100 possessions is now 105.4, and no stint has negative points.

Nothing else changes: same arms, blocks, games and comparisons. The invalid run's output is overwritten; its numbers
are recorded here.

## Results (2026-12-07, valid run after Amendment 1; `results/fresh1516/summary.json`)

Pregame log loss, block-cluster bootstrap 95% CIs (2,000 draws, seed 0).

| | games | duncan-2 | DARKO | blend | d2 − DARKO | blend − DARKO | blend − d2 |
|---|---|---|---|---|---|---|---|
| **2015-16 (primary)** | 1,090 | 0.5637 | 0.5653 | 0.5615 | −0.0016 (−0.0077, +0.0031) | −0.0038 (−0.0073, −0.0010) | −0.0022 (−0.0045, +0.0006) |
| 2014-15 (one season of history) | 1,089 | 0.5860 | 0.5812 | 0.5801 | +0.0049 (−0.0027, +0.0091) | −0.0010 (−0.0047, +0.0007) | −0.0059 (−0.0089, −0.0016) |

Held-out stint R²: 2015-16 duncan-2 0.0093, DARKO 0.0091; 2014-15 duncan-2 0.0093, DARKO 0.0096.

**Primary: inconclusive.** On the clean 2015-16 season, duncan-2 is 0.0016 ahead of DARKO, the same sign as the
six-season estimate (−0.0032), but the CI includes 0.
- **2014-15:** with only one season of history, duncan-2 trails DARKO by 0.0049 (CI includes 0). This fits
  history length being one of its weak spots.
- **Blend:** the d2 + DARKO blend is the only arm that clears zero against DARKO on 2015-16 (−0.0038), as it did on
  the six seasons (−0.0042).
- **Stint level:** the two models are tied in both seasons.

Nothing is refit or changed because of this.
