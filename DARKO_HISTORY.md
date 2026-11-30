# Is DARKO's history what DARKO published at the time? (2026-11-30)

Answers the open item in AUDIT D10 / I6 and the caveat in ABLATE.md. Code: `darko_wayback.py`. Outputs (git-ignored):
`results/benchmarks/darko_wayback_marmay.json`, `darko_wayback_julaug.json`, index `darko_wayback_cdx.json`.

**Method.** The Internet Archive holds 1,495 snapshots of darko.app player pages (Mar–Nov 2026). Each page embeds that
day's full per-game history. For a random sample per month we compared every past game row in the snapshot with the
same player and date in our copy (`results/benchmarks/darko_history.json`, downloaded 2026-11-23), and the snapshot's
latest past row (the value DARKO showed that day, "as published") with our copy's value for that date.
Oct–Nov 2026 pages load their data differently and could not be parsed.

| Snapshots from | Snapshots | Rows compared | Rows identical | Largest change (DPM) | As-published value vs our copy, median abs. diff |
|---|---|---|---|---|---|
| Mar 2026 | 30 | 13,346 | 0% | 2.31 | 0.25 (30 of 30 differ) |
| Apr 2026 | 30 | 10,758 | 0% | 1.91 | 0.28 (30 of 30 differ) |
| May 2026 | 28 | 7,748 | 0.1% | 1.87 | 0.29 (28 of 28 differ) |
| Jul 2026 | 24 | 13,309 | 0% | 1.69 | 0.43 (5 of 5 differ) |
| Aug 2026 | 24 | 10,914 | 0% | 2.10 | 0.38 (4 of 4 differ) |

Parsing check: for one player (Curry, Jul 16 snapshot vs our copy, 1,528 dates back to 2009) the two versions
correlate at r 0.994 with mean difference −0.08 DPM, so they are the same model re-run, not a parsing error.

**Conclusion.** DARKO's entire history (all seasons back to 2009) was recomputed at least once between mid-August and
2026-11-23; no snapshot from March to August matches our copy on any meaningful share of rows, and the value DARKO
displayed on a given day differs from our copy's value for that day by a median 0.25–0.43 DPM. Our backtests
compare DUNCAN against a later DARKO, not the DARKO that was available at each cutoff.

**What it does and doesn't show.**
- It does show the downloaded history is not as-published, so every retrospective DUNCAN-vs-DARKO comparison
  (6-season benchmark, ABLATE, mover tests) uses a DARKO with model choices made later. That plausibly flatters
  DARKO; how much is not measured.
- It does not show that a recomputed value for date t uses games after t (a re-run can still be point-in-time).
- The live test (court-live, from 2026-11-27) records DARKO as published each day and is not affected.
- Possible follow-up: rebuild an as-published DARKO series from all parseable snapshots (sparse: one value per
  player per snapshot day) and rescore the backtest on those dates only.

## As-published rescore: protocol (recorded 2026-11-30, before any snapshot beyond the audit sample was fetched or any game scored)

**Question.** On the backtest games where we can rebuild what DARKO actually showed, how much does using our
(recomputed) copy instead of the as-published values change DARKO's score, and DUNCAN-2's gap to it?

**Which backtest.** `ms_bench.py` 2025-26 blocks (results/latent/msb_2026_<b0>.npz): every game in a 30-day block
starting b0 is scored with each player's latest DARKO value dated before b0, seconds-weighted over the game's realised
stints, through a logistic calibration fit on the previous 30 days. DUNCAN-2 = the `duncan2` arm in those files.

**As-published values.** Archived darko.app player pages (CDX index cached in `darko_wayback_cdx.json`) captured on
or before b0 and at most K = 10 days before it (fixed now). From each page, the latest past row dated before b0 is
what DARKO showed for that player at the snapshot. If a player has several qualifying snapshots, the latest is used.
Snapshots after b0 are not used even when their rows predate b0. Usable blocks, from the index: b0 = 2026-03-20
(533 players, pages from Mar 13–15), 2026-04-19 (150, Apr 18), 2026-05-19 (230, May 8–17; playoffs). Earlier
2025-26 blocks and all earlier seasons have no archive and cannot be rescored.

**Arms (same games, same calibration map).**
- `darko_hind`: the original backtest value (our copy, latest row before b0).
- `darko_match`: our copy's value **on the same date** as the as-published row (same information date, recomputed
  model). For players without an as-published value: same as `darko_hind`.
- `darko_pub`: the as-published value. For players without one: same as `darko_hind`.
- `duncan2`: unchanged.
The calibration map is the one the original block fits (hindsight strength on the 30 validation days); it is held
fixed so that only the test-time DARKO values differ between the DARKO arms.

**Games.** A block game qualifies if players with an as-published value account for ≥ 90% of its player-seconds
(both teams together). Reserved holdout games (from 2026-11-27) are not involved (all games are from 2025-26).

**Metrics.** Log loss of the home-win probability. Primary: `darko_pub − darko_match` (positive = the recomputed copy
scores better than what DARKO actually published, i.e. hindsight flatters DARKO). Also `duncan2 − darko_pub` and
`duncan2 − darko_hind`. Paired game bootstrap, 2,000 draws, seed 0, 95% CI. Secondary: correlation of each arm's
logit with the final margin; median absolute value difference pub vs match per player.

**Decision.** "Hindsight flatters DARKO in the backtest" only if the primary CI lower bound is > 0. If the CI crosses
0, the effect is not measurable at this sample size (a few hundred games), not shown to be zero.

**Secondary check (stability inside the season).** For players with snapshots in more than one of March, April
and May 2026, compare rows dated before the earlier snapshot. If they are identical, DARKO was point-in-time during
the season and the history was rewritten later. If they differ, DARKO re-estimates its past on every run.

## As-published rescore: results (`darko_published.py`, `darko_pub_rescore.py`, 2026-11-30; run once)

Fetched 900 archived pages (899 parsed). Outputs (git-ignored): `results/benchmarks/darko_published.json`,
`darko_pub_rescore.json`. Calibration reproduction check: the rebuilt `darko_hind` equals the stored `darko_cal`
exactly (max abs difference 0.0) in all three blocks.

**Coverage.** Only the 2026-03-20 block qualifies: 533 players with an as-published value (pages from Mar 13–15),
168 of 188 games at ≥ 90% coverage (median coverage 100%). The Apr 19 block (65 playoff games, median coverage 36%) and the
May 19 block (15 games, 3%) qualify no games: the archived pages there are mostly of players not playing. So this
is **one 30-day window, 168 games, late March to mid April 2026**.

| Arm (168 games) | Log loss | Margin r |
|---|---|---|
| darko_hind (original backtest) | 0.4617 | 0.608 |
| darko_match (our copy, same date as the published row) | 0.4575 | 0.612 |
| darko_pub (as published) | 0.4554 | 0.612 |
| duncan2 | 0.4465 | 0.649 |

| Difference (log loss, 95% CI) | |
|---|---|
| **pub − match (primary)** | −0.0021 (−0.013, +0.008) |
| pub − hind | −0.0063 (−0.018, +0.005) |
| duncan2 − pub | −0.0089 (−0.051, +0.028) |
| duncan2 − hind | −0.0152 (−0.059, +0.023) |

Per-player values, published vs our copy on the same date: median abs difference 0.26 DPM (90th pct 0.71; 899).

**Decision (pre-registered): not measurable.** The primary CI crosses 0, and its point estimate goes the *other*
way: the as-published values score slightly better than our recomputed copy on these games. There is no sign
here that the recomputation flatters DARKO. With one window of 168 games the CI (about ±0.01) is as wide as the
whole DUNCAN-vs-DARKO gap in the 6-season benchmark, so this neither confirms nor rules out a bias of that size.

**Secondary: stability inside the season.** For players archived in two of March, April and May 2026 (313
pairs, 18,735 shared past rows), only 24% of rows are identical between the earlier and later page (7 pairs fully
identical); the median largest change per pair is 0.11 DPM. **DARKO re-estimates its past values on ordinary runs
during the season**, not only once later. The changes are smaller than those against our November copy (0.25–0.43),
so there was probably also a larger revision after August. Whether a re-estimated value for date t uses games
after t is still not shown either way.

**Reading.** Rewritten history is real but, on the one window we can check, it does not make DARKO look better
than it was. The earlier conclusion "backtests plausibly flatter DARKO" should be softened to "backtests use a
re-estimated DARKO; on 168 checkable games the as-published version scores the same or slightly better". The
6-season DUNCAN-vs-DARKO comparison stands as it was, with this caveat. The live test (as published) is unaffected.
