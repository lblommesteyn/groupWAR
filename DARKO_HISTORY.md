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
