# Familiarity, part 2: a "new lineup" step, and game forecasts (protocol, recorded 2026-11-30 before any result)

Follow-up to FAMILIARITY.md (smooth familiarity helps possession-level fit, +0.025% SSE without garbage time; the
quintile plot in `fam_bins.py` suggests the effect is mostly brand-new units underperforming). Development benchmark
only; DUNCAN-2, live forecasts and reserved holdouts (games from 2026-11-27) untouched. Code: `fam_newunit.py` (PC),
using `pop_familiar.py`'s familiarity and garbage flags and `pop_synergy.py`'s ridge. Output `results/pop/fam_newunit.json`.

## Item 4: step ("new lineup") vs smooth

Same harness as FAMILIARITY.md: every 3rd ms_bench block, garbage time (g20: 4th quarter/OT stint starting at
|margin| ≥ 20) dropped from fit and scoring, training familiarity point-in-time by 30-day bucket, test familiarity
frozen at the cutoff.

| Arm | Columns added to DUNCAN-2's player ridge |
|---|---|
| base | none |
| smooth | offense / defense familiarity (FAMILIARITY.md) |
| step | offense-new, defense-new indicators: the five's familiarity is below the possession-weighted 20th percentile of **training** rows' familiarity at that block (cutoff recomputed per block from training rows only) |

Each form's lam_s chosen separately on the 2020-21/2021-22 blocks from {3e4, 3e5, 1e6, 3e6}; test 2022-23 onward.

**Decisive:** step − smooth test SSE gain, game bootstrap (2,000, seed 0). "Step is the better form" if CI lower > 0;
"smooth is better" if CI upper < 0; otherwise "equivalent". Step − base reported as well (step "works" if its CI
lower > 0). Secondary: step coefficients in points per 100 for a new offensive / defensive five; per season.

## Item 3: does familiarity improve game forecasts?

Game-level harness as in ms_spm / ABLATE (predicted home margin = sum over the game's stint rows of
± possessions × predicted points per 100 / 100), **fit on all rows** (game results include garbage time), lam = 3000
as DUNCAN-2 and each familiarity form at its item-4 chosen lam_s. Test games: the 30-day blocks above, seasons
2022-23 onward; scale for win probability: one logistic regression of home win on predicted margin per arm, fit on
the 2020-21/2021-22 blocks' games, applied unchanged to test.

Two versions of the familiarity term:
- **(R) realized lineups:** each row's own familiarity (the existing harness already uses the realised stint rows,
  so this is "given lineups", like AUDIT D1/D2).
- **(P) pregame expected (decisive):** each row's familiarity replaced by its team's expected familiarity = the
  possession-weighted mean familiarity of that team's offensive (defensive) rows in its previous 10 games before the
  test game, valued with the table frozen at the cutoff. Only the familiarity term is pregame; the rest of the
  harness uses realised possessions as before.

Metrics: log loss, margin MAE vs final margin. **Decisive:** (P) smooth − base log loss, paired game bootstrap;
"familiarity improves game forecasts" if CI upper < 0. Step (P), and both (R) versions, reported as secondary.

## Limitations

- The game harness conditions on realised possessions and lineups (as the existing ABLATE/D1 comparisons), so this
  is not a full pregame forecast even in (P).
- The step cutoff (20th percentile) is fixed here without tuning; other cutoffs not tried.
