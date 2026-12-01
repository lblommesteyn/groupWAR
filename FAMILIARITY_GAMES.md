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

## Results (`fam_newunit.py` on the PC, 2026-11-30; results/pop/fam_newunit.json; run once)

**Item 4 (possession level, garbage time excluded; test 2022-23 to 2025-26, 1,257 games).** Both forms chose
lam_s = 3e4 (lightest in the grid). Step cutoff (training 20th percentile) ≈ 0.97–1.2 across blocks.

| | SSE gain | 95% CI |
|---|---|---|
| smooth vs base | +0.0245% | +0.011 .. +0.038 |
| step vs base | +0.0155% | +0.003 .. +0.029 |
| **step − smooth (decisive)** | −0.009% | −0.022 .. +0.005 |

Per season, step vs base: 2023 +0.014, 2024 +0.027, 2025 +0.019, 2026 +0.005 (only 2024's CI clears 0).
Step coefficients: a brand-new offensive five scores **−1.9 points per 100** vs its ratings (−2.5 .. −1.5 across
the 12 blocks, negative in all); a new defensive five −0.07 (sign flips). Decisions: **the step works, but the two
forms are equivalent** (the smooth form is nominally better). The smooth form stays the default description; "new
units lose about 2 points per 100 on offense" is an equally supported way to say it.

**Item 3 (game level, fit on all rows; 655 tuning games, 1,257 test games; base margin vs actual r = 0.465).**

| Test (1,257 games) | Log loss | − base (95% CI) | Margin MAE | − base (95% CI) |
|---|---|---|---|---|
| DUNCAN-2 (base) | 0.6206 | | 11.054 | |
| + smooth, realized lineups (R) | 0.6179 | −0.0028 (−0.0053, −0.0002) | 10.994 | −0.060 (−0.094, −0.027) |
| + step, realized (R) | 0.6187 | −0.0019 (−0.0035, −0.0005) | 11.023 | −0.031 (−0.052, −0.008) |
| **+ smooth, pregame expected (P, decisive)** | 0.6197 | −0.0009 (−0.0027, +0.0011) | 11.037 | −0.017 (−0.043, +0.009) |
| + step, pregame expected (P) | 0.6204 | −0.0002 (−0.0012, +0.0008) | 11.057 | +0.002 (−0.011, +0.016) |

Pre-registered decision: **familiarity does not improve pregame game forecasts** (P CI includes 0). Given the
lineups actually used, it does help (R), by about the size of DUNCAN's edges elsewhere in ABLATE.

**Reading.**
- The effect is real at the lineup level and at the game level *if you know which lineups played*, but a team's
  average familiarity over its last 10 games carries almost none of it: the gain comes from specific unfamiliar
  units (injury fill-ins, new arrivals, end-of-rotation groups) appearing in a particular game, which a pregame
  team average cannot see.
- So for DUNCAN's game forecasts it is not worth adding now; for GroupWAR / lineup evaluation (given lineups) it is.
  A pregame version would need the expected lineups (IGGY minutes → likely units), not a team average.
- Exploratory development data (blocks reused from earlier work); holdout and live forecasts untouched.
