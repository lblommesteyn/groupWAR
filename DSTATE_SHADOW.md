# duncan-state live shadow (`duncan-state-shadow-1`), registered 2026-12-06 before its first forecast

> **Audit note (2026-12-07, AUDIT.md):** the realised-stint harness added b0 × (home − away possessions) to DUNCAN margins only. Without it, or scored pregame, duncan2 beats DARKO (−0.0044 to −0.0049 log loss) and most realised gains shrink (NEXT3-C1 −0.0037 → −0.0007 pregame, CI includes 0). Verdicts marked not robust in AUDIT.md (block-clustered CI or Holm across 42 arms): W4, M1a, A1, N1, W2.

**Name.** CAUSAL.md C3b called this model "duncan-3". court-live HOLDOUT.md already reserves that name for the
movers rule (pre-registered 2026-11-27, test at the 2027 trade deadline), so this model is **duncan-state**.

**Why.** Every model change since duncan-2 was chosen on the same 29 backtest test blocks, by this session (CAUSAL C3,
C3b) and by others (DUNCAN_NEXT rounds 1–3). After that many looks, backtest passes are partly selection. Games played
after a version is frozen are the only clean test. This series freezes duncan-state and scores it only on later games.

**What is frozen.**

| item | value |
|---|---|
| model | `dstate.py`: duncan-2 + seven unpenalised game-state columns + box prior fit on the state-adjusted target (CAUSAL.md C3b arm `c3_prior`, frozen by the C3b rule, b8ec5f6) |
| daily run | `dstate_shadow.py`: refit on all games before the date, movers pulled halfway (current DARKO team ≠ team of most possessions in the last 120 days, as duncan-2 live) |
| code hash | SHA-256 of `dstate.py` + `dstate_shadow.py` (LF), first 16 hex: `e497f239c405d982` (also written into every forecast as `code_hash`) |
| calibration | `results/latent/live_calib_dstate.json`, made by `calibrate_dstate.py` exactly as duncan-2's `live_calib_v2.json` (same 1,079 games of 2024-25 and 2025-26, λ 3000, k 1): intercept 0.00213, slope 0.12610. SHA-256 `4694e8f241c36010671faf23cfcf1557ddf08ca5aacb233ae782b2a2855b70a0` |
| playing time, DARKO side | taken unchanged from the same day's duncan-2 pm forecast (`forecasts/{date}-pm.json`, whose SHA-256 is recorded) |

**How it runs.** The PC task `DStateShadowPm` (on demand) is started by `daily_pc_pm.bat` only after the duncan-2 pm
forecast is written, committed and pushed, like `IggyShadowPm`. It cannot delay or change a duncan-2 forecast. It
writes `court-live/forecasts/shadow/{date}-pm-dstate.json` (never overwritten) and pushes it. That push triggers the
publication receipt. `score.py` reads only top-level `forecasts/*.json`, so the duncan-2 scoreboard is unaffected.

**First forecast:** the 2026-12-07 pm run. A dry run for 2026-12-06 (7 games, written outside court-live) checked the
pipeline only. It is not part of the series.

**Scored games.** A game counts only if its shadow file has a publication receipt before tip-off, under the same rule
`score.py` applies to duncan-2. Finals come from `score.py`'s `final()`, as fixed on 2026-12-06.

**Metrics.** All use the injury-adjusted pm probabilities (`d3_inj_p`, `duncan2_inj_p`, `darko_inj_p`,
`blend_d3_inj_p`) on the same scored games.

1. **Primary:** log loss of duncan-state minus duncan-2.
2. duncan-state minus DARKO.
3. Blend (duncan-state + DARKO, 50/50) minus DARKO.

Each comes with a paired game-bootstrap 95% CI (4,000 draws, seed 0). The non-injury versions are reported as
secondary.

**One decisive look at 400 scored games.** A metric "passes" if its CI is below 0. Interim tallies may be shown, but
nothing is changed or stopped because of them. duncan-2 stays the live model and remains the only series in the
pre-registered DUNCAN vs DARKO verdict (HOLDOUT.md). If duncan-state passes metric 1, it becomes the candidate for the 2027-28
fixed version. That decision is taken then, not now.

**Expectation.** The backtest gain of duncan-state over duncan-2 is about 0.0037 log loss (C3 + C3b). Bootstrap power at 400
games is low for that size (per-game log-loss differences have SD ≈ 0.03 to 0.05). A pass at 400 games is evidence, and
a null is expected more often than not. The blend's backtest gain over DARKO (0.0035) is similar. The look stays at 400
regardless.

## Amendment 1 (2026-12-07, before the first shadow forecast; prompted by AUDIT.md)

AUDIT.md found that most of duncan-state's backtest gain came from the scoring harness: scored pregame, the way these
forecasts are made, its gain over duncan-2 is −0.0007 log loss (CI −0.0018 to +0.0003). A single look at 400 games
has almost no power for that. Two changes, made before any shadow forecast exists:

1. **Group-sequential looks for the primary metric.** Looks at 400 and 800 scored games and a final look at the
   last scored game of the 2026-27 regular season (planned ≈ 1,000). Lan-DeMets O'Brien-Fleming spending, two-sided α
   0.05, information fraction = scored games / planned final count. With fractions 0.4, 0.8, 1.0 the |z| boundaries are
   3.10, 2.20 and 2.06; at each look they are recomputed from the actual fractions (`next` from the spending function,
   simulation as in AUDIT.md). z = mean per-game log-loss difference / its game-bootstrap SE (4,000 draws, seed 0).
   The series stops at the first look whose |z| crosses the boundary; otherwise the final look decides. Metrics 2 and 3
   are reported at the same looks, descriptively.
2. **Stint-level secondary metric** (`dstate_stint.py`, frozen with this amendment): on the live stints of the
   counted games, possession-weighted MSE of stint points per 100 and of the luck-adjusted target, duncan-state minus
   duncan-2, each model's own ratings and intercepts from that date's files, paired game bootstrap 95% CI. Reported at
   every look; it never decides the version.

Expectation, revised: a gain near 0.0007 log loss will most likely end as a null at season end. A null means "no
gain large enough to see", not "worse".
