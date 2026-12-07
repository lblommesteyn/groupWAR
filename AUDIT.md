# Audit of the DUNCAN backtest rounds (recorded 2026-12-07, before any of these results)

An outside-style review of DUNCAN_NEXT rounds 1–3 and CAUSAL raised four problems with how arms were scored. This file
fixes what will be checked and what each outcome means before anything is computed. Everything here is diagnostic: it
can retract or qualify earlier claims, but it cannot select a new model (the test blocks are diagnostic-only,
MODEL_LINEAGE.md).

## The problems

1. **Harness ≠ forecasting task.** `next_common` builds each game margin from the game's realised stints weighted by
   each side's own possessions, and DUNCAN's stint prediction includes the intercept b0, so DUNCAN's margin carries
   b0 × (home − away possessions); DARKO's realised margin does not. Realised lineups also carry garbage time and
   foul-outs. In the pregame harness of round 1 (M1b) duncan2 beat DARKO (−0.0044 log loss, CI −0.0088 to +0.00001),
   while in the realised harness it loses (+0.0038). C1 (game state) was never scored pregame.
2. **Bootstrap unit.** CIs resample games; calibration and ratings are shared within a block.
3. **Multiplicity.** About 32 arms have been scored on the same 29 test blocks; no correction was applied.
4. **Mover hindsight in the harness reference.** `nc.movers` flags a mover from the team he plays for in the test
   block's own rows.

## Checks

- **A1–A3** (`audit_pregame.py`, all 44 blocks): duncan2, duncan2 with movers flagged from the 10 days before each
  cutoff (`d2_nohs`), NEXT3-C1 and DARKO, each scored three ways: realised (as before), realised without b0, and
  pregame (M1b's Pregame: players who played, minutes = mean of previous 10 games). Differences with block-cluster
  bootstrap CIs (29 test / 15 tuning blocks, 2,000 draws, seed 0). Also corr(possession difference, home win).
- **A4** (`audit_ledger.py`): every arm saved on the test blocks, minus duncan2 and minus DARKO, with game and
  block-cluster bootstrap CIs and Holm-adjusted block p-values across all saved arms.

## What the outcomes mean (fixed now)

- If duncan2 − DARKO pregame is ≤ 0 (point estimate), the statement "duncan2 loses to DARKO on the backtest" is
  withdrawn from results files and the paper and replaced by the harness-specific statement.
- If C1 − duncan2 pregame has a block CI that includes 0, the backtest gain of C1/duncan-state is described as
  harness-dependent; the live shadow stays as registered (it is the real test) and its expectation is lowered.
- An earlier "improves" verdict whose block CI includes 0 or whose Holm p ≥ 0.05 is marked "not robust" in its results
  file (the original verdict text is kept, with the note beside it).
- If `d2_nohs` differs from duncan2 by more than 0.001 in either direction, the harness reference is reported as
  biased by mover hindsight.
