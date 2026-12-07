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

## Results (2026-12-07, after the protocol above, d34c03f)

### A1–A3: three ways of scoring the same ratings (test blocks, 4,204 games; block-cluster 95% CIs)

| log loss | realised (as before) | realised, b0 removed | pregame |
|---|---|---|---|
| duncan2 | 0.61494 | 0.60620 | 0.60601 |
| NEXT3-C1 | 0.61121 | 0.60452 | 0.60531 |
| DARKO | 0.61111 | 0.61111 | 0.61038 |

| difference | realised | b0 removed | pregame |
|---|---|---|---|
| duncan2 − DARKO | +0.0038 (−0.0018 to +0.0097) | −0.0049 (−0.0093 to −0.0004) | −0.0044 (−0.0086 to +0.00002) |
| C1 − duncan2 | −0.0037 (−0.0047 to −0.0028) | −0.0017 (−0.0028 to −0.0007) | −0.0007 (−0.0018 to +0.0003) |
| C1 − DARKO | +0.0001 (−0.0054 to +0.0058) | −0.0066 (−0.0107 to −0.0025) | −0.0051 (−0.0089 to −0.0010) |
| d2 without mover hindsight − duncan2 | +0.0001 | +0.0001 | +0.0002 (−0.0002 to +0.0005) |

Tuning blocks (1,853 games), pregame: duncan2 − DARKO −0.0004 (−0.0059 to +0.0041); C1 − duncan2 +0.0001
(−0.0016 to +0.0015).

The b0 term is noise, not leakage: b0 ≈ 112 points per 100, and the possession difference is almost uncorrelated with
the result (r = 0.007 test, 0.03 tuning). It adds about 1.1 points of noise per possession of imbalance to DUNCAN's
realised margin only. Removing it lowers duncan2's realised log loss by 0.0087, more than any model change tried in
four rounds. Live forecasts never had it (`live_forecast.py`: home edge + shares × ratings).

### A4: ledger of all 42 saved test-block arms (`results/audit/ledger.json`)

Holm-adjusted block-bootstrap p < 0.05 against duncan2: every DARKO blend (−0.0061 to −0.0077), C1 and the CAUSAL-C3
family (−0.0019 to −0.0042), and `m1b_1.0` (a pregame arm, so its gain over the realised duncan2 is the harness gap
above, not M1). Not robust (block CI includes 0 or Holm p ≥ 0.05): W4 (Holm 0.15), M1a (0.22), A1 (0.15), N1 (block
CI −0.0022 to +0.0002), W2 (−0.0016 to +0.0001). Against DARKO, nothing passes Holm, including the C1 + DARKO blend
(−0.0039, Holm 0.29). In the realised harness DARKO's own lead over duncan2 was never significant once clustered
(−0.0038, −0.0097 to +0.0018).

### What this means, applying the rules above

- **duncan2 does not lose to DARKO on the backtest.** Its deficit was the b0 term in the realised harness. Scored the
  way live forecasts are made, duncan2 is ahead of DARKO by 0.0044 (CI touches 0) and by 0.0049 with the realised
  lineups minus b0 (CI below 0). The statement "duncan2 has higher log loss than DARKO" is withdrawn wherever it
  appears.
- **NEXT3-C1 / duncan-state is harness-dependent.** About 80% of its realised gain disappears pregame (−0.0037 →
  −0.0007, CI includes 0; tuning blocks +0.0001). About half of it goes when b0 is removed (C1 partly cancelled that
  noise), and most of the rest does not carry over from realised lineups to pregame. The live shadow
  stays as registered; its expected gain over duncan-2 is now about 0.0007, which 400 games cannot detect.
- **Not robust:** W4, M1a, A1, N1, W2 (notes added to their results files).
- **Mover hindsight in the harness reference:** negligible (|Δ| ≤ 0.0002).
- The W0 diagnosis ("DUNCAN loses on regulars, 60% calibration") was measured on the b0-contaminated margins and is
  superseded.
