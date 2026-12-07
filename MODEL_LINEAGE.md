# DUNCAN model lineage and names (2026-12-06)

> **Audit note (2026-12-07, AUDIT.md):** the realised-stint harness added b0 × (home − away possessions) to DUNCAN margins only. Without it, or scored pregame, duncan2 beats DARKO (−0.0044 to −0.0049 log loss) and most realised gains shrink (NEXT3-C1 −0.0037 → −0.0007 pregame, CI includes 0). Verdicts marked not robust in AUDIT.md (block-clustered CI or Holm across 42 arms): W4, M1a, A1, N1, W2.

Several sessions ran overlapping model rounds on the same harness. This file is the single map of names. Each result
file stays where it is. **When citing a test, use its prefix** (CAUSAL-C3, NEXT3-C1), because bare "C1" and "C2"
mean different things in different files.

## Versions

| name | what | status | where |
|---|---|---|---|
| duncan-1 | spm_lpit_h, λ 1000 | never deployed | court-live HOLDOUT.md |
| **duncan-2** | λ 3000, movers pulled halfway | **live since 2026-11-27; the only series in the DUNCAN vs DARKO verdict** | HOLDOUT.md, `live_forecast.py` |
| duncan-3 (candidate) | duncan-2 with a per-player mover pull (role crowding / scheme change) | pre-registered 2026-11-27, test at the 2027 trade deadline | HOLDOUT.md, `ms_movers_trk.py` |
| **duncan-state** | duncan-2 + score-state columns in both ridges (7 columns: CAUSAL-C3 + C3b `c3_prior`) | **live shadow `duncan-state-shadow-1` from 2026-12-07 pm; decisive look at 400 games** | `DSTATE_SHADOW.md`, `dstate.py` |
| iggy-b2-shadow-1 | duncan-2 ratings with IGGY B2 minutes | live shadow since 2026-12-05 | `IGGY_SHADOW.md` |

## Game-state adjustment was found twice, independently

| | NEXT3-C1 (`next3_c1.py`, DUNCAN_NEXT3_RESULTS.md) | CAUSAL-C3 + C3b `c3_prior` (`causal_c3*.py`, CAUSAL.md) |
|---|---|---|
| columns | lead, lead × Q4/OT, big late lead (3) | margin, margin², Q4/OT, margin × Q4/OT, time in period, 120-s run, garbage (7) |
| ridges | both (prior target + final) | both (C3: final only, −0.0028; C3b adds prior target, −0.0009 more) |
| test Δ log loss vs duncan2 | −0.0037 (−0.0049 to −0.0026) | −0.0028 − 0.0009 ≈ −0.0037 |
| vs darko_cal | +0.0001 | +0.0002 |
| what carries it | lead and lead × late (big-late flag ≈ 0) | margin and margin × Q4 (CAUSAL-C3b ablation; others ≈ 0) |

These are the same model in substance. The 7-column version adds nothing measurable over the 3-column one. Both were
chosen on the same 29 test blocks, so the live shadow is their joint test. Registering NEXT3-C1 as a second shadow
would add nothing: the live series could not tell the two apart.

## Other names that collide

- NEXT3-C2 (surprise absences priced right) ≠ CAUSAL-C2 (player-level slope on foul benchings).
- DUNCAN_NEXT round 1 "M1–M5", round 2 "N1–N6" and round 3 "W/A/C" items are listed in their own results files. The
  50/50 DARKO blend has passed every time it was tried: round 1 (vs duncan2, −0.0065) and CAUSAL-C3b (c3 + DARKO vs
  DARKO, −0.0035).

## Rule from here

The backtest test blocks have been used by four rounds. They are now **for diagnostics only**. A new model idea can
still be screened on the tuning blocks, but it only counts once it has been frozen and has passed a live shadow.
Pending NEXT3 round 4 (combining W4, W2 and A1 with C1) should take duncan-state as its base, and its result can only
lead to a new shadow version, not to a backtest claim.

**Scoring (from 2026-12-07, AUDIT.md):** any new backtest is scored pregame (`next_common.score_pregame`), not by
`game_margins` on realised stints, and its CIs are block-clustered with a Holm correction over the arms in its round.
