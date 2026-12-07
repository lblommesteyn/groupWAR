# DUNCAN next, round 4: results (2026-12-07)

Protocol: DUNCAN_NEXT4.md (6c3cf24). Values frozen on the tuning blocks (ed8f04a) before the test-block summary.
Δ stint R² in units of 10⁻³ (duncan2's held-out stint R² is about 6 × 10⁻³). Block-cluster bootstrap 95% CIs; Holm
over the five arms. Pregame log loss as `nc.score_pregame`. Full numbers: `results/next4/summary.json`.

| arm | frozen value | tuning Δ stint R² | Holm p | tuning Δ pregame log loss | test Δ stint R² (diagnostic) | test Δ pregame log loss |
|---|---|---|---|---|---|---|
| R1 defense shrinkage ×r | r = 2 | −0.056 (−0.225, +0.068) | 1.00 | −0.0006 (−0.0030, +0.0023) | −0.089 (−0.176, −0.019) | +0.0009 (−0.0003, +0.0020) |
| R2 age curve in the prior | κ = 1 | +0.020 (−0.023, +0.071) | 1.00 | −0.0001 (−0.0006, +0.0004) | −0.023 (−0.042, −0.002) | +0.0005 (+0.0002, +0.0008) |
| R3 variance weights | — | −0.015 (−0.135, +0.072) | 1.00 | +0.0001 (−0.0015, +0.0017) | +0.001 (−0.008, +0.009) | +0.0000 (−0.0001, +0.0002) |
| R4 more defensive luck removed | α_D = 0.75 | +0.021 (−0.079, +0.114) | 1.00 | +0.0001 (−0.0016, +0.0021) | +0.039 (−0.016, +0.094) | +0.0001 (−0.0007, +0.0009) |
| R5 per-team home edge | P = 30,000 | +0.000 (−0.009, +0.007) | 1.00 | +0.0001 (−0.0001, +0.0004) | −0.004 (−0.012, +0.004) | −0.0001 (−0.0003, +0.0001) |

**Verdict: none passes.** Nothing is combined or registered.

- R1: the tuning blocks preferred a heavier defense penalty only weakly (every value lost to duncan2), and on the test
  seasons r = 2 is worse on stints. One λ for both sides is already about right.
- R2: the age-curve prior is a small gain on the tuning seasons and a small loss on the test seasons (pregame CI above
  0). The box prior's 365-day history plus daily refits already track in-season development.
- R3: weighting by the lineup's expected three-point volume changes nothing. Shot mix does not shift the per-possession
  variance enough to matter at stint level.
- R4: removing more of the defense's shooting luck is the only arm positive in both periods, but small and inside the
  noise in both.
- R5: team-specific home edges shrink to almost nothing at the chosen penalty and change nothing; the lighter penalty
  was worse.

With AUDIT.md this makes five rounds (about 47 arms) in which no change to the duncan2 rating fit has produced a
reliable gain pregame. The remaining forecast error is dominated by who plays and by game-level noise, not by the
rating fit.
