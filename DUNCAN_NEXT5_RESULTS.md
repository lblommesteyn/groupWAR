# DUNCAN next, round 5: results (2026-12-07)

Protocol: DUNCAN_NEXT5.md (2d2159c). Frozen values: `results/next5/frozen.json` (934f9ac, committed before the summary).
Numbers: `results/next5/summary.json`. 44 ms_bench blocks; Part A pools all 44.

## Part A: the diagnostics overturn two earlier claims

### A1. Calibration slopes on held-out stints (1 = right size; above 1 = too timid; below 1 = too extreme)

| players | duncan-2 | DARKO |
|---|---|---|
| all | **1.16** (1.10, 1.22) | 1.01 (0.96, 1.06) |
| movers (test-block team ≠ main team) | **1.49** (1.15, 1.80) | 0.99 (0.78, 1.22) |
| everyone else | 1.15 (1.10, 1.21) | 1.01 (0.96, 1.07) |
| high usage (top 20%) | 1.24 (1.16, 1.32) | 0.92 (0.83, 1.00) |
| the rest | 1.10 (1.02, 1.18) | 1.10 (1.01, 1.17) |

- **duncan-2's ratings are slightly too bunched, not too spread.** The "slopes 0.6 to 0.8, too extreme" claim in
  earlier write-ups is DUNCAN-1's (λ 1000; paper Table `tab:slopes`, movers 0.61, stayers 0.72). It does not describe duncan-2, which has three times the penalty plus the mover pull.
- **For movers they are the most bunched (1.49).** The 0.5 pull toward the box prior shrinks movers' ratings
  more than their new-team results warrant. The earlier "0.62 for movers" is the same DUNCAN-1 table.
- **On a forecast this matters little.** The validation map rescales the whole rating sum, so a common scale factor
  costs nothing. Only relative scale between groups matters (movers vs others, high usage vs the rest).

### A2. Who is right where they disagree: duncan-2's share of the joint weight (0.5 = equal)

| players | duncan-2 weight share |
|---|---|
| all | **0.66** (0.55, 0.76) |
| high usage | **0.80** (0.61, 0.98) |
| the rest | 0.59 (0.49, 0.69) |
| movers | 0.74 (0.36, 1.00) |
| DUNCAN rates higher (gap > 0.5 SD) | 0.59 (0.46, 0.72) |
| DARKO rates higher (gap < −0.5 SD) | 0.68 (0.49, 0.87) |

- **At the stint level, duncan-2's ratings carry about two thirds of the predictive weight when both models are
  used together.**
- **It holds where DARKO rates players higher.** That includes the high-usage scorers (Tatum, Brunson and others),
  where duncan-2's view predicts better (0.80).
- **"DARKO is better on scorers" is not supported.** The disagreement is real, but duncan-2's side of it predicts
  stint outcomes better.
- **Caveat:** this is stint-level with realised lineups, the target duncan-2 is fit to, and the saved duncan-2
  ratings use hindsight movers. Pregame, the two are level (AUDIT.md, FRESH1516.md).

## Part B: no candidate passes

Tuning blocks: Δ stint R² ×10⁻³ vs duncan2, block CIs, Holm over 5 arms (H1 pending, counted).

| arm | value | Δ stint R² ×10⁻³ | Holm p | Δ pregame log loss | stratum Δ R² ×10⁻³ | slope | pass |
|---|---|---|---|---|---|---|---|
| M1 player × team deviations | P 10,000 | −0.13 (−0.29, +0.00) | 0.25 | +0.0004 | movers +0.01 (−0.07, +0.11) | 1.08 | no |
| S1 minutes-scaled shrinkage | M 3,000 | −0.01 (−0.09, +0.08) | 1.0 | +0.0005 | — | 1.04 | no |
| S2 global shrinkage | λ 6,000 | +0.04 (−0.20, +0.23) | 1.0 | −0.0008 | — | 1.36 | no |
| B1 draft / physical prior | — | −0.08 (−0.14, −0.00) | 0.25 | **+0.0018** (+0.0006, +0.0029) | short history −0.09 (−0.16, −0.02) | 1.13 | no |

- duncan2 slope on these blocks: 1.15 (tuning), 1.15 (test).
- **The test blocks agree (diagnostic):**
  - M1 −0.03, S1 −0.05, S2 +0.03 (n.s.).
  - B1 −0.08 (CI below 0), and its log loss is worse (+0.0009, CI above 0).
- **M1:** letting part of a rating stay with a team does not help, not even on mover stints.
- **S1, S2:** more or less shrinkage changes nothing measurable. That fits A1: the scale is fine up to a common factor.
- **B1:** the draft and physical prior makes duncan-2 worse, including on short-history players, the group it was
  meant to help. Drop it.

**H1 (history from 2013):** waiting on the 2016-19 fetch; reported below when run.

## What this means for "where DARKO beats DUNCAN"

| earlier claim | now |
|---|---|
| movers: DUNCAN 0.6 vs DARKO 1.0 | wrong for duncan-2. Its movers' ratings are too timid (1.49), yet still carry more weight than DARKO's. |
| spread: too extreme | wrong. Slightly too bunched (1.16), and harmless for forecasts. |
| high-usage scorers | DUNCAN's view predicts better (0.80 weight share). |
| rookies / short history | the bio prior fails; H1 pending. |
| own minutes | live shadow `iggy-b2-shadow-1` running. |
| pipeline reliability | `stint_checks.py`; passes on the 2013-16 and 2025-26 files. |

**Possible next test (not run, not pre-registered yet):** a weaker mover pull. A1 suggests k = 0.5 is too strong.
But the transaction-time evaluation (`results/corrected/movers.json`) found the pull improves stint R² over no pull.
A k ∈ {0.75, 1.0} screen on the pregame harness would settle which matters.

## H1: longer history (2026-12-07, after the 2016-19 fetch; `results/next5_h1/summary.json`)

**Data:** 2016-19 play-by-play fetched and scores rebuilt as FRESH1516 (3,923 of 3,933 games reconstruct).
`stint_checks.py` passes: 109.9 points per 100, no negative stints, minutes r 0.993. duncan-2 is unchanged except
that it is fit on stints and box scores from 2013-14 onward.

| | Δ stint R² ×10⁻³ vs duncan2 | Holm p (5 arms) | Δ pregame log loss | movers stratum | short-history stratum |
|---|---|---|---|---|---|
| **tuning 2020-22** | **+0.54 (+0.24, +0.93)** | **0.005** | −0.0011 (−0.0049, +0.0027) | +0.47 (+0.06, +0.84) | +0.59 (+0.25, +1.00) |
| test 2022-26 (diagnostic) | +0.05 (+0.01, +0.10) | 0.068 | +0.0000 (−0.0003, +0.0003) | +0.05 (−0.00, +0.12) | +0.06 (+0.02, +0.12) |

**H1 passes the pre-registered screen.**
- Its tuning stint gain is clear, Holm p 0.005.
- The pregame log loss point estimate is ≤ 0.
- It is the only one of the five arms that passes.

**The gain shrinks as duncan-2's own history grows:**
- In 2020-22, duncan-2 had only one to three seasons of data, and six more seasons help, most for short-history
  players and movers.
- By 2022-26 the extra seasons carry little weight under the one-year half-life. The stint gain is a tenth the size
  (still above 0), and pregame it is exactly level.
- Live in 2026-27 the extra seasons sit six or more half-lives back, so the expected live difference is close to 0.

Per the protocol, H1 is the candidate to register as a live shadow. Because its expected live effect is near zero, a
shadow would take many seasons to say anything. Registration waits for the owner's decision (court-live is not
changed here).
