# DUNCAN next, round 4: four basketball-motivated rating changes — protocol (recorded 2026-12-07, before any result)

Rules as MODEL_LINEAGE.md and AUDIT.md: no game on or after 2026-11-27 is used; duncan-2 and its live series are
unchanged; the 2022-26 test blocks are diagnostic only; scoring is pregame (`nc.score_pregame`) and stint-level, never
the realised-margin `game_margins`. A change that passes here can only become part of one new frozen version, scored
prospectively (live shadow, and the untouched 2015-16 season if its data is ready). Results go in
`DUNCAN_NEXT4_RESULTS.md`; negative results are kept.

## Arms (each a change to duncan2: λ 3000, half point-in-time luck target, SPM box prior, 0.5 mover pull)

**R1. Separate shrinkage for defense.** Box scores measure defense poorly, and defensive plus-minus is less
identifiable. The final ridge's penalty on defense columns is r × 3000 (offense stays 3000). r ∈ {0.5, 2, 4}.

**R2. Age curve in the prior.** A 21-year-old's box history understates where he is now and a 34-year-old's
overstates it. At each cutoff c: Δ_i = m_i(c) − m_i(c − 365) (the SPM prior at the two cutoffs, offense and defense
separately) for players with ≥ 500 decayed minutes at both, minus its minutes-weighted league mean (a league-wide shift
belongs to the intercept). Δ is averaged by age band (≤ 21, 22, 23, 24, 25, 26–27, 28–29, 30–31, 32–33, ≥ 34; age at c
from bio.parquet as N2), weighted by the smaller of the two minute totals, shrunk to 0 with a pseudo-weight of 2,000
minutes. The prior becomes m + κ · Δ̂(age); unknown age adds 0. κ ∈ {0.5, 1}.

**R3. Lower weight on noisier stints.** Points per possession vary more when more shots are threes. Each stint row's
weight is divided by v = (a + b · e3) / mean, e3 = the sum of the five offensive players' pre-cutoff three-point
attempts per 36 minutes (box features at the cutoff; known before the stint, so the weight does not depend on the
stint's own shots). a, b: least squares of (residual² × possessions) on e3 over rows in the 365 days before the cutoff,
residuals from the duncan2 fit at that cutoff; v clipped to [0.5, 2] and the weights renormalised to the same
possession-weighted mean. Final ridge only. No free parameter.

**R4. More luck removed on defense.** Defenders control almost nothing about free throws and little about opponent
three-point percentage. Offense ratings come from the usual fit (α = 0.5); defense ratings from a second fit with
the same prior on the target with α_D of the three-point and free-throw luck removed. Intercepts from the first fit.
α_D ∈ {0.75, 1.0}.

**R5. Per-team home edge.** Altitude, travel and arenas differ. Thirty extra columns H × [home team = t], fit jointly,
raw penalty P on each (same units as the intercepts; the shared home term is unpenalised as now). Stint predictions
add the home team's term on home-offense rows; pregame margins use b1 + h_home. P ∈ {3,000, 30,000}.

**Dropped from the list: team-season system terms.** Already tried (`ms_fix.py`, team_T: worse held-out stint R² at
every λ_T; `outcome_decomp.py`: team-season effects shrink to about 0). Not rerun.

## Scoring

All 44 ms_bench blocks; each arm is refit at each block's validation cutoff and test cutoff (movers as duncan2).

- **Primary (screen): held-out stint R² gain over duncan2 on the tuning blocks (2020-21, 2021-22).** Stint SSE as
  `Block.score` (linear map fit on validation rows), pooled; Δ R² = (SSE_ref − SSE_arm) / SST. Block-cluster bootstrap
  (2,000 draws, seed 0) over the 15 tuning blocks.
- Each arm's free parameter is chosen by tuning-block Δ stint R², then frozen (written to `results/next4/frozen.json`
  and committed before the test-block summary is printed).
- **Pass:** for the chosen value, Holm-adjusted (over R1–R5) block-bootstrap p < 0.05 for Δ stint R² > 0, and the
  pregame log-loss difference on the tuning blocks ≤ 0 (point estimate).
- **Secondary:** pregame log loss vs duncan2 and vs DARKO (block CIs), tuning and test.
- **Diagnostic only:** the same on the 29 test blocks.

Passing arms are combined (all passing changes at once, at their frozen values) into one candidate, scored once on
the test blocks as a diagnostic and then registered as a live shadow (primary: log loss vs duncan-2 with sequential looks as DSTATE_SHADOW Amendment 1;
stint-level MSE reported at every look, MODEL_LINEAGE rule). If nothing passes, nothing is registered.

## Item 10 (rule, effective now)

Every live shadow registered from now on reports the stint-level MSE comparison (as `dstate_stint.py`) at each look.
