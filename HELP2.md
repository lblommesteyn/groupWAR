# Cost-aware help: a bounded experiment

Development data: 2025-26 regular season (archive) for building and fitting; 2026-27 games before the holdout
(2026-10-20 to 2026-11-26, CourtSketch feed) as the later test. Nothing touches DUNCAN-2, live forecasts, the
2026-11-27+ holdout (DUNCAN, BOWEN, IGGY shadow) or any production path. Automated checks only. 2025-26 has been used
heavily in earlier development (holes, EPV, NAV, CUT/HELP, the existing-tracking test); 2026-27 pre-holdout games were
used to train BOWEN v3 but never for any help analysis.

Code: `help2_frames.py` (uniform frames, both seasons), `help2.py` (rows), `help2_eval.py` (this protocol),
`tm_holder_audit.py` (passing-feature audit). Inputs from `holder_fix.py` (cleaned holder, causal velocity,
forward-filtered assignment).

## Three layers (kept separate)

1. **Before the decision (t_d and earlier):** opportunity = an attacker holding the ball ≥ 18 ft from the rim with
   rim-ward speed ≥ 8 ft/s over the last 0.2 s (backward difference), driver observed at t_d and t_d − 0.2 s.
   Opportunity state and, per off-ball defender j, his geometry, his man m (forward-filtered assignment), the man's
   spot and the distance from m to the nearest other defender at t_d. Two model expectations computed from this layer
   only (fit on earlier windows):
   - **Expected rim danger** ED = P̂(driver within 6 ft of the rim within 2 s | state) × 2 × driver's shrunk FG%
     (box, earlier games). Expected points.
   - **Expected cost of leaving the assignment** EC_j = P̂(m gets the ball open within 2.5 s | state, j leaves) ×
     m's shot value from that spot (3 × shrunk 3P% beyond the arc, else 2 × shrunk 2P%; earlier games). The
     probability model is fit on training rows where the defender left his man (gained ≥ 4 ft) and excludes j's own
     position, so it estimates what is exposed if he goes. Expected points.
   - Balance Bz_j = (ED − EC_j), standardized with the training window's SD.
2. **The defender's action (t_d → +1.0 s):** help_j = distance to the driver closed. (Also recorded: distance gained
   from his man.)
3. **Subsequent responses and outcomes (after t_d, never inputs):** teammate coverage of m (nearest other defender
   at +1.0 s and +2.0 s; rotated = within 6 ft at +1.0 s), driver penetration (≤ 6 ft within 2 s), open catch (an
   attacker other than the driver gains the ball within 2.5 s with no defender within 6 ft; cleaned holder),
   breakdown = penetration or open catch, possession points.

## Input checks (results/help2/input_quality.json; inputs only)

- Frames: 553 games (2025-26), 246 (2026-27). Attack direction from where each team holds the ball reproduces the
  shot-based holes.py orientation in 100% of common frames.
- **Data-source shift:** all ten players observed in 52% of 2025-26 frames vs 97% of 2026-27 frames; 2026-27 has
  more position jumps (1.8% of frame-to-frame speeds > 30 ft/s vs 0.04%) and more half-court frames per game (9,355
  vs 5,621). Rules are therefore per row and identical in both seasons: helper and his man observed at t_d, no actor
  above 35 ft/s over [t_d − 0.2, t_d + 1.0], not a double on the driver; opportunity: teams consistent, on-ball
  defender observed, ≥ 3 eligible helpers. Eligible: 56,188 opportunities / 208,514 helper rows (2025-26);
  39,550 / 154,513 (2026-27). Pre-decision geometry and the action have similar distributions across seasons
  (median help 4.9 vs 5.4 ft; median helper-to-driver 22.9 vs 23.0 ft). The cross-season test also crosses a
  measurement change; that is a limitation, not something this design removes.
- Passing features (tm_holder_audit.py, 553 games): tracking_metrics' holder sequence turns brief defender contacts
  into possession changes. A cleaned variant halves lost passes (−51%) and trims touches (−11%); passes (−0.6%,
  player r 0.9995) and potential assists (−3.5%, r 0.998) are robust and agree with box assists (r 0.80, 0.96).
  Lost passes agree weakly with turnovers (r 0.23 raw, 0.27 clean). **Used:** passes per 36 and pot_ast_x per pass
  from the cleaned counts. **Not used:** lost passes, touches, hold time per touch.

## Player parameters (from earlier games only)

Residual r = help − f(pre-decision layer, including ED and EC_j), f = gradient boosting cross-fit by 5 game folds
inside the window. Hierarchical linear model r = τ_p + γ_p · Bz + ε, (τ_p, γ_p) ~ N(μ_role, Σ), role = tercile of
defensive rebounds per 36 (earlier box); μ, Σ, σ² by EM; posterior means used. **τ = help tendency** beyond
context; **γ = help responsiveness to the danger–cost balance** (how much more a player helps as rim danger outweighs
the exposed cost, relative to typical). γ describes behaviour; it is not a measure of correct decisions.
Players without rows get their role mean.

## Frozen evaluation

**Windows.** 2025-26: P1 01-19 – 02-28, P2 03-01 – 03-22, P3 03-23 – 04-12. Test T: 2026-27 10-20 – 11-26.
Prediction rows: training = P3 opportunities with W = P1+P2 (ED/EC models, f and parameters fit on W);
test = T opportunities with W = all 2025-26.

**Models** (L2 logistic for binary targets, ridge for points; scaler, fill values and penalty, chosen by 5 game-fold
CV from {0.01, 0.1, 1, 10} (C) or {1, 10, 100, 1,000} (alpha), fit on training rows only):
- A: opportunity state; ED; mean and max EC_j over eligible helpers; mean helper geometry (j_drv, j_rim, j_path);
  existing statistics from W: helpers' mean DARKO d_dpm (last value before W ends), box stl/blk/dreb/pf per 36 and
  minutes per game, existing tracking help rates (cleaned tracking_metrics: help_move per help, beaten per 36,
  closeout residual per closeout); driver DARKO o_dpm, box pts/fta/ast per 36, passes per 36 and pot_ast_x per pass
  (cleaned); on-ball defender DARKO d_dpm.
- B: A + mean τ̂ over helpers + Σ_j (τ̂_j + γ̂_j·Bz_j) + Σ_j (τ̂_j + γ̂_j·Bz_j)·EC_j.

**Primary:** breakdown; ΔLL = log loss(B) − log loss(A) on T; paired bootstrap over T games (2,000, seed 0).
Minimum useful: ΔLL ≤ −0.1% of LL(A) with upper CI < 0. **Secondary:** penetration, open catch (log loss),
possession points (MSE).
**Negative controls** (primary target, 20 permutations each; B must beat both control means): (c1) parameters
shuffled among the opportunity's eligible helpers (same team, lineup and role mix; breaks the link between a helper's
parameters and his own danger/cost situation); (c2) each helper's parameters replaced by those of a random player
on the same 2026-27 defensive team in the same role tercile.

**Repeatability (2025-26):** split-half (each helper's games alternated; parameters per half, residuals cross-fit on
all 2025-26), players with ≥ 100 eligible rows in each half; Pearson r for τ̂ and γ̂ with player-bootstrap CI
(2,000, seed 0); placebo: helper labels shuffled within opportunities (20 draws); team-centred τ̂. Chronological:
P1+P2 vs P3 (≥ 60 rows each). Cross-season (after the test): all 2025-26 vs 2026-27 parameters (≥ 100 rows each).
**Transfer (2025-26):** opponent-team groups (seed-0 split) and driver types (driver ast per 36 above / below the
median), ≥ 50 rows per part; across teams within 2025-26 (≥ 100 rows on each of two teams) and across seasons for
players on a different team in 2026-27 (≥ 100 rows each), "insufficient" if fewer than 10 players.
**Redundancy:** CV R² of τ̂ and of γ̂ on the existing player features in A (players with ≥ 200 rows).
**Teammate responses (descriptive only):** in 2025-26, rotation rate and open-catch rate of the man by help
tercile × EC tercile.

**Verdicts, separately for τ and γ:** unreliable (split-half lower CI ≤ 0.2 or ≤ placebo + 0.2); redundant
(reliable, CV R² ≥ 0.5); useful descriptive information (reliable, not redundant, but fails any of: primary
prediction criterion, beating both controls, opponent transfer lower CI > 0, chronological lower CI > 0); promising
enough for a separate DUNCAN-prior experiment (all pass). B contains both parameters, so the prediction result is
shared. No other measures, targets, windows or model classes will be tried.

## Results (`help2_eval.py`: dev → eval_dev.json, test run once → eval_test.json)

Eligible opportunities: P1 19,874; P2 16,995; P3 19,319; T 39,550 (246 games). 545 defenders with parameters
(2025-26). EM: role means for (τ, γ) rise from guards to bigs (bigs (−0.13 → +0.20) respond most to the balance).

**Repeatability and transfer (2025-26 unless stated)**

| | τ (help tendency) | γ (responsiveness to danger − cost) |
|---|---|---|
| split-half r (348 players, ≥ 100 rows per half) | 0.51 (0.44, 0.59) | 0.68 (0.63, 0.74) |
| placebo: helpers shuffled within opportunities (mean, range) | 0.12 (−0.04, 0.25) | 0.02 (−0.22, 0.17) |
| team-centred | 0.51 (0.43, 0.58) | — |
| chronological P1+P2 → P3 (317) | 0.51 (0.44, 0.58) | 0.71 (0.66, 0.76) |
| opponent-team groups (403) | 0.55 (0.48, 0.61) | 0.74 (0.70, 0.77) |
| driver types (413) | 0.52 (0.45, 0.59) | 0.72 (0.68, 0.77) |
| across teams within 2025-26 | insufficient (6 players) | insufficient |
| **2025-26 → 2026-27** (304 players, ≥ 100 rows each) | **0.56 (0.48, 0.63)** | **0.74 (0.68, 0.79)** |
| players on a new team in 2026-27 (73) | 0.54 (0.35, 0.68) | 0.73 (0.64, 0.82) |
| redundancy: CV R² on existing features (364) | 0.35 | **0.64** |

Post-hoc check (not pre-specified): the role-based prior shrinks both halves toward the same role mean, which
inflates agreement. With a single common prior: split-half τ 0.47 (0.40, 0.55), γ 0.45 (0.37, 0.54); chronological
τ 0.47, γ 0.49; redundancy R² τ 0.33, γ 0.48. Per-player least squares without any prior: τ 0.36, γ 0.33 (0.23,
0.43). Both remain well above the placebo; γ's apparent edge over τ is mostly the role prior.

**Prediction on 2026-27 (opportunity level; models fit on 2025-26 P3 with parameters from P1+P2, applied with
parameters from all 2025-26)**

| Target (base rate) | A | B | Δ (B − A) | 95% CI | constant |
|---|---|---|---|---|---|
| breakdown, primary (0.42) | 0.66534 | 0.66533 | −0.001% | −0.02% to +0.02% | 0.68143 |
| driver penetration (0.13) | 0.30107 | 0.30104 | −0.012% | −0.03% to +0.004% | 0.37909 |
| open catch (0.33) | 0.64461 | 0.64356 | **−0.16%** | −0.19% to −0.13% | 0.63378 |
| possession points (MSE) | 2.3158 | 2.3166 | +0.03% | +0.0005% to +0.07% | 2.3072 |

Primary criterion not met. B does not beat the controls: shuffling parameters among the opportunity's own helpers
gives −0.019% (range −0.028% to −0.010%), better than B; same team and role, −0.006%. The open-catch gain is
significant, but both A and B are worse than a constant on 2026-27 for that target (the base rate and feed
changed between seasons), so it reflects a partial correction of a miscalibrated baseline rather than a clean
predictive gain. Points: B slightly worse.

**Teammate responses (2025-26, descriptive only, never inputs).** When the exposed cost is high, teammates rarely
cover the left man within 1 s (rotation 5–7% in the top EC tercile, against 13–23% in the bottom), and the man's open
catch rate rises with both help and EC (3% for low help, low EC to 13% for high help, high EC). Help toward the
driver in high-cost spots is followed by more open catches; this is an association, not an effect estimate.

## Verdicts (frozen rules)

- **τ, help tendency: useful descriptive information.** Reliable (split-half 0.51 vs placebo 0.12; 0.47 without
  the role prior), stable forward in time and across seasons and data feeds (0.56), follows players to new teams
  (0.54, 73 players), transfers across opponents and driver types, mostly not explained by existing features (R²
  0.35). It does not improve prediction of breakdowns, penetration or points beyond the baseline, and does not
  beat the controls.
- **γ, responsiveness to the danger–cost balance: redundant.** Repeatable and stable across seasons, but existing
  features (mostly rebounding/blocking role) explain R² 0.64 (0.48 without the role prior: borderline). It is a
  behavioural slope, not a measure of correct decisions.
- Neither is a candidate for a DUNCAN-prior experiment. The cost-aware structure (danger and cost at the decision,
  action, then teammate response) made the help measure better behaved and more portable, not more predictive.

Limits: automated validation only; one development season plus 246 later games from a different feed (more
complete, noisier); expected danger and cost are model quantities; optimal help is not estimated. The existing-
tracking comparison these baselines build on is inconclusive (OFFBALL_NEXT.md §1).

## Action definition audit (added after the results; qualifies them, changes no number above)

`help` = d(helper, driver) at t_d − at t_d + 1.0 s is a **relative closure**: a stationary defender scores help when
the driver comes at him. `help_action.py` splits it exactly into the defender's own movement and the driver's
movement (symmetric two-order average, so own + drv = help) and does the same for the distance to his man
(leave_own + leave_man = left); it also reports displacement toward the driver / driver-rim path and how much of the
defender's movement follows his man. Synthetic checks (`python help_action.py test`, all pass): stationary defender
with an approaching driver (help 12.4 ft, own 0); defender moving to a still driver (own = help); random positions
(parts add up, error < 1e-14); driver moving away (help < 0, own 0); man relocating from a still defender (left 8.9,
leave_own 0); defender trailing a cutting man (displacement is following, own ≈ 0); true help (own > 0, leave_own > 0).

Applied to the 2025-26 development rows only (`help_action_audit.py` → results/help2/action_audit.json; positions
re-extracted to rows_pos_2025_26.pkl, identical rows and help values; no 2026-27 data, no outcomes, no refit of the
frozen models):
- Row level: mean help +5.2 ft = **driver +5.9 ft** + **defender −0.7 ft** (on average helpers drift slightly
  away). Help correlates 0.76 with the driver part, 0.36 with the defender's own part. In 48% of rows with positive
  help the defender's own movement was zero or away; 12% of rows with help ≥ 3 ft had a defender who moved < 1.5 ft.
  The old `left` correlates only 0.35 with the defender's own leaving (the rest is his man moving). 66% of defender
  displacement is mainly following his man.
- Player level (context-residualized means, split-half over alternating games, 348 players): own movement 0.64
  (0.58, 0.70); driver part 0.17 (0.08, 0.27); old help 0.37; leaving his man (own part) 0.83, strongly tied to
  rebounding role (r 0.52 with dreb per 36). The published τ correlates 0.70 with the own part and 0.57 with the
  driver part; a τ re-estimated from own movement only correlates 0.70 with the published τ.

**Qualified interpretation of the results above.** τ is a *closure* tendency: about half the defender's own
movement toward the driver and the rest how often drivers come at him beyond what his starting spot predicts (which
reflects positioning, role and driver choices, not a help action). Its repeatability, cross-season stability and
mover result stand as computed but describe that blend, and its zero predictive gain applies to the blend. γ is a
slope of that blend on the danger–cost balance. The teammate-response table used the same help terciles, so "high
help" there means high closure, not necessarily a defender who moved. The earlier HELP measure in OFFBALL.md
(`collapse`) has the same definition and the same qualification.

**Does the corrected measurement warrant another experiment?** Not a new predictive test now:
- The own-movement component is the better-defined and more repeatable quantity (0.64 vs 0.37), so it should replace
  relative closure in any descriptive use, with driver approach, starting position and man movement kept as separate
  covariates rather than mixed into the action.
- But it correlates 0.70 with τ, which showed no predictive gain against this baseline, so a large gain is unlikely,
  and every predictive comparison so far (NAV, CUT, HELP, cost-aware help, existing tracking) has been null or
  inconclusive.
- There is no clean window left to test it on: 2025-26 has been used throughout, the 2026-27 pre-holdout window has
  now served as a test, and everything from 2026-11-27 is reserved. A valid test needs a pre-registered protocol
  written now and data not yet seen (e.g. a later season, or games released from reservation by their own protocol).
- Cheap, valid next steps that need no new test: switch the descriptive help outputs to the own-movement definition,
  and pre-register the corrected help (own movement and own leaving, with the danger/cost layer unchanged) so it can be
  evaluated once fresh data exist.
