# Screen navigation: is it a repeatable defender skill beyond existing stats and role/context?

Status: protocol frozen 2026-11-28 before any test-period (P3) result was computed. Development data only
(2025-26 tracking archive, regular season 2026-01-19 to 2026-04-12). Nothing here reads 2026-27 data, the live
forecasts or any prospective holdout; DUNCAN-2 is untouched.

Code: `screen_nav.py` (events, features, quality fields), `screen_nav_quality.py` (input report),
`screen_nav_review.py` (blinded review package), `screen_nav_eval.py` (the frozen comparison below).
Reused: `pnr.py` detection rules (re-expressed with time windows; reproduces pnr.py's 27,860 events exactly at
5 Hz, checked on 12 games), `matchups.py` assignments, `holes.py` 5 Hz frames with position-error estimates.

## 1. Measurement

**Opportunity.** A ball screen detected by pnr.py's rules: handler H at least 17 ft from the rim and moving
(> 4 ft/s), teammate S nearly stationary (< 6 ft/s) within 4.5 ft of H's assigned defender and within 8 ft of H.
t0 = the frame where S is closest to that defender. H must keep the ball in at least 3 of the next 8 frames.

**Defender evaluated.** DH = the defender assigned to H at t0 (matchups.py HMM; nearest defender to H in 96% of
cases). Not DS (the screener's defender), whose choice mostly reflects scheme.

**Information available at the decision moment** (t0 − 0.4 s, before contact): DH–H gap, DH goal-side depth,
DH speed, H speed, H rim distance and court side, S–H and S–DH distances, DS depth and distance to H, shot clock,
period, seconds into the half-court possession; team scheme (below); identities of H, S and DS.

**Response.** gap = DH–H distance at t0 + 0.8 s, in the same contiguous possession run with H still holding the ball
(sensitivity: 0.6 s and 1.0 s). Lower = DH stayed attached. Secondary descriptor: beaten = H closer to the rim
than DH at t0 + 0.8 s.

**Eligibility.** Regular season; not a switch decided by the screener's man (DS assigned to H in most frames
0.6–1.6 s; defined from DS only so it does not depend on DH's own response); response frame observable as above.
Event coverage labels (drop/show/blitz/soft) are NOT used as inputs: they are partly defined from DH's own position
(blitz) and are not human-validated.

**Separating difficulty and scheme from execution.**
1. Expected response E[gap | pre-screen geometry, shot clock, period, possession time, team scheme] by gradient
   boosting, cross-fit by game (5 folds) inside the training window. Team scheme = the defending team's training-window
   share of DS-defined switches and median DS depth relative to H (0.2–1.0 s), each computed leaving out the
   evaluated player's own screens.
2. Residuals regressed by ridge on crossed one-hot identities of H (attacker difficulty), S (screen quality), DS
   (partner/help) and DH. Ridge penalty picked by 5-fold game CV in the training window from {3, 10, 30, 100, 300}.
3. **NAV** = −(DH coefficient), in feet: how much closer than expected the player stays, given geometry, scheme,
   attacker, screener and partner. Players without training screens get 0.

What NAV is not: proximity is not success (some schemes ask DH to go under or to give space), staying close is
not causal credit for the possession outcome, and residual differences may still reflect role, size, team habits or
tracking artefacts. Claims 1–3 below are tested separately; none of them is a causal claim.

## 2. Input quality (results/screen_nav/quality.json; no outcomes read)

- 22,398 regular-season screens; 15,838 not DS-switches; 13,542 with an observable response (7.9% lack a response
  frame in the same run, 6.6% the handler gave up the ball by +0.8 s). Player sensitivity checks use P1+P2 only.
- Freshness: at t0 and t0 + 0.8 s, H and DH are directly observed (pe = 0.5 ft) in 99–100% of eligible screens; S
  and DS in 94–97%; maximum interpolation error 1.7 ft (gaps ≤ 1 s). Player NAV inputs (mean gap) using only fully
  observed H/DH frames correlate r 0.99 with all frames.
- Source flags (40 sampled games, 4,930 frames): source-interpolated positions 0.02% (unknown 21%); clock
  interpolated 99% (shot clock and game clock are approximate); all ten players and ball observed in 57% (ball often
  missing; the holder sequence carries through ≤ 0.6 s ball dropouts).
- Assignment: DH is the nearest defender at t0 in 96%; HMM posterior for DH is soft (median 0.60, 49% below 0.6).
  Player mean gap restricted to posterior ≥ 0.6 correlates r 0.83 with all screens.
- Possession boundaries: 9.9% of screens occur within 1 s of the half-court possession start; 0.4% lack a shot clock.
- Sampling rate: at 2.5 Hz, the rules find 17,335 screens; 76% of the 5 Hz screens are found (detection is rate
  sensitive), coverage label agrees in 91% of those, DH identical in 99.99%, gap r 0.97 (mean |Δ| 0.28 ft); player
  mean gap r 0.91 between rates.
- Timing: player mean gap at 0.6 s vs 0.8 s r 0.87; 1.0 s vs 0.8 s r 0.91.
- Human validation: none exists. The earlier coverage review (pnr review artifact) has no saved answers. A blinded
  90-clip package is ready (`review/screen_nav/`, see HANDOFF.md there). Until it is labelled, detection precision,
  screen timing, DH identity and coverage labels are machine-only.

**Consequence for the test.** Missing human labels do not invalidate the statistical comparisons, which are about
NAV as defined by these rules. They do block calling NAV "screen navigation skill" with confidence: whatever the
statistics show, the classification below is capped at *provisional* until the review shows detection precision
≥ 80% (screen = yes among detected clips) and DH identification ≥ 90%.

## 3. Frozen comparison protocol

**Periods** (regular season, by game date): P1 2026-01-19 – 02-28; P2 03-01 – 03-22; P3 (test) 03-23 – 04-12.
Playoffs and play-in excluded. P3 outcomes are read once, by `screen_nav_eval.py test`, after this file is committed.

**Primary target.** Points scored on the possession containing the screen (actual result, from the archive's
possession scoring as joined in pnr.py), per eligible screen with a non-missing value.

**Models** (both ridge on standardized features; scaler and penalty fit on training rows only; penalty by 5-fold
game CV from {1, 10, 100, 1000}):
- **A (baseline):** pre-screen geometry (all items in §1 information list), shot clock bucket, period; team scheme
  (two features above); opportunity: log(1 + DH training screens), DH training screens per game; existing
  statistics as of the training cutoff: DH DARKO d_dpm, o_dpm (last value dated before the cutoff), DH season-to-date
  per-36 stl, blk, pf, dreb and minutes per game (game logs before the cutoff); role: DH's share of eligible
  training screens where he was DS rather than DH (big vs guard); handler: DARKO o_dpm, per-36 pts, ast, fg3a,
  training screens as H; defending team DARKO minutes-weighted d_dpm is not used (not needed for a per-defender test).
- **B:** A plus NAV (from the training window). Identical rows, features and fitting.

**Fitting.** Outcome models fit on P2 rows with all player features (NAV, scheme, box, DARKO, opportunity) computed
from P1 only (DARKO as of 2026-02-28). Test on P3 rows with features recomputed by the same code from P1+P2
(DARKO as of 2026-03-22). Players unseen in the feature window get NAV 0 and feature means from training.

**Primary metric.** ΔMSE = MSE(B) − MSE(A) on P3. Uncertainty: paired bootstrap over P3 games (2,000 draws,
seed 0), 95% percentile CI. **Minimum practically useful improvement:** ΔMSE ≤ −0.1% of MSE(A) with the upper CI
bound < 0. Anything else = no demonstrated predictive value.

**Secondary (reported, not decisive):** same comparison with the possession's calibrated EPV change over 2 s
(pnr.py epv2 − epv0, model-derived) and with the screen's own gap (does past NAV predict future gap beyond A?).

**Claim 2, repeatability after opportunity and context** (development window P1+P2 only):
- split-half: each player's P1+P2 games alternated into two halves; NAV pipeline run separately on each half
  (expected-response model cross-fit on all P1+P2 screens, identity ridge per half); Pearson r over players with
  ≥ 20 eligible screens as DH in each half; 95% CI by bootstrap over players (2,000, seed 0); Spearman–Brown reported.
- comparators: raw mean gap (no context), placebo NAV (DH labels permuted among the defending team's five
  defenders within each game; 20 permutations, mean r), team-centred NAV (minus the player's team mean).
- chronological: NAV from P1+P2 vs NAV from P3 (after the test is run), players ≥ 20 in each.

**Claim 3, transfer** (P1+P2): NAV computed separately against two fixed opponent-team groups (teams split by a
seed-0 random permutation) and separately with the player's most frequent DS partner vs all other partners; r over
players with ≥ 15 screens in each part, bootstrap CI. Across teams: players with ≥ 20 screens as DH on each of two
teams in 2025-26 (traded); report n and r if n ≥ 10, else "insufficient".

**Classification** (fixed now):
- *Descriptive only* unless all of: split-half NAV r lower CI bound > 0.2; NAV r exceeds the placebo mean by more
  than 0.2; P1+P2 → P3 NAV r > 0 with CI lower bound > 0; opponent-group transfer r CI lower bound > 0.
- *Provisional skill candidate* if those hold (also the cap while human labels are missing).
- *Candidate for a separate DUNCAN-prior experiment* only if, in addition, the primary prediction criterion is met
  and the review gate passes. Even then DUNCAN is not changed here; that would be its own pre-registered experiment.
No other features, targets, windows or model classes will be tried for this question.

## 4. Results (dev: `eval_dev.json`; test, run once: `eval_test.json`)

Implementation note: the first dev run stopped with an error before producing any result because the defending
and attacking team fields were empty (player_games.pkl has no `team` map; pnr.py has the same gap). Teams are now
taken from the stint lineups (30 teams, none missing). No other change to the frozen protocol.

Samples: 4,892 / 4,101 / 4,549 eligible screens in P1 / P2 / P3; 53 players with ≥ 20 screens as DH in each
development half.

**Claim 1, prediction beyond the baseline: not supported.**
| P3 target | MSE A | MSE B | Δ (B − A) | 95% CI (game bootstrap) |
|---|---|---|---|---|
| possession points (primary) | 1.43442 | 1.43440 | −0.00001 (−0.001%) | −0.00055 to +0.00050 |
| EPV change over 2 s (secondary) | 0.005431 | 0.005425 | −0.10% | −0.58% to +0.36% |
| future gap at +0.8 s (secondary) | 5.662 | 5.655 | −0.12% | −0.64% to +0.36% |
The minimum useful improvement (−0.1% with the CI below 0) is not met. Neither model beats a constant for points
(constant MSE 1.4336): a screen's possession outcome is almost all noise at this sample. NAV does not even
significantly improve prediction of the defender's own future gap beyond the baseline.

**Claim 2, repeatable after opportunity and context: weak, not established.**
- Split-half (P1+P2, 53 players): NAV r 0.16 (CI −0.06 to 0.37); placebo (random on-court defender) mean r −0.04
  (range −0.26 to 0.16); team-centred NAV r 0.19 (CI −0.01 to 0.39).
- Raw mean gap (no context) r 0.51 (CI 0.29 to 0.69): most of the raw stability is the situations a player is put
  in (handlers, screeners, geometry, scheme), not the residual.
- Chronological (P1+P2 → P3, 71 players with ≥ 20 in each): NAV r 0.37 (CI 0.07 to 0.60). Larger samples per side
  show some persistence, but this is one comparison and the split-half test did not reach the threshold.

**Claim 3, transfer: not supported / insufficient.**
- Across opponent-team groups: r −0.09 (CI −0.28 to 0.08, 81 players).
- Main screener-defender partner vs others: r 0.10 (CI −0.13 to 0.32, 72 players).
- Across teams: no player had ≥ 20 screens as DH on two teams in the development window (insufficient).

## 5. Conclusion

**Classification: descriptive only.** Fails three of the four pre-set gates (split-half lower bound −0.06 vs > 0.2
required; NAV exceeds placebo by 0.19, not > 0.2; opponent transfer CI includes 0); only the chronological check
passes. Not a skill candidate and not a candidate for a DUNCAN-prior experiment. Independently of the statistics, the
construct is not human-validated (blinded package ready, no labels).

Supported: raw separation after a ball screen is a stable *descriptor*, and it is largely explained by context
(who the defender guards, who screens, geometry, team scheme). Measurement inputs are fresh (H and DH observed in
99–100% of eligible screens) and the response is robust to timing and sampling rate given a detected screen.
Unsupported: that the context-adjusted residual is repeatable individual skill, that it transfers across
opponents or partners, or that it improves prediction of possession outcomes. No causal claim was tested.
What would change this: roughly twice the per-player sample (the chronological r 0.37 with full windows hints at a
small signal that the half-season splits cannot resolve), human validation of detection, and the 2026-27
pre-holdout data processed through the same frozen pipeline as a second, independent dev season.
