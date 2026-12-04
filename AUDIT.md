# Evidence audit: DUNCAN, BORIS, BOWEN, IGGY (2026-11-27)

## Follow-up corrections (2026-11-27)

The original audit did not establish that all remaining code was correct. Follow-up inspection found:

- IGGY's role normalization used validation/test feature distributions. It now fits only on training-period
  vectors; a future-data perturbation regression test protects the boundary. Development data is capped before
  2026-11-27. The affected benchmark was rerun on the PC; originals were preserved in `review/fixes-20261127/`.
- IGGY's absence set comes from actual participation. All reported results are **conditional on observed rotation
  absences**, not end-to-end pregame forecasts. This limitation is not repaired by merely relabelling: an actual
  pregame availability evaluation still requires archived inputs.
- The published team-forecast gain was for selected B3, although B2 was the working baseline. Both are now scored
  separately: B2 0.57086 vs B0 0.57718 (difference CI −0.01097..−0.00174); B3 0.57074, with no clear gain over B2.
  See IGGY_MINUTES.md and the saved per-arm results. These historical results remain development evidence.
- court-live's scorer trusted a timestamp in the forecast JSON. It now requires independent GitHub receipt evidence
  for exact committed bytes. Missing or post-tip receipts are excluded. Historical publication cannot be backfilled.

Existing uses of "tie" below mean an inconclusive difference, not a statistical equivalence result. BOWEN remains a
positioning-deviation descriptor pending blinded human review. Corrected code and saved artifacts are not proof that
the whole pipeline, all modelling assumptions, or the project's causal claims are validated.

Every headline claim traced to code, data, split and saved result. **Type**: D = descriptive (reliability, how
players play), P = predictive (out-of-sample improvement), C = causal / counterfactual. **Status**: supported,
provisional (plausible, but a named issue could change it), unsupported (evidence does not show the claim as stated),
not reproducible (no saved result and could not be regenerated as reported).

"Given-lineup" = the test sums predictions over the game's *realized* stints (who played, for how long). It compares
ratings fairly, but it is **not** a pregame forecast. Only the live test (court-live, from 2026-11-27) is pregame.

## Ledger

| # | Claim (as stated on the site, pages or in chat) | Type | Code · data · split · result | Issues found | Status |
|---|---|---|---|---|---|
| D1 | DUNCAN-2 **ties** DARKO on win log loss, 0.6178 vs 0.6143, 6,057 games | P | `ms_duncan2.py` (λ 3000, k 1) over `msb_*.npz` blocks 2020-21..2025-26; 30-day rolling blocks, calibration on the 30 days before each block · `results/latent/duncan2_3000_1.0.npz` (PC) | **Given-lineup**, not pregame (`ms_bench.py` docstring: "both sides use the game's realised stints"). λ chosen from a grid **on the same 44 blocks** it is reported on (I1, I4). Paired game bootstrap ignores block-level correlation and the selection (I5). | provisional; relabel "given lineups" |
| D2 | DUNCAN beats DARKO on game margin r, 0.438 vs 0.417, CI +0.01..+0.03 | P | `ms_duncan2.py` (printed only) | Same as D1. CI printed, not saved (recomputable from the npz + msb files). | provisional |
| D3 | DUNCAN beats DARKO on held-out stint R², 0.00640 vs 0.00599, CI +0.00015..+0.00071 | P (given lineup) | `ms_duncan2.py`; linear map fit on validation stints | Stint prediction is given-lineup by definition (fine). λ grid selected on these blocks (I4); game bootstrap (I5). | provisional |
| D4 | (CORRECTED: supported, see Corrected runs) Movers: DUNCAN 0.0034 vs DARKO 0.0027 stint R²; DUNCAN-2's flat 0.5 mover pull helps | P | `ms_shrink_d2.py`; tuned 2021-23 deadlines, held 2024-26 deadlines + 2025/26 offseasons · `ms_shrink_d2.json` | **Movers chosen with future playing time**: `ms_shrink_d2.py:54` requires ≥ MIN_POST possessions *after* the cutoff, and the pull is applied only to those players (I2). Movers-only CI never computed; the CI shown on the site is for all stints. The deployed pull (`live_forecast.py:104-117`) uses DARKO's current team, which is pregame-valid. | provisional |
| D5 | (CORRECTED: supported on 2 events, see Corrected runs) duncan-3 candidate: tracking-informed mover pull beats DUNCAN-2 on mover stints (CI +0.000025..+0.000146), monotone, placebo worse | P | `ms_movers_trk.py`; 2026 deadline + 2026 offseason, 151 movers · `ms_movers_trk.json` | Movers chosen with future playing time and future team (`ms_movers_trk.py:102`, I2). Scheme distances come from BOWEN predictions by a network **cross-fitted on game folds that include post-cutoff games** (`world_model.py:172-176`, I3). BORIS GMM fitted on both seasons (`archetype_mix.py:48`, I3). z-scores taken within the event's future-defined movers. Two events: the game-resampled CI ignores event-level variance (I5). Pre-registered prospective test (2027 deadline) still stands. | provisional |
| D6 | Box-score fix: live ratings r 0.993 vs stale-box fit; rookies move up to 1.4/100 | D | one-off script (session), `fetch_gamelogs.py` | Not saved. Descriptive only. | supported (not saved) |
| D7 | DUNCAN score: replacement −1.68/100, 36.0 points per win | D | `duncan_score.py`; `results/duncan/score_{date}.json` | Points per win: OLS of win% on margin per game over 210 team-seasons, no CI. Replacement = pool outside the top 390 by 2-season possessions (a definition, not an estimate). | supported (as definitions) |
| D8 | WAR projections (Jokić ~15, Wemby ~15; league total 637) | P | `duncan_score.py:97-109` (ROS = last-10 mpg × games left × own poss/min) | Never validated. No availability model and no rating uncertainty. League total 637 vs ~570 implied by replacement level shows over-projection. | unsupported (unvalidated output) |
| D9 | Tracking era: DUNCAN-2 log loss 0.5527 vs DARKO 0.5667 | P | `trk_bench.py` `game_ll` (lines 277-284) | Given-lineup (realized test stints). Six hand-picked development blocks. CI touches 0. | unsupported as a forecast claim |
| D10 | DARKO's history is not hindsight-recomputed | D | `darko_hindsight.py` (prints only; **reran today**: 15,073 player-dates identical) | Shows only that DARKO did not change its history between 2026-11-23 and 2026-11-27. It does **not** show the historical values were published at the time (I6). | unsupported as stated; supported: "stable over 4 days" |
| D11 | Every-angle tracking test: no rating-input edge; box blocks + defensive rebounds weighting ≈ tracking paint weighting | P | `trk_bench.py` rounds 1-3 (`results/trk/bench_round{1,2}.json`, `bench.json`); 6 dev blocks | Development set with about 20 arms and the grid extended after seeing results (expected for dev, so nothing is promoted). Given-lineup. Shot xFG `xb` in-sample before 2026-04-01 (`shot_model.py:14`). BOWEN / BORIS features in the C, D, H arms carry I3. | provisional ("no detectable edge at ~900 games") |
| D12 | Interior-weighted defense (box): fails the pre-declared rule on 7 seasons; log loss better (CI −0.0012..−0.00007) | P | `ms_defw.py` (pre-declared g 0.6) · `ms_defw.json` | Clean design (blocks unused in discovery). Given-lineup. The log-loss gain was not the pre-declared criterion. | supported (fails rule; "lead") |
| D13 | Free team-season effects make predictions worse | P | `ms_fix.py` · `ms_fix.json` | I quoted the **tuning-set** numbers (0.00262 vs 0.00292). Held-out numbers point the same way (0.00107 vs 0.00132 at k 1) but no CI is saved. | provisional |
| S1 | IGGY skill-pair synergy is real but small: +0.015% stint SSE (CI +0.009..+0.021); movers +0.025% (+0.014..+0.036) | P (given lineup) | `pop_synergy.py`, all blocks (37 used), λ_s chosen on 2020-22, test 2022-23..2026-27, 4,177 games · `results/pop/synergy.json` (+ `synergy_every3.json`) | The λ_s grid was **extended to heavier values after the first pass showed test-period results** (I4, mild): the chosen 1e6 was not in the original grid. The 3e5 arm (in the original grid) also clears zero (+0.019, CI +0.010..+0.028), so the claim survives. The movers stratum is defined from test-window rows (evaluation only). Game bootstrap (I5). | supported (small, given-lineup) |
| S2 | Synergy ≈ a third of DUNCAN's edge over DARKO | P | arithmetic across `synergy.json` and D3 | Different harnesses (raw vs linear-mapped predictions, different blocks). | unsupported (apples to oranges) |
| S3 | Pair (teammate-pair) effects don't replicate | D | `pair_validate.py` (prints only; **reran today**: r 0.007, n 282 at 300+ poss; r −0.15, n 19 at 800+) | Earlier quoted r −0.06 does not reproduce exactly (data grew). r 0.007 at n 282 has a 95% CI of about ±0.12, so small real effects are not ruled out. | supported (qualitatively); −0.06 not reproducible |
| S4 | IGGY: relative WAR, rotation model, staggering, coach fingerprints | C | design only (site, chat) | Not built. Any "fit residual" is a counterfactual quantity with no validation yet. | unsupported (not built) |
| S5 | "Who is on the floor matters more than how skills combine" | D/P | interpretation of S1 vs player terms | No variance decomposition was run. | unsupported (interpretive) |
| B1 | BORIS mixes are reliable: split-half r 0.74-0.97 (offense), 0.81-0.96 (defense) | D | `boris_validate.py` · `results/archetypes/validate.json` (Mac) | GMM fit on pooled possessions from both seasons (fine for description). | supported |
| B2 | BORIS teammate shifts mostly don't replicate; lead-handler (r 0.29) and spacer (0.17) partly do across seasons | D | `boris_validate.py` · `validate.json` (n 619 across seasons) | No CIs. With n 619, r 0.17 is about 4 SE from zero, but 11 archetype tests were run. | provisional |
| W1 | BOWEN: knowing the scheme cuts positioning error, 5.81 → 5.59 ft | P (in-possession) | `world_model.py`, 2-fold cross-fit by game · `pred.npz` | The scheme encoder is a **bidirectional GRU over the whole possession** (`world_model.py:54,72-78`): the "expected spot" at frame t sees later frames, including teammates' reactions to defender k's own mistakes. Part of the gain may be hindsight. | provisional |
| W2 | BOWEN "execution" is a stable player trait: split-half r 0.83 / 0.72, cross-season 0.75 | D | `bowen_eval.py` · `bowen_eval.json` | Stable, but the model has no defender identity, so the residual mixes role, habit, assignment and quality. "Execution quality" is unvalidated; the label should be **positioning deviation**. | supported as "stable deviation"; unsupported as "quality" |
| W3 | Movers: execution follows the player (r 0.67); scheme follows the new team (r 0.90) | C-ish | `bowen_eval.py:88-91` | The scheme r is **largely mechanical**: the team mean includes the player himself, and the scheme spot is conditioned on a team-season embedding, so the shift is a function of the team by construction. The execution r of 0.67 is fine as description. | W3a (execution): supported (D); W3b (scheme): unsupported |
| W4 | BOWEN as a defensive prior adds nothing; value coefficients ≈ 0 | P | `ms_bowen_prior.py` · `ms_bowen_prior.json`; `bowen_value.py` · `bowen_value.json` (Mac only) | Negative results; I3 applies but would bias toward finding a gain. | supported (negative) |
| L1 | (CORRECTED: supported, calibration fine) The live test is a true pregame head-to-head | P (prospective) | `live_forecast.py` (DARKO x_minutes + tm_id + injury report at forecast time), `score.py` (pre-tip check) | Inputs are pregame. But the **frozen calibration** was fit with `ms_fit.Pregame`, which keeps only players who played (`ms_fit.py:84`: `gl['min'] > 0`; used in `calibrate_live.py:51,65`), so its slopes were learned from realized-roster margins and are likely overconfident for real pregame inputs (I1). It applies to both models, but not necessarily equally. | provisional (calibration) |
| L2 | Cloud backup forecast reproduces the PC forecast | P (engineering) | `backup_forecast.py`, test run 45959501006, 9/9 games identical, same ratings hash | none | supported |

## Material issues (code-level)

- **I1. Realized rosters inside "pregame" quantities.** `ms_fit.py:84` (`gl[gl['min'] > 0]`) drops players who sat, so `Pregame.teams` covers only players who actually played. Used by `calibrate_live.py:51,65` to fit the frozen live calibration, and by the older "pregame" benchmark. Separately, every block test (`ms_bench`, `ms_duncan2`, `ms_defw`, `trk_bench`) is given-lineup by design and should be labelled that way.
- **I2. Movers selected with future playing time.** `ms_shrink_d2.py:54`, `ms_movers.py:72`, `ms_movers_trk.py:102`, `trk_bench.py:206-209` define movers by possessions played for a new team *after* the cutoff, then apply the pull only to them. Pregame, a mover is known from transactions (or DARKO's `tm_id` on the cutoff date), and some movers never play.
- **I3. Post-cutoff information in learned tracking representations.** BOWEN is cross-fitted by random game folds across both seasons (`world_model.py:172-176`), so predictions for pre-deadline games come from a network trained partly on post-deadline games. The BORIS GMM is fitted on pooled possessions from both seasons (`archetype_mix.py:48`). Tracking xFG is in-sample before 2026-04-01 (`shot_model.py:14`). This affects D5, D11 and the trk_bench C/D/H arms.
- **I4. Repeated tuning on evaluation data.** The 6,057-game blocks have been reused for many design choices (luck strength, priors, λ grid, shrinkage), so D1-D3 are selection-affected; the live test is the clean verdict. pop_synergy's λ_s grid was extended after a first look at test-period results (mild; S1 survives on the original grid).
- **I5. Uncertainty narrower than the claims.** Game-level bootstraps ignore block/time correlation and prior selection. ms_movers_trk has two events but resamples games. trk_bench reports about 20 unadjusted CIs.
- **I6. DARKO point-in-time status unverified.** Stability over 4 days does not show DARKO's history equals what was published on each historical date.

## Prioritized corrective plan (smallest experiments)

1. **Chronological movers (I2, I3; affects D4, D5).** Define movers from team at cutoff: the last game for team A before the cutoff and the first game for team B on or after it, from the box-score team per game, regardless of later minutes (transaction-time proxy). Report the "≥ MIN_POST later possessions" filter as a separate, labelled eligibility stratum. Rerun `ms_shrink_d2.py` and `ms_movers_trk.py` with BOWEN team schemes taken only from a network trained on games before each cutoff (two retrains: < 2026-02-05, < 2026-10-20, ~1 h GPU each), and BORIS GMMs refit on pre-cutoff possessions.
2. **Calibration without realized rosters (I1; affects L1).** Refit both calibrations with `Pregame` keeping every player with prior minutes on the roster at game time (drop the `min > 0` filter; weight by previous-10 minutes), compare slopes and reliability on 2025-26. Report only; the frozen live calibration stays (amendment only if pre-declared).
3. **Relabel given-lineup results (I1).** D1-D3, D9, D11, D12, S1: label "given realized lineups". No rerun needed.
4. **Block bootstrap (I5).** Recompute D1-D3 and S1 CIs resampling 30-day blocks instead of games (read-only on saved npz/json).
5. **BOWEN causal encoder (I3, W1).** Ablation: scheme encoder restricted to frames ≤ t (forward GRU, masked). Compare error 5.59 ft and execution reliability.
6. **BOWEN scheme-follows-team, leave-self-out (W3).** Recompute the team mean excluding the player; report the new r. Cheap, read-only.
7. **DARKO point-in-time spot check (I6).** Compare a handful of dates against archived snapshots (e.g. web archive copies of darko.app) if any exist. If none exist, mark D1-D4 "DARKO PIT unverified".
8. **Save what was only printed:** pair_validate, darko_hindsight, ms_duncan2 CIs → json.

## Corrected runs (2026-11-27, provenance saved in each output)

All conditional evaluations are labelled **given realized lineups**. Only `corrected_calibration.py`'s "pregame" arm
and the live test are pregame.

| Run | Fixes | Result | Original | What survives |
|---|---|---|---|---|
| `corrected_movers.py` → `results/corrected/movers.json` (rev be1fb58) | I2: transaction-time movers from nba.com player movement (`fetch_transactions.py`); future-playing-time set kept only as the "eligible" / "orig" strata; point-in-time λ added | Held events (2024-26 deadlines, 2025/26 offseasons), tx-mover stints: flat 0.5 pull 0.003258 vs no pull 0.003085 (gain CI +0.000026..+0.000316). Original future-defined pull on the same stints: 0.003268. vs DARKO (0.002428): CI spans 0 at λ 3000. With point-in-time λ: 0.003557, beats DARKO (CI +0.000273..+0.002042); all stints too (+0.000259..+0.001642) | 0.0034 vs 0.0027 (orig stratum: reproduced, 0.003395 vs 0.002668) | **D4 supported**: the 0.5 pull helps for transaction-time movers; future info inflated it only slightly. New: chronologically chosen λ beats DARKO on held-out stints (given lineups). The deployed λ 3000 is unchanged (chosen for game log loss). |
| `corrected_calibration.py` → `results/corrected/calibration.json` | I1: availability-blind pregame minutes (players for that team in the prior 30 days, previous-10 minutes) vs realised roster; calibration fit 2024-25, tested 2025-26 | Slopes 0.142 (pregame) vs 0.139 (realised) for ours; frozen 0.146. Frozen calibration on pregame margins: log loss 0.6062 (vs refit 0.6073), reliability bins within ±0.04. Pregame ours − DARKO: −0.0043 (CI −0.011..+0.002); realised: −0.0073 (−0.016..+0.001) | calibration fit on realised margins | **L1 supported**: the realised-roster issue barely moved the calibration; the live probabilities are well calibrated on true-pregame inputs. Realised rosters flatter both models by ~0.016 log loss. |
| `block_bootstrap.py` → `results/corrected/block_bootstrap.json` | I5: resample 30-day blocks | D1 log loss diff +0.0035: block CI −0.0014..+0.0081 (game CI −0.0012..+0.0083). D2 margin r diff +0.020: block CI +0.009..+0.031. S1 synergy: total gain positive in 19/26 test blocks, block CI +0.30..+0.69 (×1e-6, λ_s 1e6); 3e5 arm +0.26..+0.97 | game-level CIs | **D1 tie, D2 and S1 survive** block resampling (all given-lineup). |
| `pair_validate.py` rerun | save | r 0.007 (n 282), −0.15 (n 19) | r −0.06 | S3 qualitatively supported; exact number not reproducible |
| `darko_hindsight.py` rerun | — | 15,073 player-dates identical to 2026-11-23 copy | — | D10: only "stable over 4 days" supported (I6 open) |
| `corrected_movers_trk.py` → `results/corrected/movers_trk.json` (with `chrono_reps.py`, `world_model.py` WM_CUT=2026-02-05 / 2026-10-20) | I2 + I3 for D5: transaction-time movers; BOWEN networks trained and cross-fitted only on possessions before each cutoff (114 / 654 games; out-of-fold error 5.42–5.54 ft scheme vs 5.65–5.76 baseline); BORIS mixture refit on pre-cutoff possessions; descriptors from pre-cutoff box scores | tx-mover stints, λ 3000: tracking pull 0.003432 vs flat 0.003306 (gain CI +0.000062..+0.000188); placebo worse (−0.000205..−0.000076); same with point-in-time λ (+0.000098..+0.000251) and on the eligible stratum. DARKO 0.004311 (CI vs flat spans 0) | 0.003430 vs 0.003343 (CI +0.000025..+0.000146) | **D5 survives the full correction (slightly stronger).** Still two events; the prospective 2027-deadline test stands. |

**Claims updated.** Site (lblommesteyn.github.io/duncan): backtests labelled "given realized lineups", block-bootstrap
intervals, movers row recomputed with transaction-time movers, BOWEN relabelled "positioning deviation", the
scheme-follows-team claim marked as largely built in, the synergy-vs-DARKO comparison removed, duncan-3 paragraph
updated with the corrected rerun. court-live HOLDOUT.md: dated amendments.

**Data blockers.** BOWEN for the 2026 deadline cutoff can only learn from 114 tracked games (tracking starts 2026-01-19), so that event's scheme values are weak by construction. Historical injury reports and DARKO's own historical projected minutes are not archived here, so a pregame backtest with real availability information is **untestable** (the availability-blind arm is the closest valid substitute). DARKO's point-in-time status (I6) needs archived snapshots we do not have.

## Pregame availability benchmark (2026-12-04, AVAIL_BENCH.md)

The "data blocker" above is partly lifted: official injury reports for 2022-23 to 2026-11-26 are now archived
(`fetch_injury_history.py`, `results/injury_hist/verified.json`, as-of time validated, ≥ 45 min before the first tip).
DARKO's historical projected minutes are still not archived, so the live rule is only proxied (P0).

| Run | Result | What it shows |
|---|---|---|
| `avail_bench.py` → `results/avail/avail_bench.json` (pre-registered protocol, reproduction gate passed exactly) | 1,127 test games: B2 − P0 log loss +0.00122 [−0.00296, +0.00534]; P0 − P_none −0.00849 [−0.01538, −0.00120]; L1 − P0 +0.00116 [−0.00036, +0.00273]; L2 − B2 +0.00006 [−0.00356, +0.00365] | **IGGY B2's conditional gain is not supported pregame**: with the absent set from the report it does not beat the fixed-share proxy. The report itself helps (P0 vs P_none). Retrospective development evidence; the prospective check is the `iggy-b2-shadow-1` series. |
