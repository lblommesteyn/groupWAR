# IGGY pick: who becomes the main backup? (protocol, recorded 2026-11-30 before any result)

Development benchmark only. DUNCAN-2, live forecasts, the IGGY shadow and every reserved holdout (games from
2026-11-27) are untouched. Code: `iggy_pick.py` (PC). Inputs: v1's `results/iggy_v1/rows.parquet`, `pairs.pkl`
and v2's `results/iggy_v2/preds_q1.parquet` (unchanged). Output `results/iggy_pick/`.

## Why

IGGY v2 (IGGY_V2.md) found that when one rotation player is out the coach gives ~40% of the freed minutes to one
teammate, every point model gives him ~14%, and nearly all the error is on that one player (MAE ~9.6 min vs ~3.7
for everyone else). Post-hoc reading: models trained for each player's median minutes spread the gain when it is
unclear *which* backup gets it. This asks the question directly: **can we predict which teammate gets the big
jump, as a probability over candidates, better than the point model's implied pick?** If yes, the minutes model
can use the probability; if no, "the main backup is not predictable from these inputs" is itself the paper's
finding.

## Units and label

One-absence team-games, regular season, using v2's concentration definition: exactly one absent rotation player,
freed gain (sum of positive y − base over available candidates) ≥ 5 min, ≥ 5 available candidates.
Label: the available candidate with the largest y − base (the "top gainer"). Split as v1/v2: train seasons ≤ 2024,
validate 2025 (early stopping / model choice), test 2026 + 2027 (to 2026-11-26).

## Arms

| Arm | Kind | Pick / probability |
|---|---|---|
| U | baseline | uniform over candidates |
| Hsub | heuristic | candidate with the highest substitute score `sub_ij` to the absent player (rarely shares the floor with him); ties / no data → highest base minutes among non-starters |
| Hresp | heuristic | candidate with the largest past response to this player's absences (v0 definition); no history → Hsub |
| Z2 | point model (v2) | argmax of Z2's predicted gain (pred − base); probabilities not defined (top-1 only) |
| CL | learned | conditional logit (softmax over candidates, linear score) on v1 P1 node features + pair features to the absent player (sub, has, sim, resp/10, hasr) |
| G | learned | gradient-boosted binary classifier (is top gainer) on the same features, normalised within team-game |
| T | learned | pairwise set network (v2 Z2 architecture, absent teammates visible) with one logit per candidate, softmax over available candidates, cross-entropy loss |

Learned arms: fixed seed 0; CL and T early-stopped on validation log loss; G uses v1's HGB hyperparameters.

## Comparisons (fixed now)

**Primary (decisive), test seasons:** top-1 accuracy (share of team-games where the arm's top pick is the actual
top gainer), each learned arm minus Z2, paired team-game bootstrap (2,000, seed 0). Three comparisons →
Bonferroni 98.33% intervals. **"The backup is predictable beyond the point model"** if at least one learned arm's
interval lower bound > 0.

**Secondary (reported, not decisive):**
- Top-1 of every arm; top-3 accuracy; log loss (U, CL, G, T); mean probability on the actual top gainer.
- Hybrid minutes: for the learned arm with the best *validation* log loss, keep Z2's total predicted gain
  Ĝ = Σ max(Z2 − base, 0) and reallocate it: pred_i = base_i + Ĝ · p_i (then v1's projection). Report
  concentration, MAE on stratum (a), top-gainer vs everyone-else MAE, against Z2. An expected-value allocation
  still spreads minutes when p is diffuse, so this is a check, not the fix.
- How often the top gainer is a starter vs bench; Hsub/Hresp coverage.

## Limitations

- Test seasons 2026/2027 were already used in v0–v2 (re-used test data). Exploratory.
- Conditional on realised participation, as v1/v2.
- The label is noisy: in a game with a blowout or foul trouble, the "top gainer" can be incidental. Top-1 accuracy
  has a ceiling well below 100%.

## Results (`iggy_pick.py run` on the PC, 2026-11-30; results/iggy_pick/eval.json; run once)

Games: train 3,408, validate 683, test 765 (same 765 as v2's concentration metric). T: best validation epoch 15.

| Test (765 games) | U | Hsub | Hresp | Z2 | CL | G | T |
|---|---|---|---|---|---|---|---|
| Top-1 (picks the actual top gainer) | 5.9% | 9.9% | 10.2% | 19.4% | 17.0% | 19.6% | **23.8%** |
| Top-3 | 17.6% | 27.6% | 29.9% | 38.2% | 36.2% | 41.7% | **47.5%** |
| Log loss | 2.690 | | | | 2.511 | 2.421 | **2.375** |
| Mean probability on the top gainer | 6.8% | | | | 10.9% | 11.1% | **14.1%** |

**Primary (98.33% Bonferroni intervals), top-1 minus Z2:** CL −2.4 pt (−5.8, +1.3); G +0.3 pt (−3.3, +4.3);
**T +4.4 pt (+0.9, +8.0)**. Pre-registered decision: **the backup is predictable beyond the point model** (T passes).

Secondary: the top gainer is a starter in 34% of games. Hsub/Hresp coverage 88% / 79%. The hand-built "like-for-like
backup" pick (Hsub) is right only 10% of the time, vs 6% by chance. **Hybrid minutes (T's probabilities × Z2's
predicted total gain) is worse on every measure:** concentration 9.7% vs Z2 14.5%; MAE (a) 5.71 vs 4.07
(+1.64, CI +1.52..+1.77); top gainer / everyone else 10.7 / 5.3 vs 9.5 / 3.7. As expected in the protocol, an
expected-value allocation of a diffuse probability spreads minutes even more, and starting from base instead of Z2
loses Z2's other adjustments.

**Reading.**
- A model trained to pick the backup does pick it better than the minutes model (24% vs 19% top-1), but the absolute
  level is low: the best model names the right player about 1 time in 4, puts 14% probability on him on average, and
  has him in its top 3 less than half the time.
- So the ~40% vs ~14% gap is mostly **irreducible from these inputs**, not a modelling failure: who gets the big jump
  on a given night is largely not knowable from rotations, shared minutes and past responses. The obvious
  like-for-like backup (least floor time with the absent player) is barely better than chance.
- Implication for IGGY: point forecasts *should* spread minutes. The useful output is the per-player probability of
  being the main beneficiary (T), reported alongside the minutes forecast, not folded into it.
- Exploratory development data (test seasons re-used from v0–v2); holdout, live forecasts and the IGGY shadow untouched.

## Follow-ups (recorded 2026-11-30, after the results above, before computing either)

**F1. Reshuffle or like-for-like?** Descriptive, `iggy_reshuffle.py`, all seasons in rows.parquet (2020 to
2026-11-26; regular season). Same one-absence games as above. Reported:
- distribution of the top gainer's share of freed minutes; top-2 share; number of available players gaining ≥ 3 min;
- **placebo noise floor:** regular-season team-games with no absent rotation player (n_abs = 0, ≥ 5 candidates):
  the largest positive gain (y − base) and its share of total positive gain. If the absence-game top gain is not
  clearly above this, "the top gainer" is mostly game-to-game noise;
- where freed minutes go: share of total positive gain to starters (start rate ≥ 0.5) vs bench, split by whether
  the absent player was a starter; the top gainer's role (starter / bench) and whether he is Hsub's pick;
- per season, to show it is stable.
No decision rule (descriptive); the questions and the placebo are fixed here.

**F2. Calibration of T.** From `results/iggy_pick/probs.parquet`, validation (2025) and test (2026+2027)
separately: reliability table in bins of p_T (0–5, 5–10, 10–20, 20–30, 30–50, 50–100%): mean p vs observed rate,
counts; expected calibration error (count-weighted |mean p − rate|); mean of each game's max p vs top-1 accuracy.
"Calibrated enough to report" if test ECE ≤ 0.02 and no bin with ≥ 100 rows is off by more than 5 points.

### F1/F2 results (`iggy_reshuffle.py` on the PC, 2026-11-30; results/iggy_pick/reshuffle.json; run once)

**F1.** 4,856 one-absence games (2020–2027), 3,129 no-absence placebo games.

| | One player out | Nobody out (placebo) |
|---|---|---|
| Total positive gain vs base (min, mean) | 24.2 | 16.7 |
| Top gainer's gain (min, mean / median) | 9.7 / 8.7 | 7.2 / 6.4 |
| Top gainer's share of positive gain | 41.5% | 46.3% |
| Top-2 share | 66% | 72% |
| Players gaining ≥ 3 min | 3.1 | 2.2 |
| Share of positive gain to starters | 41% | 46% |
| Top gainer is a starter | 32% | 41% |

By absent player's role: starter out (2,699 games; absent base 30 min): top gainer is a starter 24%, starters get 34%
of the gain, top gain 10.4 min; bench player out (2,157; base 19 min): 43%, 50%, 8.8 min. Stable by season (top
share 41–43% every full season; placebo top gain 6.7–7.5 min). The top gainer is Hsub's pick in 10% of test games.

**Reading.** Even when nobody is out, one player beats his usual minutes by ~7 minutes and takes ~46% of all the
upward deviation (foul trouble, blowouts, matchups, hot hand). An absence adds only ~7.5 minutes of positive gain
in total and ~2.5 minutes to the top gainer on top of that ordinary night-to-night noise. So **most of the "40%
to one player" pattern is not a coaching decision about the absence; it is the normal shape of game-to-game minutes
variation**, which no pregame model can or should match. When a starter is out the extra minutes lean to the bench
(starters' share falls from 46% to 34%), so coaches do replace by role, but not with a predictable individual.
This reframes v2's "backup problem": the 40% vs 14% gap is mostly irreducible noise, consistent with the pick
model's 24% top-1.

**F2.** T is calibrated: test ECE 0.0075 (validation 0.0043); bins 0–5% 2.1 vs 2.8% observed, 5–10% 7.2 vs 7.4%,
10–20% 13.6 vs 12.0%, 20–30% 23.7 vs 23.1%, 30–50% 36.7 vs 32.0% (n 100); 50%+ 81 vs 73% (n 33, slightly
overconfident). Mean top probability 25.2% vs top-1 accuracy 23.8%. Pre-registered rule: **calibrated enough to
report** (ECE ≤ 0.02, worst bin with ≥ 100 rows off by 4.7 pts). The probabilities can be shown as "chance this
player is the main beneficiary" as they are.

### F1 robustness: matched placebo (`iggy_placebo_matched.py`, 2026-11-30; post hoc, flagged while drafting the paper)

The placebo above did not apply the absence games' ≥ 5 min positive-gain filter. With it applied to both groups
(no-absence 2,929 games, one-absence 4,856): top gainer's gain 7.52 vs 9.68 min (difference +2.16, CI +1.96..+2.36),
top share 44.6% vs 41.5%, total positive gain 17.6 vs 24.2, top gainer is a starter 41% vs 32%. The reading is
unchanged: an absence adds about 2 minutes to the top gainer on top of ~7.5 minutes of ordinary night-to-night
variation. Per-game statistics: `results/iggy_pick/placebo_games.csv`.
