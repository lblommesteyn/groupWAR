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
