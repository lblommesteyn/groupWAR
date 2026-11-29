# Rating-model ablation: can a new approach beat DUNCAN-2 on the 6-season benchmark?

**Scope.** Historical backtest only: the `ms_bench.py` benchmark (2020-21 to 2025-26, 44 rolling 30-day blocks,
6,057 games). DUNCAN-2 (the frozen live model), its live forecasts and every reserved holdout are untouched; nothing
here is deployed. These seasons were used to develop DUNCAN-2 itself (its shrinkage λ = 10,000 and pull K = 0.7 were
chosen on these same games), so DUNCAN-2 has an in-sample advantage and every result is **exploratory**. Any arm that
looks better would need its own pre-registered prospective test.

## Common scoring path (identical for every arm)

For each block starting b0: validation window = the 30 days before b0. Ratings are fit with data before vcut (b0 − 30
days); a one-feature logistic calibration of the predicted game margin is fit on the validation games; ratings are
refit with data before b0; each test game is predicted from its realised stints (who played and for how long), as for
`duncan2` and `darko_cal`. Shared code: `ms_spm.Data` (stints, luck target, ridge, margins).

## Arms

Reference arms (already in the block files): **duncan2** (box SPM prior + half-luck ridge, λ 10,000, pulled 0.7
toward the prior), **darko_cal** (DARKO DPM, same calibration).

New "prior" arms keep DUNCAN-2's ridge, λ, K and target, and replace only the prior m (each player's expected
offense/defense rating from his box-score history). In every prior arm, m = ridge (α 10, minutes-weighted, standardized
features) of the plain RAPM offense/defense at the same cutoff on that arm's player features, exactly as DUNCAN-2's
SPM step. Only the features differ:
- **dup**: DUNCAN-2's own features recomputed in this code. Must reproduce duncan2 (pipeline check).
- **comp** (DARKO-style components): each box stat gets its own exponential decay half-life and shrinkage toward
  the league rate (grid: half-life 30, 60, 120, 240, 480 days; pseudo-minutes 50, 150, 400, 1,000), chosen per stat
  once, before any test data, by how well the rate at cutoffs during 2019-20 (Jan 1, Feb 1, Mar 1) forecasts that
  stat's per-36 rate over the next 30 days (minutes-weighted squared error). Plus minutes per game and log minutes.
- **wm** (world model): a causal transformer over each player's sequence of game lines (minutes, 11 box stats per 36,
  days of rest, home), trained to predict the next game's line (masked MSE on the box rates, weighted by minutes).
  Features = its predicted next-game line from all games before the cutoff (12 dims).
- **mask** (masked transformer): the same sequences, bidirectional, 20% of games masked and reconstructed
  (BERT-style). Features = the mean final-layer embedding over the player's last ≤ 40 games before the cutoff,
  projected to 16 principal components fit on that cutoff's players.
- **comp_wm**: comp + wm features together.
Sequence models: D 64, 2 layers, 4 heads, context 64 games, AdamW lr 1e-3, 6 epochs, trained separately for each
test season on games before that season's first validation cutoff (so a season's blocks never see that season's
training signal from later games; inference at each cutoff uses only games before it). Game logs: 2019-20 to 2025-26
only.

Non-prior arms:
- **lineup_res** (interaction correction): a small transformer over the 10 players on the floor (tokens = DUNCAN-2
  offense/defense ratings and standardized box features at the cutoff, team flag; 2 layers, D 32) predicting the
  residual of the luck target after DUNCAN-2's stint prediction; trained on rows from the 365 days before the cutoff
  (3 epochs, CPU), added to DUNCAN-2's stint predictions, then calibrated like every arm.
- **blend_dd**: mean of the duncan2 and darko_cal logits (nothing fitted).
- **stack**: L2 logistic regression (C = 1) of the win on the logits of duncan2, darko_cal, comp, wm, mask, comp_wm,
  fit on each block's validation window, applied to the block.

## Evaluation (frozen before any new arm is scored)

**Primary:** pooled log loss over the 6,057 games; each arm vs duncan2, paired bootstrap over games (2,000, seed 0),
95% CI. **Secondary:** log loss vs darko_cal; correlation of the predicted logit with the final margin (paired
bootstrap); per-season log loss.
**An arm counts as promising** only if its log loss is below duncan2's with the CI upper bound < 0 **and** it is
lower in at least 4 of the 6 seasons. With ~9 arms, a single CI excluding zero by a hair is weak evidence.
**Pipeline check:** dup must match duncan2 (max |Δp| < 0.01); otherwise the comparison is invalid and stops.
Compute: CPU on the PC (via `pcslurm --cpu-only`) for the benchmark; sequence models on the Mac's GPU (MPS).
